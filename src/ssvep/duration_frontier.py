#!/usr/bin/env python
"""How much stimulus time does a command actually need? Score the SAME trials at many windows.

Motivation: the working 4-5 s system is reported at near-100% on 6 classes, our own
block-disjoint measurement is 51.7% on 4 classes -- but that system analyses a **4.0 s**
window (0.5-4.5 s of a 5 s trial) and ours analyses **2.0 s**. Those two numbers were never
comparable. The fix is not to argue about it but to put duration on an axis: truncate one
recording to many lengths and score each, which turns a single point into a curve and shows
where this subject's own accuracy stops climbing.

This is the same construction the colleague's Tsinghua notebook uses for its short-exposure
frontier, so results are directly comparable to `collab/gaze_ssvep_reciprocal_bci`.

Two correctness details that are easy to get wrong:

  * **Truncate BEFORE filtering.** An online 0.3 s window can only be filtered with 0.3 s of
    data. Filtering the full trial and then slicing leaks future samples backwards through
    filtfilt and inflates every short window. (`channels.py:cv_acc` filters first, because
    there the window is fixed and only channels vary; here it would be a bug.)
  * **Report a confidence interval.** With 60 trials, a single accuracy carries roughly
    +/-12 points at 50%. Wilson intervals are printed and plotted so two curves are not
    read as different when the data cannot tell them apart.

ITR uses the standard Wolpaw formula with **N = the number of classes actually being
discriminated** and a selection time of `window + --gap`. Both are stated in the output. If a
candidate set is ever narrowed by gaze or an oracle, N must be the narrowed count, not the
full target count -- crediting log2(40) bits to a 2-way decision is a real and common error.

  python src/ssvep/duration_frontier.py                                 # newest calib file
  python src/ssvep/duration_frontier.py --calib calib/ssvep_20260725_171821.npz
  python src/ssvep/duration_frontier.py --decoders cca,fbcca,trca_cca --step 0.1
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ssvep.calibio import load_calib                      # noqa: E402
from ssvep.decode import make_decoder                     # noqa: E402


# --------------------------------------------------------------------------- preprocessing
def prep(X, fs, car=True, band=(6.0, 45.0), notch=50.0):
    """CAR + notch + bandpass on whatever length it is handed. Never sees a longer signal."""
    Y = np.asarray(X, float)
    if car and Y.shape[-2] > 1:
        Y = Y - Y.mean(axis=-2, keepdims=True)
    n = Y.shape[-1]
    if notch:
        b, a = iirnotch(notch, 30.0, fs)
        if n > 3 * max(len(a), len(b)):
            Y = filtfilt(b, a, Y, axis=-1)
    b, a = butter(4, [band[0] / (fs / 2), min(band[1], fs / 2 * 0.99) / (fs / 2)], "bandpass")
    if n <= 3 * max(len(a), len(b)):
        return None                                        # too short to filter honestly
    return filtfilt(b, a, Y, axis=-1)


def snr_per_channel(X, y, fs, freqs):
    """dB at each class's own stimulus frequency, averaged over classes. Descriptive only."""
    Xf = prep(X, fs, car=False)
    w = np.hanning(Xf.shape[-1])
    A = np.abs(np.fft.rfft((Xf - Xf.mean(-1, keepdims=True)) * w, axis=-1)) * (2 / w.sum())
    f = np.fft.rfftfreq(Xf.shape[-1], 1 / fs)
    out = np.zeros(X.shape[1])
    for c in range(X.shape[1]):
        s = []
        for k, f0 in enumerate(freqs):
            Ak = A[y == k][:, c].mean(0)
            i = int(np.argmin(np.abs(f - f0)))
            pk = Ak[max(0, i - 1):i + 2].max()
            bg = np.median(Ak[(np.abs(f - f0) > 1.5) & (np.abs(f - f0) < 6)])
            s.append(20 * np.log10(pk / max(bg, 1e-12)))
        out[c] = float(np.mean(s))
    return out


# --------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    """Wilson score interval — behaves sanely near 0 and 1, unlike the normal approximation."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def itr_bits_per_min(accuracy, n_classes, seconds_per_selection):
    """Wolpaw ITR. n_classes must be the set actually discriminated, not the full target set."""
    if n_classes < 2 or seconds_per_selection <= 0 or accuracy <= 1.0 / n_classes:
        return 0.0
    p = min(accuracy, 1.0 - 1e-12)
    bits = (math.log2(n_classes) + p * math.log2(p)
            + (1 - p) * math.log2((1 - p) / (n_classes - 1)))
    return max(bits, 0.0) * 60.0 / seconds_per_selection


# --------------------------------------------------------------------------- scoring
def score(X, y, fs, freqs, phases, chans, decoder, n_samples, car, folds, seed, start=0):
    """k-fold accuracy for one (channel set, decoder, window), the window starting at `start`.

    `start` exists because the working 4-5 s system analyses 0.5-4.5 s of a 5 s trial: it
    THROWS AWAY the first 0.5 s. The SSVEP has an onset transient and the eye needs time to
    settle, so where the window starts is a separate axis from how long it is.

    Returns (correct, total, hits) where `hits` is a per-trial 0/1 vector indexed by the
    ORIGINAL trial order, so two conditions can be compared trial-by-trial afterwards.
    `hits` is NaN for trials that were never scored."""
    Xs = prep(X[:, chans, start:start + n_samples], fs, car)   # cut, THEN filter
    hits = np.full(len(y), np.nan)
    if Xs is None:
        return 0, 0, hits
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    F = np.array_split(idx, folds)
    correct = total = 0
    for i in range(folds):
        te = F[i]
        tr = np.concatenate([F[j] for j in range(folds) if j != i])
        clf = make_decoder(decoder, freqs=freqs, fs=fs, phases=phases)
        clf.car = False; clf.band = None; clf.notch = 0.0   # already preprocessed above
        if clf.needs_fit:
            try:
                clf.fit(Xs[tr], y[tr])
            except Exception:
                return 0, 0, np.full(len(y), np.nan)
        for q in te:
            try:
                ok = int(clf.predict(Xs[q]) == y[q])
            except Exception:
                return 0, 0, np.full(len(y), np.nan)
            hits[q] = ok
            correct += ok
            total += 1
    return correct, total, hits


def mcnemar(hits_a, hits_b):
    """Exact McNemar on the same trials. Returns (b_only, a_only, two-sided p).

    The right test for "is A better than B" when both were scored on the SAME trials --
    independent confidence intervals throw away the pairing and badly understate the power."""
    m = np.isfinite(hits_a) & np.isfinite(hits_b)
    a, b = hits_a[m].astype(int), hits_b[m].astype(int)
    n01 = int(np.sum((a == 0) & (b == 1)))     # B right, A wrong
    n10 = int(np.sum((a == 1) & (b == 0)))     # A right, B wrong
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    from math import comb
    k = min(n01, n10)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return n01, n10, min(1.0, 2.0 * tail)


def channel_sets(d, args):
    """Which channel subsets to sweep. Selected sets are OPTIMISTIC and labelled as such."""
    ch = d["ch"]
    sets = {"all%d" % len(ch): (list(range(len(ch))), False)}
    snr = snr_per_channel(d["X"], d["y"], d["fs"], d["freqs"])
    order = list(np.argsort(snr)[::-1])
    for k in args.topk:
        if 0 < k < len(ch):
            sets["snr_top%d" % k] = (order[:k], True)
    return sets, snr


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default=None, help="default: newest calib/*.npz with real data")
    p.add_argument("--decoders", default="cca,fbcca,trca_cca,etrca,tdca")
    p.add_argument("--channels", default="posterior", help="posterior | all | comma-separated names")
    p.add_argument("--topk", default="3,5", help="SNR-selected subset sizes to also sweep")
    p.add_argument("--min", type=float, default=0.2, help="shortest window (s)")
    p.add_argument("--step", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gap", type=float, default=0.5,
                   help="inter-selection dead time added to the window for ITR")
    p.add_argument("--offset", type=float, default=0.0,
                   help="start every frontier window this far into the trial (s)")
    p.add_argument("--offset-sweep", default=None, metavar="W1,W2",
                   help="also sweep the window START at these fixed lengths, e.g. 0.8,1.0,1.5")
    p.add_argument("--no-car", action="store_true")
    a = p.parse_args()
    a.topk = [int(v) for v in a.topk.split(",") if v.strip()]

    # ---- pick a file, and refuse the dead ones
    if a.calib is None:
        cands = sorted((ROOT / "calib").glob("*.npz"))
        live = []
        for c in cands:
            X = np.load(c, allow_pickle=True)["X"]
            if not np.allclose(X, 0) and len(X) >= 20:
                live.append(c)
        if not live:
            print("calib/ 里没有可用文件"); return
        a.calib = str(live[-1])
        skipped = [c.name for c in cands if c not in live]
        if skipped:
            print(f"跳过(全零/样本太少): {', '.join(skipped)}")

    chans = a.channels if a.channels in ("posterior", "all") else a.channels.split(",")
    d = load_calib(a.calib, channels=chans)
    X, y, fs = d["X"], d["y"], d["fs"]
    if np.allclose(X, 0):
        print(f"{a.calib} 全是 0 —— 那次采集链路是死的,拒绝分析。"); return
    K = len(d["freqs"])
    trial_s = X.shape[-1] / fs

    print(f"\n文件      {Path(a.calib).name}")
    print(f"数据      {X.shape[0]} trials x {X.shape[1]} ch x {X.shape[-1]} samp "
          f"@ {fs:.0f} Hz  = {trial_s:.2f} s/trial")
    print(f"类别      K={K}  freqs={[round(f, 2) for f in d['freqs']]}   随机水平 {1/K:.1%}")
    print(f"每类试次  {np.bincount(y).tolist()}")

    usable_s = trial_s - a.offset                          # what is left after the onset skip
    windows = [w for w in np.arange(a.min, usable_s + 1e-9, a.step)]
    if windows and abs(windows[-1] - usable_s) > 1e-6:
        windows.append(usable_s)
    sets, snr = channel_sets(d, a)
    print(f"\n通道 SNR (dB): " + "  ".join(f"{c}:{s:.1f}" for c, s in zip(d["ch"], snr)))
    print(f"窗长      {windows[0]:.2f} … {windows[-1]:.2f} s  ({len(windows)} 档)"
          f"   ** 上限 = 试次长度 {trial_s:.2f}s"
          + (f" − 起点偏移 {a.offset:.2f}s **" if a.offset else " **"))
    if a.offset:
        print(f"起点      每个窗从 {a.offset:.2f}s 开始(丢掉闪烁起始瞬态)")

    decoders = [s.strip() for s in a.decoders.split(",") if s.strip()]
    rows = []
    hit_vectors = {}                                   # (chanset, decoder) -> hits at max window
    for sname, (idx, optimistic) in sets.items():
        for dec in decoders:
            line = []
            for w in windows:
                n = int(round(w * fs))
                c, t, hits = score(X, y, fs, d["freqs"], d["phases"], idx, dec, n,
                                   not a.no_car, a.folds, a.seed,
                                   start=int(round(a.offset * fs)))
                if abs(w - windows[-1]) < 1e-9 and t:
                    hit_vectors[(sname, dec)] = hits
                if t == 0:
                    line.append(None); continue
                acc = c / t
                lo, hi = wilson(c, t)
                rows.append(dict(chanset=sname, n_ch=len(idx), optimistic=optimistic,
                                 decoder=dec, window_s=round(w, 3), accuracy=acc,
                                 ci_lo=lo, ci_hi=hi, correct=c, trials=t, n_classes=K,
                                 chance=1.0 / K,
                                 itr_bits_min=itr_bits_per_min(acc, K, w + a.gap)))
                line.append(acc)
            flag = " (乐观:通道用全部数据选的)" if optimistic else ""
            cells = "  ".join("  -- " if v is None else f"{v:5.1%}" for v in line)
            print(f"  {sname:>10s} {dec:<9s} {cells}{flag}")

    if not rows:
        print("\n没有任何窗长能算出结果 —— 窗太短,filtfilt 都过不去。"); return

    import pandas as pd
    df = pd.DataFrame(rows)
    out = ROOT / "results" / f"duration_frontier_{Path(a.calib).stem}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    report(df, d, a, trial_s)
    paired(df, hit_vectors, windows[-1])
    plot(df, d, a, out.with_suffix(".png"), trial_s)
    print(f"\n表格  {out}")

    if a.offset_sweep:
        offset_sweep(d, a, trial_s, out)


# --------------------------------------------------------------------------- window position
def offset_sweep(d, a, trial_s, out):
    """Does discarding the onset help? Same window LENGTH, different START.

    The working system analyses 0.5-4.5 s of a 5 s trial. Our frontier starts at sample 0, so
    it includes the flicker onset transient that system discards. That is a known, concrete
    methodological difference between the two setups and it is testable on data we already
    have: hold the length fixed, slide the start, compare paired against start=0."""
    X, y, fs = d["X"], d["y"], d["fs"]
    K = len(d["freqs"])
    lengths = [float(v) for v in a.offset_sweep.split(",") if v.strip()]
    sets, _ = channel_sets(d, a)
    decoders = [s.strip() for s in a.decoders.split(",") if s.strip()]

    print(f"\n\n=== 取窗位置扫描:长度固定,起点滑动 ===")
    print(f"    (那套 4-5 s 系统分析 0.5-4.5 s —— 它扔掉了开头 0.5 s。这里检验该不该扔。)")
    rows, hits_by = [], {}
    for W in lengths:
        n = int(round(W * fs))
        max_off = trial_s - W
        offs = [o for o in np.arange(0.0, max_off + 1e-9, a.step)]
        if not offs:
            print(f"\n  窗长 {W:.2f}s 放不进 {trial_s:.2f}s 的试次,跳过"); continue
        print(f"\n  窗长 {W:.2f}s   起点 0.00 … {offs[-1]:.2f}s")
        for sname, (idx, optimistic) in sets.items():
            for dec in decoders:
                line, hv = [], {}
                for o in offs:
                    c, t, h = score(X, y, fs, d["freqs"], d["phases"], idx, dec, n,
                                    not a.no_car, a.folds, a.seed, start=int(round(o * fs)))
                    if t == 0:
                        line.append(None); continue
                    acc = c / t
                    lo, hi = wilson(c, t)
                    rows.append(dict(window_s=W, offset_s=round(o, 3), chanset=sname,
                                     decoder=dec, optimistic=optimistic, accuracy=acc,
                                     ci_lo=lo, ci_hi=hi, correct=c, trials=t, n_classes=K,
                                     chance=1.0 / K))
                    line.append(acc); hv[round(o, 3)] = h
                cells = "  ".join("  -- " if v is None else f"{v:5.1%}" for v in line)
                print(f"    {sname:>10s} {dec:<9s} {cells}")
                if hv:
                    hits_by[(W, sname, dec)] = hv

    if not rows:
        return
    import pandas as pd
    sdf = pd.DataFrame(rows)
    spath = out.with_name(out.stem + "_offsets.csv")
    sdf.to_csv(spath, index=False)

    # ---- every offset vs start=0, then Holm-corrected, because this is a large family of tests
    tests = []
    for (W, sname, dec), hv in sorted(hits_by.items()):
        base = hv.get(0.0)
        if base is None:
            continue
        acc_b = float(np.nanmean(base))
        for o, h in sorted(hv.items()):
            if o == 0.0:
                continue
            _, _, p = mcnemar(base, h)
            tests.append(dict(window_s=W, offset_s=o, cond=f"{sname}/{dec}",
                              acc=float(np.nanmean(h)), base=acc_b,
                              diff=float(np.nanmean(h)) - acc_b, p=p))
    if not tests:
        return
    tests.sort(key=lambda r: r["p"])
    m = len(tests)
    running = 0.0
    for i, r in enumerate(tests):                       # Holm-Bonferroni step-down
        running = max(running, min(1.0, (m - i) * r["p"]))
        r["p_holm"] = running

    print(f"\n  --- 配对比较:每一档 vs 同长度的 start=0(McNemar)---")
    print(f"  一共 {m} 个检验。α=0.05 下光靠运气就该出现约 {0.05*m:.1f} 个假阳性,")
    print(f"  所以下面同时给 Holm 校正后的 p。原始 p<0.05 的有 "
          f"{sum(r['p'] < 0.05 for r in tests)} 个,Holm 校正后还剩 "
          f"{sum(r['p_holm'] < 0.05 for r in tests)} 个。")
    print(f"\n  每个条件里最好的那一档起点:")
    print(f"    {'窗长':>5s} {'条件':<20s}{'start=0':>9s}{'最佳起点':>9s}"
          f"{'准确率':>8s}{'差值':>8s}{'p':>7s}{'p_holm':>8s}")
    by_cond = {}
    for r in tests:
        k = (r["window_s"], r["cond"])
        if k not in by_cond or r["diff"] > by_cond[k]["diff"]:
            by_cond[k] = r
    for (W, cond), r in sorted(by_cond.items()):
        mark = "  *" if r["p_holm"] < 0.05 else ("  (raw)" if r["p"] < 0.05 else "")
        print(f"    {W:>5.2f} {cond:<20s}{r['base']:>9.1%}{r['offset_s']:>9.2f}"
              f"{r['acc']:>8.1%}{r['diff']:>+8.1%}{r['p']:>7.3f}{r['p_holm']:>8.3f}{mark}")
    print("  * = Holm 校正后仍显著;(raw) = 只有未校正的 p<0.05,不足以下结论。")
    print(f"  表格  {spath}")
    plot_offsets(sdf, d, spath.with_suffix(".png"))


def plot_offsets(sdf, d, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    lengths = sorted(sdf.window_s.unique())
    sets = list(dict.fromkeys(sdf.chanset))
    fig, axes = plt.subplots(len(sets), len(lengths), squeeze=False, sharey=True,
                             figsize=(3.7 * len(lengths), 2.9 * len(sets)))
    chance = float(sdf.chance.iloc[0])
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for r, s in enumerate(sets):
        for c, W in enumerate(lengths):
            ax = axes[r][c]
            sub = sdf[(sdf.chanset == s) & (sdf.window_s == W)]
            for i, (dec, g) in enumerate(sub.groupby("decoder")):
                g = g.sort_values("offset_s")
                col = colours[i % len(colours)]
                ax.plot(g.offset_s, g.accuracy * 100, "o-", ms=3.5, lw=1.6, color=col, label=dec)
                ax.fill_between(g.offset_s, g.ci_lo * 100, g.ci_hi * 100, color=col, alpha=0.12)
            ax.axhline(chance * 100, ls="--", c="0.4", lw=1)
            ax.grid(alpha=0.3); ax.set_ylim(0, 100)
            if r == 0:
                ax.set_title(f"window = {W:.2f} s", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{s}\naccuracy (%)", fontsize=9)
            if r == len(sets) - 1:
                ax.set_xlabel("window START offset (s)")
            if r == 0 and c == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Does discarding the flicker onset help? Same length, sliding start",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"  图    {path}")


def paired(df, hits, window_s):
    """Head-to-head on the same trials at the longest window — the honest way to compare."""
    if len(hits) < 2:
        return
    acc = {k: np.nanmean(v) for k, v in hits.items()}
    # Baseline = the best condition that does NO channel selection, so every comparison asks
    # "is this reliably better than the best thing I could do without peeking?"
    base = max(acc, key=lambda k: (not df[(df.chanset == k[0])].optimistic.iloc[0], acc[k]))
    print(f"\n--- 配对比较 @ {window_s:.2f}s(McNemar,同一批试次)---")
    print(f"  基准 = 不做通道筛选里最好的那个: {base[0]} / {base[1]}  {acc[base]:.1%}")
    res = []
    for k in hits:
        if k == base:
            continue
        n_base_only, n_k_only, p = mcnemar(hits[base], hits[k])
        res.append(dict(k=k, acc=acc[k], p=p, n_k=n_k_only, n_b=n_base_only))
    res.sort(key=lambda r: r["p"])
    m, running = len(res), 0.0
    for i, r in enumerate(res):                          # Holm-Bonferroni
        running = max(running, min(1.0, (m - i) * r["p"]))
        r["p_holm"] = running

    print(f"  {'对比':<24s}{'准确率':>8s}{'差值':>8s}{'仅它对':>8s}{'仅基准对':>9s}"
          f"{'p':>8s}{'p_holm':>8s}")
    for r in sorted(res, key=lambda r: -r["acc"]):
        mark = "  *" if r["p_holm"] < 0.05 else ("  (raw)" if r["p"] < 0.05 else "")
        print(f"  {r['k'][0] + '/' + r['k'][1]:<24s}{r['acc']:>8.1%}"
              f"{r['acc']-acc[base]:>+8.1%}{r['n_k']:>8d}{r['n_b']:>9d}"
              f"{r['p']:>8.3f}{r['p_holm']:>8.3f}{mark}")
    print(f"  配对检验比独立置信区间灵敏得多 —— 区间重叠不等于没有差别。")
    print(f"  但 {m} 个检验也要校正:原始 p<0.05 有 {sum(r['p']<0.05 for r in res)} 个,"
          f"Holm 后 {sum(r['p_holm']<0.05 for r in res)} 个。* = 校正后仍显著。")
    chance = float(df.chance.iloc[0])
    below = [r for r in res if r["acc"] <= chance]
    if below:
        print(f"  另外,这些条件的绝对准确率不高于随机水平 {chance:.1%} —— "
              f"不需要任何对比检验就能判定它们是坏的:")
        print("    " + ", ".join(f"{r['k'][0]}/{r['k'][1]} {r['acc']:.1%}" for r in below))


def report(df, d, a, trial_s):
    K = len(d["freqs"])
    best = df.loc[df.accuracy.idxmax()]
    print(f"\n--- 最好的一档 ---")
    print(f"  {best.chanset} / {best.decoder} / {best.window_s:.2f}s   "
          f"{best.accuracy:.1%}  [95% CI {best.ci_lo:.1%}–{best.ci_hi:.1%}]  "
          f"随机 {1/K:.1%}   ITR {best.itr_bits_min:.1f} bits/min")
    print(f"  ITR 约定: N={K} 类,选择时间 = 窗长 + {a.gap:.2f}s 间隔")
    if best.optimistic:
        print("  注意:这一行的通道是用全部数据挑的,是乐观估计(不是留出估计)")

    # is the curve still climbing at the longest window we have?
    print(f"\n--- 曲线到 {trial_s:.2f}s 还在涨吗(决定要不要采更长的试次)---")
    for (cs, dec), g in df.groupby(["chanset", "decoder"]):
        g = g.sort_values("window_s")
        if len(g) < 3:
            continue
        tail = g.tail(3)
        slope = np.polyfit(tail.window_s, tail.accuracy, 1)[0]
        top = g.iloc[-1]
        if top.accuracy > top.chance + 0.05:
            verdict = "仍在上升,值得采更长" if slope > 0.04 else "已经平了"
            print(f"  {cs:>10s} {dec:<9s} 末端 {top.accuracy:5.1%}  "
                  f"斜率 {slope*100:+5.1f} %/s   {verdict}")

    n = int(df.trials.iloc[0])
    lo, hi = wilson(int(round(0.5 * n)), n)
    print(f"\n--- 分辨率 ---")
    print(f"  {n} 个试次,50% 处的 95% CI 是 {lo:.1%}–{hi:.1%}(宽 {100*(hi-lo):.0f} 个点)。")
    print(f"  差距小于约 {100*(hi-lo)/2:.0f} 个点的两条曲线,这批数据分不开。")


def plot(df, d, a, path, trial_s):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (没装 matplotlib,跳过出图)"); return

    sets = list(dict.fromkeys(df.chanset))
    fig, axes = plt.subplots(2, len(sets), figsize=(4.6 * len(sets), 7.4), squeeze=False,
                             sharex=True)
    chance = float(df.chance.iloc[0])
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for j, s in enumerate(sets):
        ax, bx = axes[0][j], axes[1][j]
        sub = df[df.chanset == s]
        for i, (dec, g) in enumerate(sub.groupby("decoder")):
            g = g.sort_values("window_s")
            c = colours[i % len(colours)]
            ax.plot(g.window_s, g.accuracy * 100, "o-", ms=3.5, lw=1.6, color=c, label=dec)
            ax.fill_between(g.window_s, g.ci_lo * 100, g.ci_hi * 100, color=c, alpha=0.12)
            bx.plot(g.window_s, g.itr_bits_min, "o-", ms=3.5, lw=1.6, color=c)
        ax.axhline(chance * 100, ls="--", c="0.4", lw=1)
        ax.text(trial_s, chance * 100 + 1, "chance", ha="right", va="bottom",
                fontsize=7, color="0.4")
        opt = bool(sub.optimistic.iloc[0])
        ax.set_title(f"{s}  ({int(sub.n_ch.iloc[0])} ch)" + ("  [optimistic]" if opt else ""),
                     fontsize=10, color="#8a4500" if opt else "black")
        ax.set_ylim(0, 100); ax.grid(alpha=0.3)
        bx.set_xlabel("EEG window (s)"); bx.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel("accuracy (%)  shading = 95% CI")
            bx.set_ylabel(f"ITR (bits/min), N={int(df.n_classes.iloc[0])}, +{a.gap:g}s gap")
            ax.legend(fontsize=8)

    fig.suptitle(f"Duration frontier — same trials scored at every window\n"
                 f"{Path(a.calib).name}   max window = trial length = {trial_s:.2f} s",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"图    {path}")


if __name__ == "__main__":
    main()

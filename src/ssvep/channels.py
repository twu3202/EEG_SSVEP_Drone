#!/usr/bin/env python
"""Channel selection — does dropping unstable electrodes HELP?

Hypothesis worth taking seriously: the 5 s system that works on this cap reportedly used a
hand-picked subset (~8 of 32), not everything. Extra electrodes are not free:

  * **CAR spreads their noise.** Common average referencing subtracts the mean across
    channels, so one bad electrode contaminates EVERY channel. A bad channel is not merely
    useless — it is actively harmful.
  * **Spatial filters overfit.** TRCA/TDCA estimate a filter per channel; with 15 trials per
    class,每 extra noisy channel is another parameter fitted to noise.

So this ranks channels, then does GREEDY FORWARD SELECTION inside a nested cross-validation
— selection happens on training folds only, so the reported accuracy is not inflated by
having peeked at the test data (a subset chosen on all the data and then scored on all the
data can look far better than it is).

Also compares CAR on/off, since if bad channels are the problem then CAR is the mechanism.

  python channels.py                       # newest calib file
  python channels.py --calib path.npz --decoder trca_cca
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decode import make_decoder                                  # noqa: E402

RESULTS = HERE.parents[1] / "results"


def prep(X, fs, car, band=(6.0, 45.0)):
    Y = np.asarray(X, float)
    if car and Y.shape[-2] > 1:
        Y = Y - Y.mean(axis=-2, keepdims=True)
    b, a = iirnotch(50.0, 30.0, fs); Y = filtfilt(b, a, Y, axis=-1)
    b, a = butter(4, [band[0] / (fs / 2), min(band[1], fs / 2 * .99) / (fs / 2)], "bandpass")
    return filtfilt(b, a, Y, axis=-1)


def snr_per_channel(X, y, fs, freqs):
    """dB at each class's own stimulus frequency, per channel (descriptive ranking)."""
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
        out[c] = np.mean(s)
    return out


def cv_acc(X, y, fs, freqs, phases, chans, decoder, n, car, folds=10, seed=0):
    """Accuracy for one channel subset. Preprocessing (incl. CAR) is done AFTER subsetting,
    so CAR only ever averages the channels we actually keep — the whole point of the test."""
    Xs = prep(X[:, chans, :], fs, car)[..., :n]
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); rng.shuffle(idx)
    F = np.array_split(idx, folds); c = t = 0
    for i in range(folds):
        te = F[i]; tr = np.concatenate([F[j] for j in range(folds) if j != i])
        clf = make_decoder(decoder, freqs=freqs, fs=fs, phases=phases)
        clf.car = False; clf.band = None; clf.notch = 0.0     # already preprocessed
        if clf.needs_fit:
            clf.fit(Xs[tr], y[tr])
        for q in te:
            c += int(clf.predict(Xs[q]) == y[q]); t += 1
    return c / t


def greedy(X, y, fs, freqs, phases, decoder, n, car, pool, folds=5, seed=0):
    """Forward selection: add the channel that helps most, until nothing helps."""
    chosen, best = [], 0.0
    remaining = list(pool)
    while remaining:
        scored = [(cv_acc(X, y, fs, freqs, phases, chosen + [c], decoder, n, car,
                          folds=folds, seed=seed), c) for c in remaining]
        a, c = max(scored)
        if a <= best + 1e-9:
            break
        chosen, best = chosen + [c], a
        remaining.remove(c)
    return chosen, best


def nested(X, y, fs, freqs, phases, decoder, n, car, outer=5, seed=0):
    """Honest estimate: select channels on the training folds, score on the held-out fold."""
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); rng.shuffle(idx)
    F = np.array_split(idx, outer)
    correct = total = 0
    picks = []
    for i in range(outer):
        te = F[i]; tr = np.concatenate([F[j] for j in range(outer) if j != i])
        sel, _ = greedy(X[tr], y[tr], fs, freqs, phases, decoder, n, car,
                        pool=range(X.shape[1]), folds=4, seed=seed)
        picks.append(sel)
        Xs = prep(X[:, sel, :], fs, car)[..., :n]
        clf = make_decoder(decoder, freqs=freqs, fs=fs, phases=phases)
        clf.car = False; clf.band = None; clf.notch = 0.0
        if clf.needs_fit:
            clf.fit(Xs[tr], y[tr])
        for q in te:
            correct += int(clf.predict(Xs[q]) == y[q]); total += 1
    return correct / max(1, total), picks


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--decoder", default="trca_cca",
                    choices=["cca", "fbcca", "etrca", "tdca", "trca_cca"])
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--posterior-only", action="store_true",
                    help="只在后部 10 导里搜(默认:有 X_full 就搜全部 32 导)")
    args = ap.parse_args()

    files = sorted(glob.glob(str(HERE.parents[1] / "calib" / "*.npz")))
    path = args.calib or (files[-1] if files else None)
    from calibio import load_calib
    d = load_calib(path, channels="posterior" if args.posterior_only else "all")
    X, y, fs = d["X"], d["y"], d["fs"]
    freqs, phases, ch = d["freqs"], d["phases"], d["ch"]
    up = d["quality"].mean(0)          # per-channel fraction of trials that were usable
    print(f"\n  通道可用率(每 trial 单独判定 —— railed 的电极可能中途恢复):")
    for i in np.argsort(up):
        if up[i] < 1.0:
            print(f"    {ch[i]:<5} 只有 {100*up[i]:5.1f}% 的 trial 可用")
    if (up == 1.0).all():
        print("    全部通道在所有 trial 都可用 ✅")
    n = int(args.window * fs); K = len(freqs); chance = 1 / K

    print(f"\n{Path(path).name} · {len(y)} trials · {len(ch)} ch · "
          f"窗口 {args.window}s · 解码器 {args.decoder} · 随机 {100*chance:.0f}%")

    snr = snr_per_channel(X, y, fs, freqs)
    order = np.argsort(snr)[::-1]
    print(f"\n=== 单通道 SSVEP SNR 排名 ===")
    for r, i in enumerate(order):
        solo = cv_acc(X, y, fs, freqs, phases, [i], args.decoder, n, car=False)
        print(f"  {r+1:2d}. {ch[i]:<4} SNR {snr[i]:5.2f} dB   单通道解码 {100*solo:5.1f}%")

    print(f"\n=== 按 SNR 排名逐个加入(CAR 只在所选通道内做)===")
    print(f"  {'通道数':>6} {'CAR 开':>10} {'CAR 关':>10}   加入的通道")
    best = (0, None, None)
    for m in range(1, len(ch) + 1):
        sub = list(order[:m])
        a_on = cv_acc(X, y, fs, freqs, phases, sub, args.decoder, n, car=True)
        a_off = cv_acc(X, y, fs, freqs, phases, sub, args.decoder, n, car=False)
        for a, c in ((a_on, True), (a_off, False)):
            if a > best[0]:
                best = (a, sub, c)
        print(f"  {m:>6} {100*a_on:9.1f}% {100*a_off:9.1f}%   +{ch[order[m-1]]}")

    print(f"\n=== 贪心前向选择(在全部数据上,会乐观偏高)===")
    for car in (True, False):
        sel, a = greedy(X, y, fs, freqs, phases, args.decoder, n, car,
                        pool=range(len(ch)))
        print(f"  CAR={'开' if car else '关'}: {100*a:5.1f}%  用 {len(sel)} 个通道 "
              f"{[ch[i] for i in sel]}")

    print(f"\n=== 嵌套交叉验证(诚实估计:选通道只用训练折)===")
    for car in (True, False):
        a, picks = nested(X, y, fs, freqs, phases, args.decoder, n, car)
        from collections import Counter
        cnt = Counter(ch[i] for p in picks for i in p)
        print(f"  CAR={'开' if car else '关'}: {100*a:5.1f}%   常被选中: "
              f"{', '.join(f'{c}×{k}' for c, k in cnt.most_common(5))}")
    print(f"\n  全部 {len(ch)} 通道 + CAR(当前默认): "
          f"{100*cv_acc(X, y, fs, freqs, phases, list(range(len(ch))), args.decoder, n, True):.1f}%")


if __name__ == "__main__":
    main()

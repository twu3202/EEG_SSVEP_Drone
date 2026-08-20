#!/usr/bin/env python
"""Is the "always errs to 8 Hz" failure alpha, or is it a 1/f noise-floor bias?

Two hypotheses predict the same symptom (errors pile up at the low end of the target set)
but need opposite fixes, so they have to be told apart before anything is changed:

  A. alpha        cross-modal attention shift raises occipital 8-13 Hz power
                  → errors cluster at the subject's IAF
                  → fix needs PHASE information (TRCA/TDCA), because spontaneous alpha is
                    not phase-locked to the stimulus while the SSVEP is

  B. 1/f bias     CCA's rho is a variance-share statistic, so argmax over candidate
                  frequencies compares ABSOLUTE power at f and its harmonics. Under an
                  aperiodic background S(f) ∝ f^-alpha the harmonic sum factorises,
                        sum_h (h*f)^-alpha = f^-alpha * sum_h h^-alpha
                  leaving rho_noise(f) ∝ f^(-alpha/2) — a noise floor that falls
                  monotonically with frequency. No alpha needed to produce the symptom.
                  → fix is per-frequency normalisation, which is nearly free

The discriminator is where errors land: monotonically decreasing in f (B) versus peaked at
IAF (A). Both can be present, in which case the histogram shows a decreasing trend with a
bump at IAF.

The textbook test is to run the decoder on idle (no-stimulus) data. We have no idle
recordings, but there is an exact surrogate: **drop the true class from the candidate set
and see where argmax falls.** For that epoch the correct answer is absent by construction,
so the winner is decided entirely by the noise floor — which is what an idle epoch measures.
It also uses every trial we already have instead of needing a new session.

  python src/ssvep/bias_diag.py --calib calib/ssvep_20260725_150031.npz
  python src/ssvep/bias_diag.py --calib ... --rest ~/Projects/EEG_MI/recordings/xxx.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibio import load_calib, POSTERIOR                      # noqa: E402
from decode import FBCCA, CCA, preprocess                      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- rho noise floor
def rho_table(d, decoder="fbcca", nh=5):
    """(n_trials, n_freqs) rho for every candidate frequency of every epoch."""
    X, y, fs, freqs = d["X"], d["y"], d["fs"], d["freqs"]
    Cls = FBCCA if decoder == "fbcca" else CCA
    clf = Cls(freqs, fs, n_harmonics=nh, phases=d.get("phases"))
    return np.stack([clf.scores(x) for x in X]), np.asarray(y), np.asarray(freqs, float)


def noise_floor(R, y, freqs):
    """mu0(f), sd0(f) from NON-target candidates only — the empirical null."""
    mu, sd, n = [], [], []
    for k in range(len(freqs)):
        v = R[y != k, k]                        # this frequency, epochs where it is wrong
        mu.append(v.mean()); sd.append(v.std()); n.append(len(v))
    return np.array(mu), np.array(sd), np.array(n)


def null_argmax(R, y):
    """Where does argmax land when the true class is removed? The idle-histogram surrogate."""
    win = []
    for i in range(len(y)):
        r = R[i].copy()
        r[y[i]] = -np.inf                       # the correct answer is absent by construction
        win.append(int(np.argmax(r)))
    return np.array(win)


def loglog_slope(freqs, mu):
    ok = mu > 0
    s, b = np.polyfit(np.log(freqs[ok]), np.log(mu[ok]), 1)
    return s, b


# ---------------------------------------------------------------- aperiodic exponent
def psd(X, fs, nperseg=None):
    from scipy.signal import welch
    nperseg = nperseg or min(X.shape[-1], int(2 * fs))
    f, P = welch(X, fs=fs, nperseg=nperseg, axis=-1)
    return f, P


def aperiodic_exponent(X, fs, freqs_stim, band=(3.0, 40.0), guard=0.5):
    """Fit log P = c - alpha*log f, masking stimulus fundamentals+harmonics and the alpha band.

    Masking matters: the flicker itself and its harmonics are narrow peaks sitting on the
    background, and alpha is a broad bump. Leaving either in biases the slope."""
    f, P = psd(X.reshape(-1, X.shape[-1]), fs)
    P = P.mean(0)
    m = (f >= band[0]) & (f <= band[1]) & (f > 0)
    for f0 in freqs_stim:                        # stimulus fundamental + harmonics
        for h in range(1, 6):
            m &= np.abs(f - h * f0) > guard
    m_alpha = m & ~((f >= 7.0) & (f <= 14.0))    # also drop the alpha band for the fit
    a, c = np.polyfit(np.log(f[m_alpha]), np.log(P[m_alpha]), 1)
    return -a, f, P, m_alpha


# ---------------------------------------------------------------- IAF
def iaf_from_rest(path, band=(6.0, 14.0)):
    """Individual alpha frequency from a NON-flickering recording.

    It cannot be measured from SSVEP epochs: the stimulus set (8.0-15.7 Hz here) sits right
    on top of the alpha band, so any peak found there is the flicker, not the subject."""
    z = np.load(path, allow_pickle=True)
    fs = float(z["fs"]) if "fs" in z else 250.0
    data = z["data"] if "data" in z else z["X"]
    ch = [str(c) for c in (z["ch_names"] if "ch_names" in z else [])]
    idx = [i for i, c in enumerate(ch) if c.upper() in {"O1", "OZ", "O2", "PZ", "P3", "P4"}]
    if not idx:
        idx = list(range(data.shape[0] if data.ndim == 2 else data.shape[1]))
    X = data[idx] if data.ndim == 2 else data[:, idx].reshape(-1, data.shape[-1])
    X = preprocess(X[None] if X.ndim == 2 else X, fs, car=False, band=(2.0, 45.0))[0]
    f, P = psd(X, fs, nperseg=int(4 * fs))
    P = P.mean(0)
    m = (f >= 3) & (f <= 40)
    a, c = np.polyfit(np.log(f[m]), np.log(P[m]), 1)
    resid = np.log(P) - (a * np.log(f) + c)      # flatten the 1/f before peak-picking
    w = (f >= band[0]) & (f <= band[1])
    pk = f[w][int(np.argmax(resid[w]))]
    return pk, f, P, resid, -a


# ---------------------------------------------------------------- report
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", required=True)
    p.add_argument("--rest", help="a NON-flicker recording, for IAF")
    p.add_argument("--decoder", default="fbcca", choices=["fbcca", "cca"])
    p.add_argument("--nh", type=int, default=5)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    d = load_calib(a.calib)
    print(f"\n{Path(a.calib).name}   {d['X'].shape[0]} trials × {d['X'].shape[1]} ch "
          f"× {d['X'].shape[2]/d['fs']:.1f}s   fs={d['fs']:.0f}")
    print(f"通道 {d['ch']}")

    R, y, freqs = rho_table(d, a.decoder, a.nh)
    acc = (R.argmax(1) == y).mean()
    print(f"\n{a.decoder.upper()} 准确率 {acc*100:.1f}%  (随机 {100/len(freqs):.1f}%)")

    mu, sd, n = noise_floor(R, y, freqs)
    slope, _ = loglog_slope(freqs, mu)
    print(f"\n--- 噪声地板 mu0(f)(只用非目标候选,每频率 n≈{int(n.mean())})---")
    for f0, m0, s0 in zip(freqs, mu, sd):
        bar = "█" * int(round(m0 / mu.max() * 40))
        print(f"  {f0:5.1f} Hz  rho0={m0:.4f} ±{s0:.4f}  {bar}")
    print(f"\n  log-log 斜率 = {slope:+.3f}   → 隐含 alpha_1/f = {-2*slope:.2f}")
    print(f"  最低频 vs 最高频 噪声地板之比 = {mu[0]/mu[-1]:.2f}×")

    # Excess ABOVE the fitted power law. Pure 1/f is monotone, so any candidate sitting
    # above the trend line is extra narrow-band power — the alpha signature. This is what
    # separates "everything drifts low" (1/f) from "one band is hot" (alpha).
    _, b = loglog_slope(freqs, mu)
    trend = np.exp(b) * freqs ** slope
    exc = mu / trend - 1.0
    print(f"\n--- 偏离幂律的超出量(纯 1/f 应处处 ≈0)---")
    for f0, e in zip(freqs, exc):
        flag = "  ← 超出趋势线" if e > 0.06 else ""
        print(f"  {f0:5.1f} Hz  {e*100:+6.1f}%{flag}")
    kmax = int(np.argmax(exc))
    print(f"  最大超出 {exc[kmax]*100:+.1f}% @ {freqs[kmax]:.1f} Hz")

    win = null_argmax(R, y)
    cnt = np.bincount(win, minlength=len(freqs))
    print(f"\n--- 剔除真类后 argmax 落点(idle 直方图的等价物,N={len(win)})---")
    for f0, c in zip(freqs, cnt):
        bar = "█" * int(round(c / max(cnt.max(), 1) * 40))
        print(f"  {f0:5.1f} Hz  {c:4d}  ({c/len(win)*100:4.1f}%)  {bar}")
    print(f"  均匀分布下每格应为 {len(win)/len(freqs):.1f} ({100/len(freqs):.1f}%)")
    lo = cnt[:len(freqs)//3].sum() / cnt.sum()
    print(f"  最低 1/3 频率占了 {lo*100:.1f}% 的错误落点(均匀应为 33.3%)")

    alpha_1f, f_ax, P_ax, mask = aperiodic_exponent(d["X"], d["fs"], freqs)
    print(f"\n--- 直接从 PSD 拟合的非周期指数 ---")
    print(f"  alpha_aperiodic = {alpha_1f:.2f}   → 预测 rho0 斜率 = {-alpha_1f/2:+.3f}")
    print(f"  实测 rho0 斜率  = {slope:+.3f}   "
          f"{'一致 → 1/f 机制成立' if abs(slope + alpha_1f/2) < 0.35 else '不一致 → 还有别的东西'}")

    iaf = None
    if a.rest:
        try:
            iaf, fr, Pr, resid, al = iaf_from_rest(a.rest)
            print(f"\n--- IAF(来自无闪烁记录 {Path(a.rest).name})---")
            print(f"  IAF = {iaf:.2f} Hz   该段 1/f 指数 = {al:.2f}")
        except Exception as e:
            print(f"\n  IAF 测量失败: {e}")

    print("\n=== 判读 ===")
    if lo > 0.5 and slope < -0.2:
        print("  错误落点单调偏向低频,且噪声地板确实随 f 下降 → **1/f bias 是主因**")
        print("  → 修法:per-frequency null 归一化 z(f)=(rho-mu0)/sd0,改动极小")
    if iaf is not None:
        k = int(np.argmin(np.abs(freqs - iaf)))
        share = cnt[k] / cnt.sum()
        print(f"  IAF={iaf:.2f}Hz 最近的目标是 {freqs[k]:.1f}Hz,占错误落点 {share*100:.1f}%"
              f"({'高于' if share > 1.5/len(freqs) else '不高于'}均匀水平)")

    plot(freqs, mu, sd, cnt, win, slope, alpha_1f, f_ax, P_ax, iaf, a, d)


def plot(freqs, mu, sd, cnt, win, slope, alpha_1f, f_ax, P_ax, iaf, args, d):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for fam in ("PingFang SC", "Heiti SC", "Arial Unicode MS", "STHeiti"):
            if any(fam in f.name for f in matplotlib.font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [fam]
                plt.rcParams["axes.unicode_minus"] = False
                break
    except ImportError:
        print("  (无 matplotlib,跳过出图)"); return

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    ax[0].errorbar(freqs, mu, yerr=sd, fmt="o-", color="#c0392b", capsize=3)
    ff = np.linspace(freqs[0], freqs[-1], 100)
    ax[0].plot(ff, np.exp(np.polyfit(np.log(freqs), np.log(mu), 1)[1]) * ff ** slope,
               "--", color="#7f8c8d", label=f"$f^{{{slope:.2f}}}$")
    ax[0].set_xlabel("候选频率 (Hz)"); ax[0].set_ylabel(r"$\rho_0$ (非目标)")
    ax[0].set_title(f"噪声地板 — 斜率 {slope:+.2f}\n(1/f 预测 {-alpha_1f/2:+.2f})")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].bar(freqs, cnt, width=0.5, color="#2c3e50")
    ax[1].axhline(len(win) / len(freqs), color="#c0392b", ls="--", label="均匀")
    if iaf:
        ax[1].axvline(iaf, color="#e67e22", lw=2, label=f"IAF {iaf:.1f} Hz")
    ax[1].set_xlabel("获胜频率 (Hz)"); ax[1].set_ylabel("次数")
    ax[1].set_title("剔除真类后 argmax 落点\n(idle 直方图等价物)")
    ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")

    m = (f_ax >= 3) & (f_ax <= 40)
    ax[2].loglog(f_ax[m], P_ax[m], color="#2980b9", lw=1)
    for f0 in freqs:
        ax[2].axvline(f0, color="#bdc3c7", lw=0.6, zorder=0)
    ax[2].set_xlabel("频率 (Hz)"); ax[2].set_ylabel(r"PSD ($\mu V^2$/Hz)")
    ax[2].set_title(f"后部平均谱 — 非周期指数 {alpha_1f:.2f}")
    ax[2].grid(alpha=0.3, which="both")

    fig.suptitle(f"{Path(args.calib).name} — {args.decoder.upper()}  "
                 f"低频偏置 vs alpha 诊断", y=1.02)
    fig.tight_layout()
    out = Path(args.out) if args.out else ROOT / "results" / \
        f"bias_diag_{Path(args.calib).stem}_{args.decoder}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\n  图: {out}")


if __name__ == "__main__":
    main()

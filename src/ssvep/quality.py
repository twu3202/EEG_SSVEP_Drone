#!/usr/bin/env python
"""Calibration data quality report — run this BEFORE trusting any decoding result.

If the benchmark comes back at chance, the question is always "is the signal absent, or is
the pipeline broken?". This answers it with four checks:

  1. Is it EEG at all?      1/f spectral slope + RMS per channel. Real EEG falls off with
                            frequency (>10 dB from 2-6 Hz to 25-40 Hz); flat = noise/dead.
  2. Is the OCCIPITAL contact good?   Alpha (8-13 Hz) per channel. On a healthy posterior
                            montage O1/Oz/O2 should have the STRONGEST alpha. If parietal
                            beats occipital, the electrodes that matter most for SSVEP are
                            the ones seated worst.
  3. Is there an SSVEP?     For every class, the amplitude at ITS stimulus frequency vs the
                            local background — the number that decides whether decoding can
                            work at all. >6 dB is usable, <2 dB is nothing.
  4. Is it specific?        Full class x frequency SNR matrix. A real SSVEP lights up the
                            diagonal; alpha contamination lights up a vertical band near
                            10 Hz regardless of which target was cued.

  python quality.py                          # newest file in calib/
  python quality.py --calib calib/xxx.npz
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"


def preprocess(X, fs, car=True, band=(1.0, 45.0), notch=50.0):
    """What every SSVEP pipeline must do before decoding: notch, band-pass, re-reference."""
    Y = np.asarray(X, float)
    if car:
        Y = Y - Y.mean(axis=-2, keepdims=True)
    if notch:
        b, a = iirnotch(notch, 30.0, fs); Y = filtfilt(b, a, Y, axis=-1)
    if band:
        b, a = butter(4, [band[0] / (fs / 2), min(band[1], fs / 2 * .99) / (fs / 2)], "bandpass")
        Y = filtfilt(b, a, Y, axis=-1)
    return Y


def amp_spectrum(X, fs):
    w = np.hanning(X.shape[-1])
    A = np.abs(np.fft.rfft((X - X.mean(-1, keepdims=True)) * w, axis=-1)) * (2 / w.sum())
    return np.fft.rfftfreq(X.shape[-1], 1 / fs), A


def snr_at(A, f, f0, half=1.5, span=6.0):
    """dB of the peak at f0 over the local background (excluding a ±half band around it)."""
    k = int(np.argmin(np.abs(f - f0)))
    peak = A[max(0, k - 1):k + 2].max()
    bg = np.median(A[(np.abs(f - f0) > half) & (np.abs(f - f0) < span)])
    return 20 * np.log10(peak / max(bg, 1e-12))


def report(path, out=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from calibio import load_calib
    d = load_calib(path)                       # posterior subset (SSVEP default)
    X, y = d["X"], d["y"]
    fs, freqs = d["fs"], np.asarray(d["freqs"], float)
    ch, names = d["ch"], d["names"]
    K, nch = len(freqs), len(ch)
    Xf = preprocess(X, fs)

    # ---- per-channel: is it EEG, and where is alpha? ----
    f, P = welch(Xf, fs=fs, nperseg=min(512, Xf.shape[-1]), axis=-1)
    Pm = P.mean(0)
    alpha = np.array([Pm[i][(f >= 8) & (f < 13)].mean() ** .5 for i in range(nch)])
    slope = np.array([10 * np.log10(Pm[i][(f >= 2) & (f < 6)].mean() /
                                    max(Pm[i][(f >= 25) & (f < 40)].mean(), 1e-12))
                      for i in range(nch)])
    rms = Xf.std(-1).mean(0)

    # ---- SSVEP SNR: class x frequency ----
    ff, A = amp_spectrum(Xf, fs)
    M = np.zeros((K, K))
    for k in range(K):
        Ak = A[y == k].mean((0, 1))
        for j in range(K):
            M[k, j] = snr_at(Ak, ff, freqs[j])
    diag = np.diag(M)

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.6)); fig.patch.set_facecolor("white")
    occ = [i for i, c in enumerate(ch) if c in ("O1", "OZ", "O2")]

    a = ax[0][0]
    xs = np.arange(nch)
    cols = ["#c0392b" if i in occ else "#2b6cb0" for i in range(nch)]
    a.bar(xs, alpha, color=cols)
    a.set_xticks(xs); a.set_xticklabels(ch, rotation=45, fontsize=9)
    a.set_ylabel("alpha 8–13 Hz (µV)")
    a.set_title("Alpha per channel — occipital (red) should be the TALLEST", fontsize=11)
    if len(occ) and alpha[occ].mean() < np.delete(alpha, occ).mean():
        a.text(.5, .93, "⚠ occipital alpha is BELOW parietal → poor O1/Oz/O2 contact",
               transform=a.transAxes, ha="center", color="#c0392b", fontsize=10, weight="bold")

    a = ax[0][1]
    a.bar(xs, slope, color=["#2e9e5b" if s > 10 else "#c58a00" for s in slope])
    a.axhline(10, color="#2e9e5b", ls="--", lw=1, label="10 dB = clearly EEG")
    a.set_xticks(xs); a.set_xticklabels(ch, rotation=45, fontsize=9)
    a.set_ylabel("1/f slope, 2–6 Hz over 25–40 Hz (dB)")
    a.set_title(f"Is it EEG? (RMS {rms.min():.0f}–{rms.max():.0f} µV)", fontsize=11)
    a.legend(fontsize=8)

    a = ax[1][0]
    a.bar(np.arange(K), diag, color=["#2e9e5b" if d > 6 else "#c58a00" if d > 2 else "#c0392b"
                                     for d in diag])
    a.axhline(6, color="#2e9e5b", ls="--", lw=1, label="6 dB = usable")
    a.axhline(2, color="#c0392b", ls=":", lw=1, label="2 dB = nothing")
    a.set_xticks(np.arange(K))
    a.set_xticklabels([f"{n}\n{fq:.1f}" for n, fq in zip(names, freqs)], fontsize=7)
    a.set_ylabel("SNR at own stimulus freq (dB)")
    a.set_title(f"SSVEP response per target  (mean {diag.mean():.1f} dB)", fontsize=11)
    a.legend(fontsize=8)

    a = ax[1][1]
    im = a.imshow(M, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
    a.set_xticks(np.arange(K)); a.set_xticklabels([f"{q:.1f}" for q in freqs], rotation=90, fontsize=7)
    a.set_yticks(np.arange(K)); a.set_yticklabels(names, fontsize=7)
    a.set_xlabel("measured at frequency (Hz)"); a.set_ylabel("cued target")
    a.set_title("SNR matrix — a real SSVEP lights the DIAGONAL", fontsize=11)
    fig.colorbar(im, ax=a, label="dB")

    fig.suptitle(f"SSVEP calibration quality — {Path(path).name}  "
                 f"({len(y)} trials · {K} targets)", fontweight="bold")
    fig.tight_layout()
    out = out or RESULTS / "calib_quality.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------ verdict
    print(f"\n{'='*64}")
    print(f"  文件            : {Path(path).name}  ({len(y)} trials · {K} targets)")
    print(f"  是脑电吗        : 1/f 斜率 {slope.min():.1f}–{slope.max():.1f} dB, "
          f"RMS {rms.min():.0f}–{rms.max():.0f} µV  →  "
          f"{'✅ 是真实脑电' if slope.mean() > 10 else '❌ 像噪声/断路'}")
    if len(occ):
        oa, pa = alpha[occ].mean(), np.delete(alpha, occ).mean()
        ok = oa >= pa
        print(f"  枕区接触        : O1/Oz/O2 α {oa:.2f} µV vs 其他 {pa:.2f} µV  →  "
              f"{'✅ 正常' if ok else '⚠ 枕区反而更弱 = 接触差(SSVEP 最依赖这三个)'}")
    print(f"  SSVEP 响应      : 平均 {diag.mean():.1f} dB, 最好 {names[int(np.argmax(diag))]} "
          f"{diag.max():.1f} dB  →  "
          f"{'✅ 可解码' if diag.mean() > 6 else '⚠ 偏弱' if diag.mean() > 2 else '❌ 基本没有'}")
    off = M[~np.eye(K, dtype=bool)]
    print(f"  特异性          : 对角 {diag.mean():.1f} dB vs 非对角 {off.mean():.1f} dB "
          f"(差 {diag.mean()-off.mean():+.1f} dB)")
    print(f"{'='*64}")
    print("saved", out)
    return dict(alpha=alpha, slope=slope, diag=diag, M=M, ch=ch, names=names)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    path = args.calib or (sorted(glob.glob(str(HERE.parents[1] / "calib" / "*.npz")))[-1]
                          if glob.glob(str(HERE.parents[1] / "calib" / "*.npz")) else None)
    if not path:
        print("no calibration file found in calib/"); return
    report(path, args.out)


if __name__ == "__main__":
    main()

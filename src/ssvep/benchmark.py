#!/usr/bin/env python
"""Benchmark CCA / FBCCA / eTRCA / TDCA vs WINDOW LENGTH — answers "how fast can we go?".

The whole drone question is: what is the shortest window that still decodes reliably?
This sweeps window length, cross-validates each decoder, and reports accuracy + ITR, so you
pick the operating point (e.g. "0.4 s @ 96% -> command every 400 ms").

  python benchmark.py --demo                       # synthetic, no hardware
  python benchmark.py --demo --n-classes 4         # the simplified L/R/F/B set
  python benchmark.py --calib calib/ssvep_*.npz    # YOUR recorded calibration data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decode import make_decoder, itr_bits_per_min          # noqa: E402
from synth import make_trials, POSTERIOR                    # noqa: E402

RESULTS = HERE.parents[1] / "results"
# Joint frequency-phase modulation (JFPM), Wang/Chen style. 8 well-separated targets;
# the first 4 are the simplified left/right/forward/back set.
# 12 well-separated frequencies, 8.0–15.7 Hz in 0.7 Hz steps: no 2nd harmonic of any
# target lands on another (2*8.0 = 16.0 > 15.7), and 0.5*pi phase steps add JFPM coding.
FREQS12 = [round(8.0 + 0.7 * i, 1) for i in range(12)]
PHASES12 = [(i % 4) * 0.5 for i in range(12)]               # × π
FREQS8, PHASES8 = FREQS12, PHASES12                          # back-compat alias
GAP_S = 0.2            # inter-command gap used in the ITR figure


def cross_val(decoder_name, X, y, freqs, phases, fs, win_s, n_folds=4, gap=GAP_S):
    """Leave-block-out CV at one window length -> (accuracy, itr)."""
    n = int(win_s * fs)
    Xw = X[..., :n]
    K = len(freqs)
    rng = np.random.default_rng(0)
    idx = np.arange(len(y)); rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)
    correct = total = 0
    for f in range(n_folds):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(n_folds) if g != f])
        clf = make_decoder(decoder_name, freqs=freqs, fs=fs, phases=phases)
        if clf.needs_fit:
            clf.fit(Xw[tr], y[tr])
        for i in te:
            correct += int(clf.predict(Xw[i]) == y[i]); total += 1
    acc = correct / max(1, total)
    return acc, itr_bits_per_min(acc, K, win_s + gap)


def run(X, y, freqs, phases, fs, windows, decoders, out, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = len(freqs)
    res = {d: {"acc": [], "itr": []} for d in decoders}
    print(f"\n{K} targets · {len(y)} trials · fs={fs} Hz")
    hdr = "  win(s) " + "".join(f"{d:>18}" for d in decoders)
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for w in windows:
        row = f"  {w:5.2f}  "
        for d in decoders:
            acc, itr = cross_val(d, X, y, freqs, phases, fs, w)
            res[d]["acc"].append(acc); res[d]["itr"].append(itr)
            row += f"{acc*100:7.1f}% {itr:6.0f}bpm"
        print(row)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); fig.patch.set_facecolor("white")
    cols = {"cca": "#9aa3b2", "fbcca": "#2b6cb0", "etrca": "#c0392b", "tdca": "#2f855a"}
    for d in decoders:
        ax[0].plot(windows, 100 * np.array(res[d]["acc"]), "o-", color=cols.get(d), label=d, lw=2)
        ax[1].plot(windows, res[d]["itr"], "o-", color=cols.get(d), label=d, lw=2)
    ax[0].axhline(100 / K, color="#888", ls=":", lw=1, label=f"chance ({100/K:.0f}%)")
    ax[0].axhline(95, color="#2e9e5b", ls="--", lw=1, label="95% target")
    ax[0].set_xlabel("window length (s)"); ax[0].set_ylabel("accuracy (%)")
    ax[0].set_title("Accuracy vs window"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.15)
    ax[1].set_xlabel("window length (s)"); ax[1].set_ylabel("ITR (bits/min)")
    ax[1].set_title(f"ITR (incl. {GAP_S}s gap)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.15)
    fig.suptitle(f"SSVEP decoder benchmark — {K} targets{title}", fontweight="bold")
    fig.tight_layout(); RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print("\nsaved", out)

    # operating-point summary: fastest window reaching 95% / 90%
    print("\n  fastest window reaching …")
    for d in decoders:
        a = np.array(res[d]["acc"])
        for thr in (0.95, 0.90):
            ok = np.where(a >= thr)[0]
            w = f"{windows[ok[0]]:.2f}s ({res[d]['itr'][ok[0]]:.0f} bpm)" if len(ok) else "—"
            print(f"    {d:>6} @{thr*100:.0f}%: {w}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="synthetic data (no hardware)")
    ap.add_argument("--calib", default=None, help="your calibration .npz")
    ap.add_argument("--n-classes", type=int, default=8, choices=range(2, 13))
    ap.add_argument("--n-trials", type=int, default=20, help="trials per class (demo)")
    ap.add_argument("--snr", type=float, default=0.55, help="demo SSVEP SNR (0.3 = poor contact)")
    ap.add_argument("--fs", type=int, default=250)
    ap.add_argument("--decoders", nargs="+", default=["cca", "fbcca", "etrca", "tdca"])
    ap.add_argument("--windows", nargs="+", type=float,
                    default=[0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    K = args.n_classes
    freqs, phases = FREQS12[:K], [p * np.pi for p in PHASES12[:K]]
    if args.calib:
        z = np.load(args.calib, allow_pickle=True)
        X, y, fs = z["X"], z["y"], float(z["fs"])
        freqs = list(z["freqs"]); phases = list(z.get("phases", np.zeros(len(freqs))))
        K = len(freqs)                       # the calib file defines the target count
        title = f" · {Path(args.calib).name}"
    else:
        fs = args.fs
        X, y = make_trials(freqs, phases, n_trials=args.n_trials,
                           seconds=max(args.windows), fs=fs, snr=args.snr)
        title = f" · SYNTHETIC (snr={args.snr})"
    out = args.out or str(RESULTS / f"benchmark_{K}class{'_synth' if not args.calib else ''}.png")
    run(X, y, freqs, phases, fs, args.windows, args.decoders, out, title)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Personalised separability analysis — "is there ANY usable structure in MY data?"

The canonical SSVEP decoders test one specific hypothesis: that a response locked to the
stimulus frequency exists. On a DIY dry cap, on a person whose EEG may not look textbook,
that hypothesis can fail while other usable structure is still present. So instead of
assuming the signature, this asks the data-driven question: **in some feature space, do the
12 commands separate at all?**

Five feature spaces, each testing a different hypothesis:

  ssvep     amplitude at each stimulus frequency + 2nd/3rd harmonics   (canonical SSVEP)
  psd       log power spectrum 3-45 Hz, every channel                  (any spectral pattern)
  riemann   tangent space of trial covariance matrices                 (any spatial pattern —
            the strongest general-purpose EEG representation; often works when frequency
            features do not)
  lowfreq   <4 Hz power + per-channel mean                             (GAZE / EOG: looking at
            different tiles points the corneo-retinal dipole differently. This is NOT brain
            SSVEP — but it IS a usable control signal, so it must be measured, not confused
            with one.)
  bandpow   classical delta/theta/alpha/beta/gamma per channel         (coarse state)

Every space gets: cross-validated accuracy, a PERMUTATION TEST (essential — with 120 trials
and 12 classes it is very easy to fool yourself), and a 2-D embedding you can look at.

It also runs GROUPING tests, which is what actually tells you where to go next:
  * spatial groups (left/right column, top/bottom row) — separable => gaze/EOG is driving it
  * frequency groups (low vs high stimulus freq)       — separable => some real VEP exists
and a pairwise matrix, because even if 12-way fails, a few well-separated commands are
enough to fly a drone.

  python embedding.py                       # newest calib file
  python embedding.py --calib path.npz --perms 500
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


# --------------------------------------------------------------------- features
def _clean(X, fs, band=(1.0, 45.0)):
    Y = np.asarray(X, float)
    b, a = iirnotch(50.0, 30.0, fs); Y = filtfilt(b, a, Y, axis=-1)
    b, a = butter(4, [band[0] / (fs / 2), min(band[1], fs / 2 * .99) / (fs / 2)], "bandpass")
    return filtfilt(b, a, Y, axis=-1)


def feat_ssvep(X, fs, freqs, **_):
    """Amplitude at each stimulus frequency and its 2nd/3rd harmonic, per channel."""
    Xc = _clean(X, fs, (4.0, 45.0))
    Xc = Xc - Xc.mean(-2, keepdims=True)
    w = np.hanning(Xc.shape[-1])
    A = np.abs(np.fft.rfft((Xc - Xc.mean(-1, keepdims=True)) * w, axis=-1)) * (2 / w.sum())
    f = np.fft.rfftfreq(Xc.shape[-1], 1 / fs)
    cols = []
    for f0 in freqs:
        for h in (1, 2, 3):
            if h * f0 < fs / 2 * .95:
                cols.append(A[..., int(np.argmin(np.abs(f - h * f0)))])
    return np.concatenate(cols, axis=1)


def feat_psd(X, fs, **_):
    Xc = _clean(X, fs)
    Xc = Xc - Xc.mean(-2, keepdims=True)
    f, P = welch(Xc, fs=fs, nperseg=min(256, Xc.shape[-1]), axis=-1)
    m = (f >= 3) & (f <= 45)
    return np.log10(P[..., m] + 1e-12).reshape(len(X), -1)


def feat_riemann(X, fs, **_):
    """Tangent-space projection of trial covariances — the general-purpose EEG feature."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    Xc = _clean(X, fs, (4.0, 45.0))
    C = Covariances(estimator="oas").fit_transform(Xc)
    return TangentSpace(metric="riemann").fit_transform(C)


def feat_lowfreq(X, fs, **_):
    """<4 Hz power + per-channel mean level — where EOG / gaze direction lives."""
    Y = np.asarray(X, float)
    b, a = butter(4, 4.0 / (fs / 2), "lowpass")
    L = filtfilt(b, a, Y, axis=-1)
    return np.concatenate([L.std(-1), L.mean(-1), np.ptp(L, axis=-1)], axis=1)


def feat_bandpow(X, fs, **_):
    Xc = _clean(X, fs)
    Xc = Xc - Xc.mean(-2, keepdims=True)
    f, P = welch(Xc, fs=fs, nperseg=min(256, Xc.shape[-1]), axis=-1)
    out = []
    for lo, hi in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]:
        out.append(np.log10(P[..., (f >= lo) & (f < hi)].mean(-1) + 1e-12))
    return np.concatenate(out, axis=1)


FEATURES = {"ssvep": feat_ssvep, "psd": feat_psd, "riemann": feat_riemann,
            "lowfreq": feat_lowfreq, "bandpow": feat_bandpow}


# ------------------------------------------------------------------ evaluation
def _pipe(n_comp=20):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    return make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=0),
                         LDA(solver="lsqr", shrinkage="auto"))


def cv_acc(F, y, folds=5, seed=0):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    n_comp = int(min(20, F.shape[1], len(y) * (folds - 1) // folds - 1))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return float(cross_val_score(_pipe(n_comp), F, y, cv=cv, n_jobs=1).mean())


def permutation_p(F, y, observed, n_perm=200, seed=0):
    """How often does SHUFFLED data reach this accuracy? The only honest significance test
    when trials are few and features are many."""
    rng = np.random.default_rng(seed)
    null = np.array([cv_acc(F, rng.permutation(y), seed=i) for i in range(n_perm)])
    return float((null >= observed).sum() + 1) / (n_perm + 1), null


# --------------------------------------------------------------------- report
def analyse(path, n_perm=200, out=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    from calibio import load_calib
    d = load_calib(path)
    X, y = d["X"], d["y"]
    fs, freqs = d["fs"], np.asarray(d["freqs"], float)
    names = d["names"]
    K = len(freqs); chance = 1.0 / K

    print(f"\n{'='*72}")
    print(f"  {Path(path).name}: {len(y)} trials · {K} classes · chance {100*chance:.1f}%")
    print(f"  置换检验 {n_perm} 次\n")
    print(f"  {'特征空间':<10} {'交叉验证准确率':>14} {'置换检验 p':>12}   结论")
    print("  " + "-" * 62)

    feats, res = {}, {}
    for name, fn in FEATURES.items():
        try:
            F = fn(X, fs, freqs=freqs)
        except Exception as e:
            print(f"  {name:<10} 失败: {type(e).__name__}: {e}"); continue
        acc = cv_acc(F, y)
        p, _ = permutation_p(F, y, acc, n_perm)
        feats[name], res[name] = F, (acc, p)
        verdict = ("✅ 显著" if p < 0.05 and acc > chance * 1.5 else
                   "🟡 弱但显著" if p < 0.05 else "❌ 与随机无异")
        print(f"  {name:<10} {100*acc:13.1f}% {p:12.4f}   {verdict}")

    # ---- grouping tests: WHAT kind of structure, if any ----
    print(f"\n  分组检验(即使 12 类分不开,粗分组可能可以):")
    from stimulus import default_targets, grid_size
    tgs = default_targets(K); N = grid_size(K)
    col = np.array([tgs[k].cell[0] for k in range(K)])
    row = np.array([tgs[k].cell[1] for k in range(K)])
    groups = {
        "左半 vs 右半 (空间/眼动)": (col < N / 2).astype(int)[y],
        "上半 vs 下半 (空间/眼动)": (row < N / 2).astype(int)[y],
        "低频 vs 高频 (真 VEP)": (freqs < np.median(freqs)).astype(int)[y],
    }
    best_feat = max(res, key=lambda k: res[k][0]) if res else None
    for gname, gy in groups.items():
        line = f"    {gname:<26}"
        for fname in ("riemann", "lowfreq", "ssvep"):
            if fname not in feats:
                continue
            a = cv_acc(feats[fname], gy)
            p, _ = permutation_p(feats[fname], gy, a, max(60, n_perm // 3))
            line += f"  {fname}={100*a:.0f}%(p={p:.3f})"
        print(line + "   [随机 50%]")

    # ---- pairwise separability on the best space ----
    if best_feat:
        F = feats[best_feat]
        Pm = np.full((K, K), np.nan)
        for i in range(K):
            for j in range(i + 1, K):
                m = (y == i) | (y == j)
                Pm[i, j] = Pm[j, i] = cv_acc(F[m], (y[m] == j).astype(int), folds=4)
        good = [(names[i], names[j], Pm[i, j]) for i in range(K) for j in range(i + 1, K)
                if Pm[i, j] >= 0.75]
        print(f"\n  两两可分性(特征={best_feat},随机 50%):中位 {100*np.nanmedian(Pm):.0f}%, "
              f"最好 {100*np.nanmax(Pm):.0f}%")
        if good:
            print(f"    ≥75% 的组合 ({len(good)} 对):",
                  ", ".join(f"{a}/{b} {100*v:.0f}%" for a, b, v in sorted(good, key=lambda t: -t[2])[:6]))
        else:
            print("    没有任何一对达到 75% —— 没有可用的二分类")

    # ------------------------------------------------------------------ figure
    ncols = len(feats)
    fig, ax = plt.subplots(2, max(3, ncols), figsize=(3.6 * max(3, ncols), 7.6))
    fig.patch.set_facecolor("white")
    cmap = plt.get_cmap("turbo")
    for i, (name, F) in enumerate(feats.items()):
        acc, p = res[name]
        Z = PCA(2, random_state=0).fit_transform(
            (F - F.mean(0)) / (F.std(0) + 1e-9))
        for k in range(K):
            m = y == k
            ax[0][i].scatter(Z[m, 0], Z[m, 1], s=16, color=cmap(k / max(1, K - 1)),
                             label=names[k] if i == 0 else None, alpha=.8)
        ax[0][i].set_title(f"PCA · {name}\n{100*acc:.1f}%  p={p:.3f}", fontsize=10)
        ax[0][i].set_xticks([]); ax[0][i].set_yticks([])

        per = min(30, max(5, len(y) // 4))
        Zt = TSNE(2, perplexity=per, random_state=0, init="pca").fit_transform(
            PCA(min(20, F.shape[1]), random_state=0).fit_transform(
                (F - F.mean(0)) / (F.std(0) + 1e-9)))
        for k in range(K):
            m = y == k
            ax[1][i].scatter(Zt[m, 0], Zt[m, 1], s=16, color=cmap(k / max(1, K - 1)), alpha=.8)
        ax[1][i].set_title(f"t-SNE · {name}", fontsize=10)
        ax[1][i].set_xticks([]); ax[1][i].set_yticks([])
    for j in range(ncols, ax.shape[1]):
        ax[0][j].axis("off"); ax[1][j].axis("off")
    fig.legend(loc="lower right", fontsize=7, ncol=2, framealpha=.9)
    fig.suptitle(f"Personalised separability — {Path(path).name}   "
                 f"(chance {100*chance:.1f}%)", fontweight="bold")
    fig.tight_layout()
    out = out or RESULTS / "embedding_separability.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"\n  saved {out}\n{'='*72}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted(glob.glob(str(HERE.parents[1] / "calib" / "*.npz")))
    path = args.calib or (files[-1] if files else None)
    if not path:
        print("no calibration file in calib/"); return
    sys.path.insert(0, str(HERE))
    analyse(path, args.perms, args.out)


if __name__ == "__main__":
    main()

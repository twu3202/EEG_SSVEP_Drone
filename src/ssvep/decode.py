#!/usr/bin/env python
"""SSVEP decoders — CCA / FBCCA (calibration-free) and eTRCA / TDCA (individually calibrated).

All four share one interface so you can swap them in the online loop and benchmark them on
YOUR data:

    clf = make_decoder("etrca", freqs=FREQS, fs=250)
    clf.fit(X_train, y_train)        # (n_trials, n_ch, n_samples), labels 0..K-1
    k    = clf.predict(X_test)       # (n_ch, n_samples) -> class index
    s    = clf.scores(X_test)        # per-class score (for confidence / dynamic stopping)

Why both eTRCA and TDCA: the published "TDCA > eTRCA" result is on 40-target spellers. With
4–9 drone targets the problem is far easier and the winner is an empirical question — so we
implement both and let `benchmark.py` decide on your own recordings.

  CCA    Lin 2006  — no calibration, needs long windows (this is what a 5 s system uses)
  FBCCA  Chen 2015 — filter bank over harmonics, still calibration-free, ~2× faster
  eTRCA  Nakanishi 2018 — per-class spatial filters from your own data; 0.3 s @ 40 targets
  TDCA   Liu 2021  — time-delay embedding + reference projection + LDA-style discriminant;
                     designed to beat TRCA specifically at SHORT windows
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, qr
from scipy.signal import butter, filtfilt


# ------------------------------------------------------------------ references
def ref_signals(freq, n_samples, fs, n_harmonics=5, phase=0.0):
    """Sin/cos reference bank for one stimulus frequency -> (2*n_harmonics, n_samples)."""
    t = np.arange(n_samples) / fs
    out = []
    for h in range(1, n_harmonics + 1):
        if h * freq >= fs / 2:                       # skip harmonics above Nyquist
            break
        out.append(np.sin(2 * np.pi * h * freq * t + h * phase))
        out.append(np.cos(2 * np.pi * h * freq * t + h * phase))
    return np.asarray(out)


def _center(X):
    return X - X.mean(axis=-1, keepdims=True)


def cca_max_corr(X, Y):
    """Largest canonical correlation between X (a, T) and Y (b, T) — QR-based, stable."""
    Xc, Yc = _center(np.asarray(X, float)), _center(np.asarray(Y, float))
    qx, _ = qr(Xc.T, mode="economic")
    qy, _ = qr(Yc.T, mode="economic")
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0, 1)) if s.size else 0.0


def _bandpass(X, fs, lo, hi, order=4):
    hi = min(hi, fs / 2 * 0.99)
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="bandpass")
    return filtfilt(b, a, X, axis=-1)


def preprocess(X, fs, car=True, band=(6.0, 45.0), notch=50.0):
    """Notch + band-pass + common average reference.

    This is NOT optional. Raw cap data is dominated by dry-electrode DC drift (measured:
    ~6000 µV RMS raw vs ~15 µV after filtering), and TRCA/TDCA/CCA correlate the RAW input
    against templates/references — so without this the drift, not the SSVEP, drives every
    covariance and correlation. FBCCA survives because its filter bank does the band-pass
    itself; the others do not."""
    from scipy.signal import iirnotch
    Y = np.asarray(X, float)
    if car and Y.shape[-2] > 1:
        Y = Y - Y.mean(axis=-2, keepdims=True)
    if notch and notch < fs / 2:
        b, a = iirnotch(notch, 30.0, fs); Y = filtfilt(b, a, Y, axis=-1)
    if band:
        hi = min(band[1], fs / 2 * 0.99)
        b, a = butter(4, [band[0] / (fs / 2), hi / (fs / 2)], "bandpass")
        Y = filtfilt(b, a, Y, axis=-1)
    return Y


class _Pre:
    """Mixin: every decoder preprocesses its input the same way."""
    car, band, notch = True, (6.0, 45.0), 50.0

    def _pre(self, X):
        X = np.asarray(X, float)
        if X.shape[-1] < 30:                 # too short to filter safely
            return X
        return preprocess(X, self.fs, self.car, self.band, self.notch)


def _regularize(M, eps=1e-6):
    n = M.shape[0]
    return M + eps * np.trace(M) / n * np.eye(n)


# =============================================================== calibration-free
class CCA(_Pre):
    """Classic CCA. No training needed; accuracy comes from window length."""

    name = "cca"
    needs_fit = False

    def __init__(self, freqs, fs, n_harmonics=5, phases=None, **_):
        self.freqs, self.fs, self.nh = list(freqs), float(fs), n_harmonics
        self.phases = list(phases) if phases is not None else [0.0] * len(freqs)

    def fit(self, X=None, y=None):
        return self

    def scores(self, X):
        X = _center(self._pre(X))
        n = X.shape[-1]
        return np.array([cca_max_corr(X, ref_signals(f, n, self.fs, self.nh, p))
                         for f, p in zip(self.freqs, self.phases)])

    def predict(self, X):
        return int(np.argmax(self.scores(X)))


class FBCCA(CCA):
    """Filter-bank CCA (Chen 2015): sub-bands capture harmonic SSVEP power.
    Sub-band n = [n*8, 88] Hz, combined with w(n) = n^-1.25 + 0.25."""

    name = "fbcca"
    needs_fit = False

    def __init__(self, freqs, fs, n_harmonics=5, n_bands=5, phases=None, **_):
        super().__init__(freqs, fs, n_harmonics, phases)
        self.n_bands = n_bands
        self.w = np.array([n ** -1.25 + 0.25 for n in range(1, n_bands + 1)])

    def scores(self, X):
        X = _center(self._pre(X))                # CAR + notch; the filter bank does the rest
        n = X.shape[-1]
        refs = [ref_signals(f, n, self.fs, self.nh, p)
                for f, p in zip(self.freqs, self.phases)]
        out = np.zeros(len(self.freqs))
        for bi in range(self.n_bands):
            lo = 8 * (bi + 1)
            if lo >= self.fs / 2 * 0.95:
                break
            Xb = _bandpass(X, self.fs, lo, 88.0)
            for k, Y in enumerate(refs):
                out[k] += self.w[bi] * cca_max_corr(Xb, Y) ** 2
        return out


# ================================================================ calibrated: TRCA
def _trca_filter(Xk):
    """Top TRCA spatial filter for one class. Xk: (n_trials, n_ch, T)."""
    n_tr, n_ch, T = Xk.shape
    Xc = np.stack([_center(Xk[i]) for i in range(n_tr)])
    # S: sum of between-trial covariances (task-related, reproducible across trials)
    tot = Xc.sum(axis=0)
    S = tot @ tot.T
    for i in range(n_tr):
        S -= Xc[i] @ Xc[i].T                      # remove the i==j terms
    # Q: covariance of all concatenated trials
    UX = np.concatenate(list(Xc), axis=1)
    Q = UX @ UX.T
    vals, vecs = eigh(_regularize(S), _regularize(Q))
    return vecs[:, np.argmax(vals)]


class TRCA(_Pre):
    """(Ensemble) Task-Related Component Analysis — Nakanishi et al. 2018.
    Learns one spatial filter per stimulus from your own trials; the ensemble concatenates
    all filters so every class is scored in the same subspace."""

    name = "etrca"
    needs_fit = True

    def __init__(self, freqs, fs, ensemble=True, train_window=None, **_):
        self.freqs, self.fs, self.ensemble = list(freqs), float(fs), ensemble
        self.train_window = train_window   # samples used to LEARN filters (None = all of X)
        self.W = None            # (n_ch, K) ensemble filters
        self.templates = None    # (K, n_ch, T) trial-averaged templates — keep them LONG

    def fit(self, X, y):
        X, y = self._pre(X), np.asarray(y)
        K = len(self.freqs)
        nw = self.train_window or X.shape[-1]
        # templates stay FULL length so an offset window can be sliced out of them
        self.templates = np.stack([_center(X[y == k].mean(0)) for k in range(K)])
        self.W = np.stack([_trca_filter(X[y == k][..., :nw]) for k in range(K)], axis=1)
        return self

    def _slice(self, k, n, offset_s):
        """Template segment whose stimulus phase matches a window starting `offset_s` after
        the stimulus onset. The SSVEP is periodic at f_k, so any m with
        m/fs == offset_s (mod 1/f_k) is phase-equivalent — we pick the smallest such m."""
        T = self.templates[k]
        m = int(round((offset_s % (1.0 / self.freqs[k])) * self.fs))
        m = max(0, min(m, T.shape[1] - n))
        return T[:, m:m + n]

    def scores(self, X, offset_s=0.0):
        Xc = _center(self._pre(X))
        n, K = Xc.shape[-1], len(self.freqs)
        out = np.zeros(K)
        for k in range(K):
            W = self.W if self.ensemble else self.W[:, [k]]
            a = (W.T @ Xc).ravel()
            b = (W.T @ self._slice(k, n, offset_s)).ravel()
            out[k] = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
        return out

    def predict(self, X, offset_s=0.0):
        return int(np.argmax(self.scores(X, offset_s)))


class TRCA_CCA(_Pre):
    """TRCA spatial filters + CCA scoring — calibrated but PHASE-INVARIANT.

    Measured on this subject: the SSVEP is present (CCA reaches ~2x chance) but its phase is
    NOT reproducible across trials (phase-locking value 0.10-0.40 at the stimulus frequency,
    no higher than at non-stimulus frequencies). Time-domain templates therefore average
    toward zero, which is exactly why eTRCA/TDCA sat at chance while CCA worked.

    This keeps the half of TRCA that does not care about phase — the SPATIAL filter, learned
    from your own data — and replaces the phase-sensitive half (correlating against a
    time-domain template) with canonical correlation against sinusoidal references, which
    optimises over phase internally. So it exploits individual calibration without requiring
    trial-to-trial phase consistency."""

    name = "trca_cca"
    needs_fit = True

    def __init__(self, freqs, fs, n_harmonics=5, ensemble=True, phases=None,
                 train_window=None, **_):
        self.freqs, self.fs, self.nh = list(freqs), float(fs), n_harmonics
        self.ensemble = ensemble
        self.phases = list(phases) if phases is not None else [0.0] * len(freqs)
        self.train_window = train_window
        self.W = None

    def fit(self, X, y):
        X, y = self._pre(X), np.asarray(y)
        nw = self.train_window or X.shape[-1]
        self.W = np.stack([_trca_filter(X[y == k][..., :nw])
                           for k in range(len(self.freqs))], axis=1)      # (n_ch, K)
        return self

    def scores(self, X, offset_s=0.0):
        Xc = _center(self._pre(X))
        n = Xc.shape[-1]
        out = np.zeros(len(self.freqs))
        for k in range(len(self.freqs)):
            W = self.W if self.ensemble else self.W[:, [k]]
            Y = ref_signals(self.freqs[k], n, self.fs, self.nh)   # phase handled by CCA
            out[k] = cca_max_corr(W.T @ Xc, Y)
        return out

    def predict(self, X, offset_s=0.0):
        return int(np.argmax(self.scores(X, offset_s)))


# ================================================================ calibrated: TDCA
def _delay_embed(X, n_delay):
    """Time-delayed embedding: stack X, X shifted by 1..n_delay -> ((n_delay+1)*n_ch, T)."""
    n_ch, T = X.shape
    out = [X]
    for d in range(1, n_delay + 1):
        Xd = np.zeros_like(X)
        Xd[:, :T - d] = X[:, d:]
        out.append(Xd)
    return np.vstack(out)


class TDCA(_Pre):
    """Task-Discriminant Component Analysis — Liu et al. 2021.

    Three ideas on top of TRCA:
      1. time-delay embedding  -> uses temporal structure, not just spatial mixing
      2. projection of the embedded data onto each class's sinusoidal reference subspace,
         concatenated in time (augments the trial with its "ideal SSVEP" component)
      3. ONE discriminant filter learned LDA-style across all classes (between/within-class
         scatter) instead of an independent filter per class
    This is what makes it hold up at short windows, where per-class TRCA filters get noisy."""

    name = "tdca"
    needs_fit = True

    def __init__(self, freqs, fs, n_delay=4, n_components=8, n_harmonics=5, phases=None,
                 train_window=None, **_):
        self.freqs, self.fs = list(freqs), float(fs)
        self.n_delay, self.n_comp, self.nh = n_delay, n_components, n_harmonics
        self.phases = list(phases) if phases is not None else [0.0] * len(freqs)
        self.train_window = train_window
        self.W = None
        self.raw_templates = None      # (K, n_ch, T_long) — sliced by phase at predict time
        self._T = None

    def _proj(self, k, T, dt=0.0):
        """Projector onto class k's reference subspace, with the reference phase advanced by
        `dt` seconds so it matches a window starting dt after stimulus onset."""
        ph = self.phases[k] + 2 * np.pi * self.freqs[k] * dt
        Y = ref_signals(self.freqs[k], T, self.fs, self.nh, ph)
        Q, _ = qr(Y.T, mode="economic")               # (T, 2nh) orthonormal columns
        return Q @ Q.T

    def _augment(self, X, k, T, dt=0.0):
        """[delay-embedded | its projection onto ref-k] -> ((d+1)*n_ch, 2T)."""
        Xa = _delay_embed(_center(np.asarray(X, float))[:, :T], self.n_delay)
        return np.hstack([Xa, Xa @ self._proj(k, T, dt)])

    def _slice(self, k, n, offset_s):
        T = self.raw_templates[k]
        m = int(round((offset_s % (1.0 / self.freqs[k])) * self.fs))
        m = max(0, min(m, T.shape[1] - n))
        return T[:, m:m + n], m / self.fs

    def fit(self, X, y):
        X, y = self._pre(X), np.asarray(y)
        K = len(self.freqs)
        T = self.train_window or X.shape[-1]
        self._T = T
        # keep the FULL-length class means so an offset window can be sliced out of them
        self.raw_templates = {k: _center(X[y == k].mean(0)) for k in range(K)}
        feats = {k: np.stack([self._augment(x[:, :T], k, T) for x in X[y == k]])
                 for k in range(K)}
        mus = {k: feats[k].mean(0) for k in range(K)}
        grand = np.mean([mus[k] for k in range(K)], axis=0)

        Hb = np.hstack([(mus[k] - grand) for k in range(K)])                 # between-class
        Hw = np.hstack([(feats[k][i] - mus[k])
                        for k in range(K) for i in range(len(feats[k]))])    # within-class
        Sb, Sw = Hb @ Hb.T / K, Hw @ Hw.T / sum(len(feats[k]) for k in range(K))
        vals, vecs = eigh(_regularize(Sb), _regularize(Sw))
        idx = np.argsort(vals)[::-1][:self.n_comp]
        self.W = vecs[:, idx]                                               # (d*n_ch, n_comp)
        return self

    def scores(self, X, offset_s=0.0):
        X = self._pre(X)
        T = min(self._T, X.shape[-1])
        out = np.zeros(len(self.freqs))
        for k in range(len(self.freqs)):
            tmpl, dt = self._slice(k, T, offset_s)      # phase-matched template segment …
            a = (self.W.T @ self._augment(X[:, :T], k, T, dt)).ravel()
            b = (self.W.T @ self._augment(tmpl, k, T, dt)).ravel()   # … same reference phase
            out[k] = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
        return out

    def predict(self, X, offset_s=0.0):
        return int(np.argmax(self.scores(X, offset_s)))


# --------------------------------------------------------------------- factory
DECODERS = {"cca": CCA, "fbcca": FBCCA, "etrca": TRCA, "tdca": TDCA,
            "trca_cca": TRCA_CCA}


def make_decoder(name, freqs, fs, **kw):
    if name not in DECODERS:
        raise ValueError(f"unknown decoder {name!r}; pick from {list(DECODERS)}")
    return DECODERS[name](freqs=freqs, fs=fs, **kw)


# ------------------------------------------------------------------------- ITR
def itr_bits_per_min(accuracy, n_classes, seconds_per_selection):
    """Wolpaw ITR (bits/min). `seconds_per_selection` must include any inter-command gap."""
    P, N = float(np.clip(accuracy, 1e-9, 1 - 1e-9)), int(n_classes)
    if N < 2 or seconds_per_selection <= 0:
        return 0.0
    bits = np.log2(N) + P * np.log2(P) + (1 - P) * np.log2((1 - P) / (N - 1))
    return float(max(0.0, bits) * 60.0 / seconds_per_selection)

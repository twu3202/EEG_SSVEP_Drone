#!/usr/bin/env python
"""Synthetic SSVEP generator — realistic enough to validate decoders without hardware.

Models what actually limits short-window SSVEP decoding:
  * SSVEP = harmonic series at the stimulus frequency, amplitude falling with harmonic order,
    with a per-class phase and a ~120 ms cortical response latency
  * occipital-weighted spatial spread (Oz/O1/O2 strong, parietal weaker, frontal ~none)
  * 1/f background EEG + a spontaneous ALPHA bump at 10 Hz — the real confound, since it sits
    right on top of typical stimulus frequencies
  * per-trial amplitude jitter and (optionally) a bad/floating channel, like a dry cap
"""
from __future__ import annotations

import numpy as np

# posterior-ish subset of our 32-ch cap, ordered front -> back
POSTERIOR = ["P7", "P3", "PZ", "P4", "P8", "PO3", "PO4", "O1", "OZ", "O2"]
# how strongly each carries the SSVEP (occipital max)
_GAIN = {"P7": .25, "P3": .45, "PZ": .55, "P4": .45, "P8": .25,
         "PO3": .75, "PO4": .75, "O1": 1.0, "OZ": 1.0, "O2": 1.0}


def _pink(n, rng):
    x = rng.normal(0, 1, n)
    X = np.fft.rfft(x)
    f = np.arange(len(X)); f[0] = 1
    x = np.fft.irfft(X / np.sqrt(f), n=n)
    return x / (x.std() + 1e-12)


def make_trials(freqs, phases=None, n_trials=20, seconds=2.0, fs=250,
                ch_names=POSTERIOR, snr=0.55, alpha_uv=6.0, latency=0.12,
                n_harmonics=4, bad_channels=(), seed=0):
    """-> X (n_trials*K, n_ch, T) µV, y (n_trials*K,) class indices.

    `snr` scales the SSVEP against the background; 0.5–0.7 is a decent 32-ch dry cap on a
    good day, 0.3 is a poorly seated posterior electrode set."""
    rng = np.random.default_rng(seed)
    K, T = len(freqs), int(seconds * fs)
    phases = list(phases) if phases is not None else [0.0] * K
    t = np.arange(T) / fs
    gains = np.array([_GAIN.get(c, 0.15) for c in ch_names])
    X, y = [], []
    for k, (f, ph) in enumerate(zip(freqs, phases)):
        # harmonic series, amplitude ~ 1/h, shifted by the cortical response latency
        base = sum((1.0 / h) * np.sin(2 * np.pi * h * f * (t - latency) + h * ph)
                   for h in range(1, n_harmonics + 1) if h * f < fs / 2)
        base /= np.abs(base).max() + 1e-12
        for _ in range(n_trials):
            amp = snr * 10.0 * rng.uniform(0.75, 1.25)          # trial-to-trial gain jitter
            sig = np.outer(gains * amp, base)
            bg = np.stack([_pink(T, rng) * 10.0 for _ in ch_names])
            a_f = rng.uniform(9.5, 10.5)                         # spontaneous alpha
            a = np.outer(gains * alpha_uv * rng.uniform(0.5, 1.5),
                         np.sin(2 * np.pi * a_f * t + rng.uniform(0, 6.28)))
            trial = sig + bg + a + rng.normal(0, 2.0, (len(ch_names), T))
            for c in bad_channels:                               # floating / dead electrode
                if c in ch_names:
                    trial[ch_names.index(c)] = rng.normal(0, 40, T)
            X.append(trial); y.append(k)
    return np.asarray(X), np.asarray(y)

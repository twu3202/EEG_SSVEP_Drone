#!/usr/bin/env python
"""Shared calibration-file I/O.

Design rule, learned the hard way: **a recording session must never throw data away.**
An earlier version of calibrate.py saved only the 10 posterior channels, which silently made
it impossible to search the rest of the montage offline — and a session takes real effort to
collect. Everything is now stored:

  X            (n_trials, 32, n_samples) µV   ALL channels, always
  ch_names     (32,)
  posterior_idx           the SSVEP default subset, as indices — a convenience, not a filter
  ch_quality   (n_trials, 32)  per-trial, per-channel usability

`ch_quality` matters because electrode quality is TIME-VARYING: an electrode that rails at
the start of a session often recovers once it settles (or once you press it). Condemning it
globally throws away every good trial it recorded. So quality is stored per trial and per
channel, and analysis can mask channel×trial combinations instead of dropping whole channels.

    d = load_calib(path)                  # posterior subset (SSVEP default)
    d = load_calib(path, channels="all")  # every channel
    d = load_calib(path, channels=["O1", "OZ", "PZ"])
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POSTERIOR = ["P7", "P3", "PZ", "P4", "P8", "PO3", "PO4", "O1", "OZ", "O2"]
FULLSCALE_UV = (2 ** 23) * ((4.5e6 / (2 ** 23 - 1)) / 24)      # ADS1299 ±full scale ≈187.5 mV


def channel_quality(X, rail_frac=0.02, flat_uv=0.5, noisy_uv=300.0):
    """(n_trials, n_ch) usability flags — computed PER TRIAL, never globally.

    A channel is unusable in a given trial if it is clipping at the ADC rail, effectively
    flat, or non-physiologically noisy. Because it is per trial, an electrode that settles
    mid-session keeps all the trials it recorded well."""
    X = np.asarray(X, float)
    railed = (np.abs(X) > 0.97 * FULLSCALE_UV).mean(-1) > rail_frac
    sd = X.std(-1)
    return ~(railed | (sd < flat_uv) | (sd > noisy_uv))


def load_calib(path, channels="posterior"):
    z = np.load(path, allow_pickle=True)
    X = z["X"].astype(float)
    ch = [str(c) for c in z["ch_names"]]
    # older files stored only the posterior subset; newer ones store all 32
    if "X_full" in z:                                   # transitional layout
        X, ch = z["X_full"].astype(float), [str(c) for c in z["ch_names_full"]]
    q = (z["ch_quality"].astype(bool) if "ch_quality" in z
         else channel_quality(X))                       # derive it if the file predates it

    if channels == "all":
        keep = list(range(len(ch)))
    elif isinstance(channels, (list, tuple)):
        keep = [ch.index(c) for c in channels if c in ch]
    else:                                               # "posterior"
        if "posterior_idx" in z:
            keep = [int(i) for i in z["posterior_idx"]]
        else:
            keep = [ch.index(c) for c in POSTERIOR if c in ch] or list(range(len(ch)))

    meta = {}
    if "meta_json" in z:
        try:
            meta = json.loads(str(z["meta_json"]))
        except Exception:
            pass
    return dict(X=X[:, keep, :], y=z["y"].astype(int), fs=float(z["fs"]),
                freqs=list(np.asarray(z["freqs"], float)),
                phases=list(np.asarray(z["phases"], float)),
                names=[str(s) for s in z["names"]],
                ch=[ch[i] for i in keep], ch_all=ch, quality=q[:, keep],
                filled=z["filled"] if "filled" in z else None, meta=meta, path=str(path))


def quality_report(d):
    """Which channels were usable, and for how much of the session."""
    q = d["quality"]
    frac = q.mean(0)
    lines = []
    for i, c in enumerate(d["ch"]):
        lines.append((c, float(frac[i])))
    return lines

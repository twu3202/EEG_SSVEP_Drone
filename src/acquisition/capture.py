#!/usr/bin/env python
"""Continuous cap acquisition for online SSVEP — gap-filled, timing-exact.

The protocol layer (UDP framing, `0xA0…0xC0`, 24-bit → µV, board commands) is REUSED from
`EEG_MI/cap32_acquisition/` rather than forked, so protocol fixes land here automatically.
What this module adds is the part SSVEP specifically needs: a **continuous, timing-exact
ring buffer**.

Why dropped frames matter MORE for SSVEP than for motor imagery
---------------------------------------------------------------
A dropped UDP frame is a MISSING SAMPLE. If you just skip it, the recording's time axis
silently compresses — and every SSVEP decoder correlates the EEG against reference
sinusoids of an exact frequency AND phase:

  * CCA / FBCCA build `sin/cos(2π f t)` on the assumption that sample i is at time i/fs.
    Skipped samples shift later samples earlier, so a 10 Hz stimulus drifts off its 10 Hz
    reference — correlation drops.
  * eTRCA / TDCA are template-based; a shifted window no longer aligns with the template.
  * JFPM (the phase-coded stimulus planned in M1) encodes information IN THE PHASE, so a
    timing shift is not noise — it is a decoding error.

A single dropped frame at 250 Hz is a 4 ms shift = **14° of phase at 10 Hz**, and the error
ACCUMULATES over the window. So we always reconstruct the gap (linear interpolation) to keep
sample-index ↔ wall-clock exact, and report what fraction of a window was reconstructed so
the online loop can refuse to act on a contaminated window.

    stream = SsvepStream(fs=250, window_s=0.5)
    stream.start()
    X, filled = stream.read_window()      # X (n_ch, n_samples) µV, filled = 0..1
    if filled < 0.02:                     # <2 % reconstructed -> trust it
        k = clf.predict(X)

  python src/acquisition/capture.py --check          # verify the EEG_MI stack + fixes
  python src/acquisition/capture.py --probe 10       # 10 s live read, print link stats
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------- shared stack
EEG_MI_CANDIDATES = [
    Path.home() / "Projects/EEG_MI/cap32_acquisition",
    Path.home() / "Projects/EEG_MI/src/acquisition",
]


def _load_stack():
    """Import the shared protocol layer from EEG_MI and assert it carries the packet-loss
    fixes (otherwise an old copy would silently reintroduce the timing drift)."""
    for p in EEG_MI_CANDIDATES:
        if (p / "udp_lsl_bridge.py").exists():
            sys.path.insert(0, str(p))
            if (p.parent / "common").exists():
                sys.path.insert(0, str(p.parent))
            import udp_lsl_bridge as bridge
            for need in ("UdpSource", "parse_packet", "board_init", "_reframe"):
                if not hasattr(bridge, need):
                    raise ImportError(f"{p}/udp_lsl_bridge.py is missing {need} — stale copy?")
            return bridge, p
    raise ImportError("EEG_MI acquisition stack not found; looked in:\n  " +
                      "\n  ".join(str(p) for p in EEG_MI_CANDIDATES))


BRIDGE, STACK_PATH = _load_stack()


# --------------------------------------------------------------------- ring
class _Ring:
    """Lock-protected circular buffer that always hands back the newest N samples."""

    def __init__(self, n_ch, n):
        self.buf = np.zeros((n_ch, n), dtype=np.float32)
        self.gap = np.zeros(n, dtype=np.int8)        # 1 = reconstructed sample
        self.lock = threading.Lock()
        self.total = 0

    def append(self, chunk, filled=False):
        m = chunk.shape[1]
        if m == 0:
            return
        with self.lock:
            if m >= self.buf.shape[1]:
                self.buf[:] = chunk[:, -self.buf.shape[1]:]
                self.gap[:] = 1 if filled else 0
            else:
                self.buf = np.roll(self.buf, -m, axis=1)
                self.gap = np.roll(self.gap, -m)
                self.buf[:, -m:] = chunk
                self.gap[-m:] = 1 if filled else 0
            self.total += m

    def snapshot(self, n=None):
        with self.lock:
            b, g = self.buf.copy(), self.gap.copy()
        return (b, g) if n is None else (b[:, -n:], g[-n:])


# --------------------------------------------------------------------- stream
class SsvepStream:
    """Continuous, timing-exact EEG stream for online SSVEP decoding."""

    MAX_FILL = 2500              # ≥10 s at 250 Hz — beyond this, don't pretend to reconstruct

    def __init__(self, host="192.168.4.1", port=8086, fs=250, n_ch=32,
                 window_s=1.0, buffer_s=8.0):
        self.host, self.port, self.fs, self.n_ch = host, port, int(fs), int(n_ch)
        self.window = int(window_s * fs)
        self.ring = _Ring(n_ch, int(buffer_s * fs))
        self.recv = self.lost = self.filled = 0
        self._last_seq = None
        self._last_sample = None
        self._src = None
        self._thread = None
        self._running = False

    # ---- lifecycle ----
    def start(self, settle=1.5):
        self._src = BRIDGE.UdpSource(self.host, self.port)
        BRIDGE.board_init(self._src, self.fs)
        time.sleep(settle)                        # let the board_init transient pass
        if hasattr(BRIDGE, "drain"):
            BRIDGE.drain(self._src)               # …then discard it, so loss stats start clean
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        try:
            if self._src:
                self._src.send(BRIDGE.STOP)
        except OSError:
            pass

    # ---- reader ----
    def _run(self):
        self._src.sock.settimeout(2.0)
        try:
            for pkt in self._src.frames():
                if not self._running:
                    break
                p = BRIDGE.parse_packet(pkt)
                if p is None:
                    continue
                sample, seq, _trig = p
                s = sample.reshape(self.n_ch, 1).astype(np.float32)
                if self._last_seq is not None:
                    gap = (seq - self._last_seq - 1) % 256
                    if gap:
                        self.lost += gap
                        if self._last_sample is not None:
                            self._fill(gap, s)
                self._last_seq = seq
                self.ring.append(s)
                self._last_sample = s
                self.recv += 1
        except (socket.timeout, OSError):
            pass

    def _fill(self, n, nxt):
        """Reconstruct `n` missing samples so the window's time axis stays exact."""
        n = int(min(n, self.MAX_FILL))
        w = (np.arange(1, n + 1, dtype=np.float32) / (n + 1))[None, :]
        self.ring.append((self._last_sample + (nxt - self._last_sample) * w).astype(np.float32),
                         filled=True)
        self.filled += n

    # ---- consumer ----
    def read_window(self, n=None):
        """Newest window → (X (n_ch, n) µV, filled_fraction 0..1).
        Reject the window when `filled` is large: those samples are interpolated, not measured."""
        n = int(n or self.window)
        X, g = self.ring.snapshot(n)
        return X, float(g.mean())

    def ready(self):
        return self.ring.total >= self.window

    @property
    def loss_pct(self):
        return 100.0 * self.lost / max(1, self.recv + self.lost)

    def stats(self):
        return dict(received=self.recv, lost=self.lost, filled=self.filled,
                    loss_pct=round(self.loss_pct, 3))


# --------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify the shared EEG_MI stack")
    ap.add_argument("--probe", type=float, metavar="SEC", help="live read for N seconds")
    ap.add_argument("--host", default="192.168.4.1"); ap.add_argument("--port", type=int, default=8086)
    ap.add_argument("--sfreq", type=int, default=250)
    ap.add_argument("--window", type=float, default=0.5)
    args = ap.parse_args()

    if args.check or not args.probe:
        print(f"shared stack : {STACK_PATH}")
        print(f"  UdpSource / parse_packet / board_init / _reframe  ✔")
        lay = BRIDGE.LAYOUT
        print(f"  frame {lay.size} B · {lay.n_ch} ch · seq@byte{lay.seq_index} · "
              f"trigger@{lay.trigger_offset}")
        print(f"  gap-fill: implemented HERE (SsvepStream.MAX_FILL={SsvepStream.MAX_FILL})")
        if not args.probe:
            return

    st = SsvepStream(args.host, args.port, args.sfreq, window_s=args.window).start()
    print(f"\nreading {args.probe:.0f}s @ {args.sfreq} Hz, window {args.window}s …")
    t0 = time.time()
    try:
        while time.time() - t0 < args.probe:
            time.sleep(1.0)
            if st.ready():
                X, filled = st.read_window()
                print(f"[{time.time()-t0:5.1f}s] window {X.shape} · reconstructed "
                      f"{filled*100:5.2f}% · {st.stats()}")
    except KeyboardInterrupt:
        pass
    finally:
        st.stop()
    s = st.stats()
    print(f"\ntotal: recv {s['received']} · lost {s['lost']} ({s['loss_pct']}%) · "
          f"filled {s['filled']}")


if __name__ == "__main__":
    main()

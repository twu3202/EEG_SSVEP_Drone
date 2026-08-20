#!/usr/bin/env python
"""SSVEP calibration — record cued gaze trials and save them for eTRCA / TDCA.

This is the step that turns your 5-second CCA system into a 0.4-second one: eTRCA and TDCA
learn spatial filters and templates from YOUR OWN data, and that is where the speed comes
from. ~10 minutes of this buys the whole speed-up.

Protocol per trial (the standard cued-gaze design used by the public SSVEP benchmarks):

    CUE 1.0s          RECORD 3.0s                REST 0.5s
    amber ring on  ->  phase reset, gaze the     ->  blink / relax
    the target         cued target, EEG saved

Two details that matter and are easy to get wrong:
  * **Phase alignment** — the stimulus phase is RESET at each recording onset. eTRCA/TDCA
    average trials into a template and JFPM encodes information in the phase, so trials that
    began at random points of the flicker cycle would smear the templates.
  * **VEP latency** — the cortical response lags the stimulus by ~140 ms, so the epoch starts
    `--latency` after onset rather than at onset.

Output `calib/ssvep_<stamp>.npz` is exactly what `benchmark.py --calib` eats:
    X (n_trials, n_ch, n_samples) µV · y · freqs · phases · fs · ch_names · filled · meta

  python calibrate.py --sim                      # full dry run, no hardware (synthetic EEG)
  python calibrate.py --targets 12 --blocks 10   # the real session on the cap
  python calibrate.py --targets 4 --blocks 6     # quick 4-command session
then:
  python benchmark.py --calib ../../calib/ssvep_<stamp>.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src" / "acquisition"))
from stimulus import default_targets, make_stimulus, place      # noqa: E402
# import OUR synth before _cap_channels() puts EEG_MI's cap32_acquisition (which has its own
# synth.py) on sys.path — otherwise that one shadows this one.
from synth import make_trials as _make_trials                   # noqa: E402

CALIB = ROOT / "calib"
# posterior channels — SSVEP lives here. Decoding on all 32 adds frontal noise and, for
# TDCA (dimension = (delay+1)*n_ch), invites overfitting. We save both anyway.
POSTERIOR = ["P7", "P3", "PZ", "P4", "P8", "PO3", "PO4", "O1", "OZ", "O2"]


def _cap_channels():
    try:
        from capture import STACK_PATH                          # noqa: F401
        sys.path.insert(0, str(STACK_PATH))
        from montage import CAP32_CHANNELS
        return list(CAP32_CHANNELS)
    except Exception:
        return [f"ch{i}" for i in range(32)]


# ------------------------------------------------------------------ session
def _session_class():
    from PyQt6 import QtCore

    class Session(QtCore.QObject):
        """Cue → record → rest state machine, driven by QTimer so the flicker keeps running."""

        def __init__(self, stim, stream, targets, blocks, trial_s, cue_s, rest_s,
                     latency, fs, ch_idx, ch_names, break_every, on_done):
            super().__init__()
            self.stim, self.stream, self.targets = stim, stream, list(targets)
            self.blocks, self.trial_s, self.cue_s, self.rest_s = blocks, trial_s, cue_s, rest_s
            self.latency, self.fs = latency, fs
            self.ch_idx, self.ch_names = ch_idx, ch_names
            self.break_every, self.on_done = break_every, on_done
            self.n = int(round(trial_s * fs))
            self.rng = np.random.default_rng(7)
            self.order, self.bi, self.ti = [], -1, 0
            self.y, self.filled = [], []
            # Keep EVERY channel, every trial. A railed electrode often recovers mid-session,
            # and a session is expensive to collect — nothing gets discarded at record time.
            self.Xfull = []
            self.paused = False
            self._stall, self._last_recv = 0, None
            self.t = QtCore.QTimer(self); self.t.setSingleShot(True)
            self._t_start = time.time()

        # ---- flow ----
        def start(self):
            self._new_block()

        def _new_block(self):
            self.bi += 1
            if self.bi >= self.blocks:
                return self._finish()
            if self.bi and self.break_every and self.bi % self.break_every == 0:
                self.paused = True
                self.stim.set_phase("break")
                self.stim.set_cue(None, f"休息一下\n\n已完成 {self.bi}/{self.blocks} 组"
                                        f"({len(self.Xfull)} trials)\n\n按 SPACE 继续")
                return
            self.order = list(self.rng.permutation(len(self.targets)))
            self.ti = 0
            self._cue()

        def resume(self):
            self.paused = False
            self.order = list(self.rng.permutation(len(self.targets)))
            self.ti = 0
            self._cue()

        def _cue(self):
            if self.ti >= len(self.order):
                return self._new_block()
            tg = self.targets[self.order[self.ti]]
            done, total = len(self.Xfull), self.blocks * len(self.targets)
            self.stim.set_phase("cue")
            if tg.freq <= 0:
                self.stim.set_cue(None, f"休 息\n\n放松,不用盯任何东西\n\n{done}/{total}")
            else:
                self.stim.set_cue(tg.name,
                                  f"看 {tg.label}  ({tg.freq:.1f} Hz)\n\n"
                                  f"组 {self.bi+1}/{self.blocks}   ·   {done}/{total}")
            self.t.timeout.disconnect() if self.t.receivers(self.t.timeout) else None
            self.t.timeout.connect(self._record)
            self.t.start(int(self.cue_s * 1000))

        def _record(self):
            self.t.timeout.disconnect()
            tg = self.targets[self.order[self.ti]]
            self.stim.reset_phase()                       # phase-align every trial
            # NO centre text while recording: reading it drags the eyes off the flickering
            # tile, and SSVEP needs FIXATION on the target. The cue ring alone marks it.
            self.stim.set_phase("record")
            self.stim.set_cue(tg.name if tg.freq > 0 else None, "")
            self._epoch_target = self.order[self.ti]
            self.t.timeout.connect(self._grab)
            # wait latency + trial so the newest window IS the epoch we want
            self.t.start(int((self.latency + self.trial_s) * 1000))

        def _grab(self):
            self.t.timeout.disconnect()
            X, filled = self.stream.read_window(self.n)
            # WATCHDOG: if the link dies mid-session the reader thread just stops quietly and
            # every remaining trial would be recorded as zeros. Catch it on the first trial.
            recv = getattr(self.stream, "recv", None)
            flat = float(np.asarray(X).std()) < 1e-9
            if flat or (recv is not None and recv == self._last_recv):
                self._stall += 1
                if self._stall >= 2:
                    print(f"\n  ❌ 链路中断(第 {len(self.Xfull)+1} 个 trial 起没有新数据)—— 已停止。"
                          f"\n     已采到的 {len(self.Xfull)} 个 trial 会保存。检查 WiFi 是否跳回家庭网络。")
                    self.stim.set_phase("break")
                    self.stim.set_cue(None, "⚠ 链路中断\n\n已停止")
                    return self._finish()
            else:
                self._stall = 0
            self._last_recv = recv
            self.Xfull.append(np.asarray(X, np.float32))     # ALL channels, always
            self.y.append(int(self._epoch_target))
            self.filled.append(float(filled))
            # per-trial channel usability, so analysis can mask channel x trial pairs
            from calibio import channel_quality
            qv = channel_quality(np.asarray(X, float)[None])[0]
            n_bad = int((~qv).sum())
            bad = " ⚠丢包" if filled > 0.02 else (" ⚠恒定!" if flat else "")
            print(f"  block {self.bi+1:2d}  trial {len(self.Xfull):3d}  "
                  f"{self.targets[self._epoch_target].name:<11} "
                  f"{self.targets[self._epoch_target].freq:5.1f}Hz  "
                  f"recon {filled*100:4.1f}%  坏道 {n_bad:2d}/{len(qv)}{bad}")
            self.stim.set_phase("rest"); self.stim.set_cue(None, "·")
            self.ti += 1
            self.t.timeout.connect(self._cue)
            self.t.start(int(self.rest_s * 1000))

        def _finish(self):
            self.stim.set_phase("break")
            self.stim.set_cue(None, f"完成 ✓\n\n{len(self.Xfull)} trials")
            self.on_done(self)

    return Session


# ------------------------------------------------------------------- streams
class SimStream:
    """Stand-in for SsvepStream: returns synthetic SSVEP for whatever target is cued, so the
    whole session (timing, saving, benchmarking) can be dry-run with no hardware."""

    def __init__(self, targets, fs, ch_names, snr=0.8, seed=0):
        self.targets, self.fs, self.ch_names = targets, fs, ch_names
        self.snr, self.seed, self._k = snr, seed, 0
        self._make = _make_trials
        self._n = 0

    def cue(self, k):
        self._k = k

    def read_window(self, n):
        tg = self.targets[self._k]
        self._n += 1
        X, _ = self._make([tg.freq], [tg.phase], n_trials=1, seconds=n / self.fs,
                          fs=self.fs, ch_names=self.ch_names, snr=self.snr, seed=self.seed + self._n)
        return X[0], 0.0

    def ready(self):
        return True

    def stats(self):
        return dict(received=0, lost=0, filled=0, loss_pct=0.0, note="SIMULATED")

    def stop(self):
        pass


# ------------------------------------------------------------------ preflight
def _local_ips():
    import socket as _s
    out = []
    try:
        for info in _s.getaddrinfo(_s.gethostname(), None):
            ip = info[4][0]
            if ":" not in ip and ip not in out:
                out.append(ip)
    except OSError:
        pass
    return out


def preflight(stream, args, wait=6.0):
    """Refuse to start unless REAL data is arriving.

    A whole 7-minute session was once recorded as pure zeros because macOS had silently
    re-joined the home Wi-Fi (the cap's AP has no internet, so the system hops off it). The
    stream itself fails quietly — its reader thread just times out — so the session ran to
    completion and saved 120 all-zero trials. Never again: check frames AND that the signal
    actually varies, and abort loudly with the specific thing to fix."""
    print("\n预检链路 …", flush=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(0.4)
        if stream.recv > 0 and stream.ready():
            break
    X, _ = stream.read_window(min(stream.window, int(0.5 * args.sfreq)))
    varies = float(np.asarray(X).std()) > 1e-9
    if stream.recv > 0 and varies:
        print(f"  ✅ 收到 {stream.recv} 帧 · 丢包 {stream.loss_pct:.2f}% · "
              f"信号 std {np.asarray(X).std():.0f} µV — 开始\n")
        return True

    print("\n" + "=" * 62)
    print("  ❌ 没有收到有效数据 —— 已中止,不会浪费你的时间采一堆零")
    print(f"     收到帧数 {stream.recv} · 数据{'恒定(全零)' if not varies else '正常'}")
    ips = _local_ips()
    print(f"     本机 IP: {', '.join(ips) or '(取不到)'}")
    if not any(ip.startswith("192.168.4.") for ip in ips):
        print("     ⚠ 本机不在 192.168.4.x —— 没连到帽子的 AP(ESPBCI)。")
        print("       macOS 常会自动跳回有网的 WiFi:重连 ESPBCI,并在")
        print("       系统设置 → WiFi → 家里的网络 → 取消「自动加入」")
    else:
        print("     IP 段正确,但没有数据:确认帽子已开机、且没有别的程序")
        print("     (cap_gui / 厂商 main_ui / 之前的 calibrate)占着本地 2244 端口")
    print("=" * 62 + "\n")
    stream.stop()
    return False


# ---------------------------------------------------------------------- save
def save(sess, targets, fs, ch_names, ch_names_full, meta_extra, outdir=CALIB):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = outdir / f"ssvep_{stamp}.npz"
    from calibio import channel_quality
    X = np.asarray(sess.Xfull, np.float32)            # ALL channels — nothing discarded
    y = np.asarray(sess.y, np.int32)
    if X.size == 0 or float(X.std()) < 1e-9:
        print("\n  ❌ 所有 trial 都是恒定值(链路没通)—— 不保存这份空数据。")
        return None, {}
    qual = channel_quality(X)                         # (n_trials, n_ch), per trial
    # The saved channel names must match what was actually recorded: the real cap gives all
    # 32, the --sim stream only gives the posterior subset.
    saved_names = (list(ch_names_full) if X.shape[1] == len(ch_names_full)
                   else list(ch_names))
    post = [saved_names.index(c) for c in ch_names if c in saved_names]
    filled = np.asarray(sess.filled, np.float32)
    meta = dict(created=stamp, n_trials=int(len(y)), n_targets=len(targets),
                channels_saved=int(X.shape[1]),
                usable_frac_per_channel={c: round(float(qual[:, i].mean()), 3)
                                         for i, c in enumerate(saved_names)},
                blocks=sess.blocks, trial_s=sess.trial_s, cue_s=sess.cue_s,
                rest_s=sess.rest_s, latency_s=sess.latency, fs=float(fs),
                targets=[t.name for t in targets],
                freqs=[float(t.freq) for t in targets],
                phases=[float(t.phase) for t in targets],
                channels=list(ch_names), channels_full=list(ch_names_full),
                bad_trials=int((filled > 0.02).sum()), **meta_extra)
    np.savez_compressed(
        path, X=X, y=y, filled=filled, fs=float(fs),
        ch_quality=qual, posterior_idx=np.array(post, np.int32),
        freqs=np.array([t.freq for t in targets], float),
        phases=np.array([t.phase for t in targets], float),
        names=np.array([t.name for t in targets]),
        ch_names=np.array(saved_names),
        meta_json=json.dumps(meta, ensure_ascii=False, indent=1))
    with open(str(path).replace(".npz", ".json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    return path, meta


# ----------------------------------------------------------------------- run
def run(args):
    from PyQt6 import QtWidgets, QtCore
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    targets = default_targets(args.targets)
    if args.rest_class:
        # A single flickering target is ONE class — useless for training and, on screen,
        # indistinguishable from a frozen program. The gaze-vs-rest contrast is the real
        # stage-1 test, so add an explicit non-flickering REST class.
        from stimulus import Target
        cell = (0, 0) if args.targets == 1 else (1, 1)
        targets = list(targets) + [Target("idle", "休息", 0.0, 0.0, cell, False)]
    full = _cap_channels()
    keep = [c for c in POSTERIOR if c in full] or full
    ch_idx = [full.index(c) for c in keep]

    tile = args.tile or (0.55 if args.targets == 1 else 0.40 if args.targets <= 2
                         else 0.42 if args.targets <= 4 else 0.30)
    stim = make_stimulus(targets, mode="output")
    stim.tile = tile
    stim.solo = args.solo
    stim.waveform = args.waveform
    stim.setWindowTitle("SSVEP calibration")

    if args.sim:
        stream = SimStream(targets, args.sfreq, keep, snr=args.snr)
        ch_idx = list(range(len(keep)))          # SimStream already returns only `keep`
        link = "SIMULATED (no hardware)"
    else:
        from capture import SsvepStream
        stream = SsvepStream(args.host, args.port, args.sfreq,
                             n_ch=len(full), window_s=args.trial, buffer_s=args.trial + 4)
        stream.start()
        if not preflight(stream, args):
            return                       # never run a session against a dead link
        link = f"cap {args.host}:{args.port}"

    total = args.blocks * len(targets)
    per = args.cue + args.trial + args.rest + args.latency
    print(f"\nSSVEP 标定 · {len(targets)} 目标 × {args.blocks} 组 = {total} trials")
    print(f"  每 trial ≈ {per:.1f}s  →  约 {total*per/60:.1f} 分钟(含休息)")
    print(f"  记录通道 ({len(keep)}): {keep}")
    print(f"  链路: {link}")
    print(f"  频率: {[round(t.freq, 2) for t in targets]}"
          f"   (刷新率 {getattr(stim, 'refresh_hz', 0):.0f}Hz 的整数分频)\n")

    def done(sess):
        stats = stream.stats()
        path, meta = save(sess, targets, args.sfreq, keep, full,
                          dict(link=link, stimulus_fps=round(stim.stats()["fps"], 1),
                               stimulus_jitter_ms=round(stim.stats()["jitter_ms"], 2),
                               **{f"link_{k}": v for k, v in stats.items()}))
        print(f"\n{'='*62}")
        print(f"  保存: {path}")
        print(f"  {meta['n_trials']} trials · 刺激帧率 {meta['stimulus_fps']} Hz "
              f"(抖动 {meta['stimulus_jitter_ms']} ms)")
        if meta["bad_trials"]:
            print(f"  ⚠ {meta['bad_trials']} 个 trial 丢包 >2%(benchmark 会照常用,可自行剔除)")
        print(f"  链路: {stats}")
        print(f"{'='*62}")
        print(f"\n下一步 —— 用你自己的数据定 TDCA vs eTRCA 和工作点:\n"
              f"  python benchmark.py --calib {path}\n")
        QtCore.QTimer.singleShot(1500, app.quit)

    Session = _session_class()
    sess = Session(stim, stream, targets, args.blocks, args.trial, args.cue, args.rest,
                   args.latency, args.sfreq, ch_idx, keep, args.break_every, done)

    if args.sim:                                  # keep the fake stream in sync with the cue
        _orig = sess._record
        def _rec():
            stream.cue(sess.order[sess.ti]); _orig()
        sess._record = _rec

    def on_key(e):
        if e.key() == QtCore.Qt.Key.Key_Space and sess.paused:
            sess.resume()
        elif e.key() in (QtCore.Qt.Key.Key_Escape, QtCore.Qt.Key.Key_Q):
            print("\n中止 —— 已采集的 trial 仍会保存")
            if sess.X:
                done(sess)
            else:
                app.quit()
    stim.keyPressEvent = on_key

    idx, nscr, hz = place(stim, args.screen, args.windowed)
    g = stim.geometry(); rects, (_, _, _, s) = stim._rects()
    print(f"刺激窗在屏幕 {idx}/{nscr}(标称 {hz:.0f} Hz)· 窗口 {g.width()}×{g.height()}"
          f"{'(全屏)' if not args.windowed else '(窗口模式)'}")
    print(f"  瓦片边长 {s}px = 屏高的 {100*s/max(1,g.height()):.0f}%  ·  "
          f"{'单目标显示' if stim.solo else '全部同时闪烁'} · {stim.waveform} 波")
    print(f"  SPACE 继续 · ESC 中止\n")
    QtCore.QTimer.singleShot(1200, sess.start)
    app.exec()
    stream.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", type=int, default=12, choices=[1, 2, 3, 4, 5, 6, 7, 8, 12])
    ap.add_argument("--tile", type=float, default=None,
                    help="瓦片大小(占屏幕比例);少目标时自动放大")
    ap.add_argument("--blocks", type=int, default=10, help="每个目标采几次(=组数)")
    ap.add_argument("--trial", type=float, default=3.0, help="每 trial 记录秒数")
    ap.add_argument("--cue", type=float, default=1.0)
    ap.add_argument("--rest", type=float, default=0.5)
    ap.add_argument("--latency", type=float, default=0.14, help="VEP 皮层潜伏,跳过这段")
    ap.add_argument("--break-every", type=int, default=3, help="每几组休息一次(0=不休息)")
    ap.add_argument("--host", default="192.168.4.1"); ap.add_argument("--port", type=int, default=8086)
    ap.add_argument("--sfreq", type=int, default=250)
    ap.add_argument("--screen", type=int, default=None)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--rest-class", dest="rest_class", action="store_true", default=None,
                    help="加一个「休息」类(不闪烁)。目标数 ≤2 时默认开启")
    ap.add_argument("--no-rest-class", dest="rest_class", action="store_false")
    ap.add_argument("--solo", action="store_true",
                    help="只显示被提示的那一个目标(位置不变)。默认所有目标一起闪 —— "
                         "和已验证可行的 5s 系统、以及在线飞行条件一致")
    ap.add_argument("--waveform", default="square", choices=["square", "sine"],
                    help="square = 黑白翻转(VEP 更强,默认);sine = 正弦调制")
    ap.add_argument("--sim", action="store_true", help="合成 EEG 干跑(不接硬件)")
    ap.add_argument("--snr", type=float, default=0.8, help="--sim 的信噪比")
    args = ap.parse_args()
    if args.rest_class is None:
        args.rest_class = args.targets <= 2       # gaze-vs-rest is the point at this stage
    run(args)


if __name__ == "__main__":
    main()

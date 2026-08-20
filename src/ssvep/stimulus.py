#!/usr/bin/env python
"""Frame-accurate SSVEP stimulus with a pluggable centre panel.

The gaze problem: to drive SSVEP you must FIXATE a flickering target, so you cannot also be
looking somewhere else at the drone. The fix (used by the published 400 ms drone BCI) is one
window: flicker targets around the edge, and whatever you need to watch in the CENTRE, seen
in peripheral vision while you fixate a target.

Two centre modes — the two simulator versions:
    mode="output"  Sim A — big text/arrow of the decoded command + per-target confidence bars
    mode="mujoco"  Sim B — live frame from the MuJoCo Tello (chase cam or onboard FPV)

Frame accuracy: luminance is computed from the WALL CLOCK, not from a frame counter —
    lum(t) = 0.5 * (1 + sin(2*pi*f*t + phi))
so a dropped frame costs a little amplitude but never shifts the frequency or phase. The
widget measures its real repaint rate and jitter and reports them, because a 60 Hz panel with
bad timing silently destroys SSVEP no matter how good the decoder is.

  python stimulus.py --check                     # measure your display's real frame timing
  python stimulus.py --targets 4                 # Sim A: flicker + decoded-output centre
  python stimulus.py --targets 4 --mode mujoco   # Sim B: flicker + live MuJoCo drone
  python stimulus.py --screenshot out.png
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "control"))

FONT = "'PingFang SC','Microsoft YaHei','Helvetica Neue',Helvetica,Arial,sans-serif"

# SSVEP is NOT limited to a handful of targets — the standard benchmark speller uses 40, and
# 120–160-target VEP BCIs exist. More targets even RAISE the ITR (each selection carries more
# bits). We lay them out on an N×N grid ring with the centre cells reserved for the panel:
#   8 targets  -> 3×3 grid, 1 centre cell
#   12 targets -> 4×4 grid, 2×2 centre cells
# The practical limits are gaze eccentricity (peripheral targets give weaker SSVEP) and, for a
# DRONE, safety — which is why the risky commands need dwell confirmation, not target count.
# staged layouts: start with ONE huge central target and only add difficulty once each
# stage actually decodes. A 4x4 grid puts corner targets far into the periphery, where the
# SSVEP is much weaker — that is a bad place to START debugging.
GRID1 = {"forward": (0, 0)}                                   # single target, dead centre
GRID2 = {"left": (0, 1), "right": (2, 1)}                     # big, near-central pair
GRID4C = {"forward": (1, 0), "back": (1, 2), "left": (0, 1), "right": (2, 1)}
GRID8 = {"forward": (1, 0), "up": (2, 0), "left": (0, 1), "right": (2, 1),
         "takeoff": (0, 0), "land": (0, 2), "back": (1, 2), "down": (2, 2)}
GRID12 = {"takeoff": (0, 0), "forward": (1, 0), "up": (2, 0), "flip": (3, 0),
          "left": (0, 1), "right": (3, 1),
          "rotate_ccw": (0, 2), "rotate_cw": (3, 2),
          "land": (0, 3), "back": (1, 3), "down": (2, 3), "hover": (3, 3)}

# 12 frequencies 8.0–15.7 Hz in 0.7 steps (no 2nd harmonic lands on another target),
# with 0.5*pi phase steps = joint frequency-phase modulation.
FREQS = [round(8.0 + 0.7 * i, 1) for i in range(12)]
PHASES = [(i % 4) * 0.5 * np.pi for i in range(12)]

# For FEW targets, prefer frequencies that divide the display refresh rate exactly.
# refresh/n means every cycle contains a whole number of frames, so the square wave is
# bit-identical cycle after cycle — no frame-quantisation jitter smearing the peak. This set
# works on both 60 Hz (60/7, /6, /5, /4) and 120 Hz (120/14, /12, /10, /8) panels, is widely
# used, is well separated (≥1.4 Hz — comfortable even in a 2 s window whose resolution is
# 0.5 Hz), and no target's 2nd or 3rd harmonic lands on another (17.1 / 20 / 24 / 30 …).
FREQS4 = [60 / 7, 10.0, 12.0, 15.0]          # ≈ 8.571, 10, 12, 15

LABEL = {"forward": "前 ↑", "back": "后 ↓", "left": "左 ←", "right": "右 →",
         "up": "上升 ⇧", "down": "下降 ⇩", "takeoff": "起飞", "land": "降落",
         "rotate_cw": "右转 ↻", "rotate_ccw": "左转 ↺", "flip": "翻滚", "hover": "悬停"}
# order determines which frequency each command gets
ORDER12 = ["forward", "back", "left", "right", "up", "down",
           "rotate_cw", "rotate_ccw", "takeoff", "land", "flip", "hover"]
ORDER8 = ["forward", "back", "left", "right", "up", "down", "takeoff", "land"]


# Square (on/off) vs sine modulation. A sampled-sinusoid spends most of its time at
# intermediate greys, so its VEP is markedly weaker than a full black<->white square flip
# at the same frequency. Working low-tech SSVEP systems almost always use square. We default
# to square for response strength; sine remains available for maximum spectral purity.
WAVEFORM = "square"


# ------------------------------------------------------------------ AR glasses
# Preview mode for the Rokid Glasses port (M6). What limits SSVEP on a head-mounted
# see-through display is VISUAL ANGLE, not pixels — so to preview it honestly on a desktop
# monitor we draw a box that subtends the SAME angle the waveguide does, and lay the targets
# out inside it. That turns "will 12 targets fit?" into something you can look at today,
# with no glasses and no dev cable.
#
# Rokid Glasses (2025): binocular diffractive waveguide, 30° diagonal FOV, 640×480 per eye,
# single-colour green micro-LED. A 4:3 rectangle with a 30° diagonal is 24° × 18°.
#
# Two things the preview CANNOT show, and you must not forget:
#   1. BLACK IS TRANSPARENT. The waveguide only ADDS light, so real-world background shows
#      through everywhere this preview paints black. Outdoors that background can outshine
#      the display and collapse the contrast that actually drives the VEP.
#   2. The glasses' real refresh rate is UNKNOWN (not in any public spec — the panel family
#      is capable of 480 Hz, but what YodaOS configures is undocumented). Measure it on the
#      device before trusting any frequency choice.
GLASS_FOV_DIAG_DEG = 30.0
GLASS_RES = (640, 480)                        # per eye
GLASS_GREEN = (0, 255, 65)                    # single-colour green micro-LED


@dataclass
class GlassesView:
    """Where to draw, in monitor pixels, so the box subtends the glasses' true FOV."""
    px: tuple                                 # (w, h) in monitor pixels
    fov_deg: tuple                            # (h, v) in degrees
    distance_cm: float
    dpi: float

    @property
    def deg_per_px(self):
        return self.fov_deg[0] / self.px[0]


def glasses_view(screen, distance_cm=60.0, fov_diag=GLASS_FOV_DIAG_DEG, res=GLASS_RES):
    """Size the preview box for THIS monitor at THIS viewing distance.

    An object subtending angle t at distance D is 2*D*tan(t/2) wide. Convert that to pixels
    with the screen's PHYSICAL dpi (logicalDpi lies on scaled displays)."""
    import math
    aspect = res[0] / res[1]                              # 4:3
    diag_units = math.hypot(aspect, 1.0)                  # 5/3 for 4:3
    fov_h = fov_diag * aspect / diag_units
    fov_v = fov_diag * 1.0 / diag_units
    dpi = float(screen.physicalDotsPerInch()) if screen else 96.0
    if not (30.0 < dpi < 800.0):                          # implausible -> fall back
        dpi = 96.0
    px_per_cm = dpi / 2.54

    def ang_to_px(deg):
        return int(round(2.0 * distance_cm * math.tan(math.radians(deg) / 2.0) * px_per_cm))

    return GlassesView((ang_to_px(fov_h), ang_to_px(fov_v)), (fov_h, fov_v), distance_cm, dpi)


@dataclass
class Target:
    name: str          # drone command
    label: str         # what's written on the tile
    freq: float        # Hz
    phase: float       # radians (JFPM phase coding)
    cell: tuple        # (col, row) on the grid
    risky: bool = False


RISKY = {"takeoff", "land", "flip"}


def default_targets(n=4, freqs=None):
    """Targets laid out like a flight D-pad. Small n uses big, near-central tiles."""
    if n == 1:
        order, grid = ["forward"], GRID1
    elif n == 2:
        order, grid = ["left", "right"], GRID2
    elif n == 4:
        order, grid = ["forward", "back", "left", "right"], GRID4C
        freqs = freqs or FREQS4                       # refresh-locked set
    elif n <= 8:
        order, grid = ORDER8[:n], GRID8
    else:
        order, grid = ORDER12[:n], GRID12
    fq = list(freqs) if freqs else FREQS
    return [Target(name, LABEL[name], fq[i % len(fq)], PHASES[i % len(PHASES)],
                   grid[name], name in RISKY)
            for i, name in enumerate(order)]


def grid_size(n):
    return 1 if n == 1 else (3 if n <= 8 else 4)


# --------------------------------------------------------------------- widget
def _widget_class():
    from PyQt6 import QtWidgets, QtCore, QtGui

    class Stimulus(QtWidgets.QWidget):
        def __init__(self, targets, mode="output", tile=0.24, parent=None, glasses=None):
            super().__init__(parent)
            self.targets = list(targets)
            self.mode = mode
            self.tile = tile                    # tile size as a fraction of min(w, h)
            self.glasses = glasses              # GlassesView | None — AR preview geometry
            self.setStyleSheet("background:#000000;")
            self._t0 = time.perf_counter()
            self._frames, self._last, self._dts = 0, None, []
            self.output = None                  # decoded command name
            self.cue = None                     # calibration: which target to GAZE AT
            self.solo = False                   # draw ONLY the cued target (calibration)
            self.phase = "idle"                 # idle | cue | record | rest | break
            self.waveform = WAVEFORM            # "square" (stronger VEP) | "sine"
            self.banner = ""                    # big centre text during calibration
            self.scores = np.zeros(len(self.targets))
            self.status = ""
            self._img = None                    # QImage for mujoco mode
            self._running = True
            # Repaint ~once per display refresh. Painting far FASTER than the refresh rate
            # (measured: 745 Hz on a 120 Hz panel) without vsync causes TEARING: a single
            # displayed frame is stitched from several renders, so the tile shows horizontal
            # bands at different luminances. Spatially averaged that shrinks the effective
            # modulation depth — the stimulus looks correct frame-by-frame yet drives a much
            # weaker VEP. One repaint per refresh keeps each displayed frame uniform.
            hz = 60.0
            scr = QtWidgets.QApplication.instance().primaryScreen()
            if scr and scr.refreshRate() > 20:
                hz = scr.refreshRate()
            self.refresh_hz = hz
            self._timer = QtCore.QTimer(self)
            self._timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
            self._timer.timeout.connect(self.update)
            # exact refresh period (120 Hz -> 8 ms). A previous "-1 ms for safety" produced
            # 143 Hz on a 120 Hz panel — more renders than the display can show, which just
            # burns CPU. Luminance comes from the wall clock, so being a hair slow costs
            # nothing; overshooting the refresh rate buys nothing.
            self._timer.start(max(1, int(round(1000.0 / hz))))

        # ---- inputs from the online loop ----
        def set_output(self, cmd, scores=None, status=""):
            self.output = cmd
            if scores is not None:
                self.scores = np.asarray(scores, float)
            self.status = status

        def reset_phase(self):
            """Restart all target phases at t=0.

            Calibration trials MUST be phase-aligned: eTRCA/TDCA average trials into a
            template, and JFPM carries information in the phase, so if each trial started at
            a random point of the flicker cycle the templates would smear out. Call this at
            every trial's recording onset (the public SSVEP benchmarks do the same)."""
            self._t0 = time.perf_counter()

        def set_cue(self, name, banner=""):
            self.cue = name
            self.banner = banner

        def set_phase(self, phase):
            """cue: show WHERE the target is, static (no flicker yet).
            record: only the flickering target, nothing else on screen.
            rest/break: no tiles at all, instructions front and centre.
            Text is only ever drawn when we are NOT recording, so it can never pull
            fixation off the target during the epoch that actually matters."""
            self.phase = phase

        def set_image(self, rgb):
            """rgb: (h, w, 3) uint8 from MuJoCoDrone.render()."""
            from PyQt6 import QtGui as _g
            h, w, _ = rgb.shape
            buf = np.ascontiguousarray(rgb)
            self._img = _g.QImage(buf.data, w, h, 3 * w, _g.QImage.Format.Format_RGB888).copy()

        # ---- timing ----
        def stats(self):
            d = np.array(self._dts[-600:]) if self._dts else np.array([0.0])
            return dict(fps=1.0 / d.mean() if d.mean() > 0 else 0.0,
                        jitter_ms=float(d.std() * 1000), frames=self._frames,
                        worst_ms=float(d.max() * 1000) if d.size else 0.0)

        def keyPressEvent(self, e):
            from PyQt6 import QtCore as _c
            if e.key() in (_c.Qt.Key.Key_Escape, _c.Qt.Key.Key_Q):
                self._running = False
                self.close()

        # ---- painting ----
        def _rects(self):
            """Place tiles on an N×N grid ring; the centre cells are the panel."""
            w, h = self.width(), self.height()
            N = grid_size(len(self.targets))
            if self.glasses:
                # Lay out inside the waveguide's angular footprint, not the whole monitor.
                # This is the entire point of the preview: on a 24°×18° display the same
                # grid that is comfortable on a 27" monitor becomes badly crowded.
                gw, gh = self.glasses.px
                cell = int(min(gw, gh) * 0.96 / N)
            else:
                cell = int(min(w, h) * 0.96 / N)
            s = int(cell * 0.80)                       # tile size, rest is gap
            cx, cy = w // 2, h // 2
            out = {}
            for t in self.targets:
                col, row = t.cell
                x = int(cx + (col - (N - 1) / 2) * cell - s / 2)
                y = int(cy + (row - (N - 1) / 2) * cell - s / 2)
                out[t.name] = (x, y, s, s)
            n_centre = N - 2                            # 1 cell for 3×3, 2 cells for 4×4
            cw = int(n_centre * cell + (cell - s) * 0.7)
            return out, (cx, cy, cw, s)

        def paintEvent(self, _):
            from PyQt6 import QtGui, QtCore
            now = time.perf_counter()
            if self._last is not None:
                self._dts.append(now - self._last)
            self._last = now
            self._frames += 1
            t = now - self._t0

            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
            p.fillRect(self.rect(), QtGui.QColor("#000000"))
            rects, (cx, cy, cw, s) = self._rects()

            # ---- AR preview: outline the waveguide's real angular footprint ----
            # Everything outside this box does not exist on the glasses. Everything black
            # INSIDE it is transparent on the glasses — you would see the room through it.
            if self.glasses:
                gw, gh = self.glasses.px
                gx, gy = cx - gw // 2, cy - gh // 2
                p.setPen(QtGui.QPen(QtGui.QColor("#243044"), 2,
                                    QtCore.Qt.PenStyle.DashLine))
                p.drawRect(gx, gy, gw, gh)
                p.setPen(QtGui.QColor("#3d4b63"))
                f = p.font(); f.setPointSizeF(11); f.setBold(False); p.setFont(f)
                p.drawText(QtCore.QRect(gx, gy - 22, gw, 20),
                           QtCore.Qt.AlignmentFlag.AlignLeft,
                           f"Rokid Glasses 视场 {self.glasses.fov_deg[0]:.0f}°×"
                           f"{self.glasses.fov_deg[1]:.0f}° @ {self.glasses.distance_cm:.0f}cm"
                           f"   (框外眼镜上不存在;框内黑色=透明)")

            # ---- flicker tiles: sampled-sinusoid luminance from wall clock ----
            hide_tiles = self.phase in ("rest", "break")
            for i, tg in enumerate(self.targets):
                if hide_tiles:
                    continue
                if self.solo and self.cue is not None and tg.name != self.cue:
                    continue                    # calibration: only the cued tile is shown,
                                                # at its FULL-LAYOUT position (gaze still varies)
                if tg.freq <= 0:                # the REST class: a target that never flickers
                    continue
                if self.phase == "cue":
                    lum = 0.62                                # static: shows WHERE, no flicker
                elif self.waveform == "square":
                    lum = float(np.sin(2 * np.pi * tg.freq * t + tg.phase) >= 0)
                else:
                    lum = 0.5 * (1.0 + np.sin(2 * np.pi * tg.freq * t + tg.phase))
                x, y, ww, hh = rects[tg.name]
                if self.glasses:
                    # Single-colour green micro-LED: only the green channel exists. Green
                    # (~525 nm) sits near the photopic sensitivity peak, so this costs the
                    # VEP nothing — it is the ONE spec of these glasses that helps us.
                    r, gg, b = GLASS_GREEN
                    col = QtGui.QColor(int(r * lum), int(gg * lum), int(b * lum))
                else:
                    g = int(round(255 * lum))
                    col = QtGui.QColor(g, g, g)
                p.fillRect(x, y, ww, hh, col)
                # label + a selection ring, drawn in a colour that doesn't modulate
                sel = (self.output == tg.name)
                cued = (self.cue == tg.name)
                p.setPen(QtGui.QPen(
                    QtGui.QColor("#f39c12" if cued else "#2ecc71" if sel else "#606060"),
                    10 if cued else 6 if sel else 2))
                p.drawRect(x - 4, y - 4, ww + 8, hh + 8)
                # Label BELOW the tile, not on it: text drawn on the tile freezes part of the
                # modulated area and reduces the effective contrast driving the response.
                p.setPen(QtGui.QColor("#8b95a5"))
                f = p.font(); f.setPointSizeF(max(10.0, s * 0.085)); f.setBold(False); p.setFont(f)
                p.drawText(QtCore.QRect(x, y + hh + 2, ww, int(s * 0.22)),
                           QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop,
                           f"{tg.label} {tg.freq:.1f}Hz")

            # ---- centre panel ----
            # While RECORDING the centre stays empty — text there is exactly the fixation
            # bait that pulled the eyes off the target. Outside the epoch, instructions and
            # progress must be visible (otherwise a break prompt is invisible and the session
            # looks frozen), so draw the banner over the whole window regardless of layout.
            if self.phase != "record" and self.banner:
                p.setPen(QtGui.QColor("#e8edf4"))
                fnt = p.font(); fnt.setPointSizeF(max(17.0, s * 0.13)); fnt.setBold(True)
                p.setFont(fnt)
                p.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, self.banner)
                p.end(); return
            if cw <= 0 or self.phase == "record" or (self.solo and self.cue is not None):
                p.end(); return
            crect = QtCore.QRect(cx - cw // 2, cy - cw // 2, cw, cw)
            p.fillRect(crect, QtGui.QColor("#12151a"))
            if self.mode == "mujoco" and self._img is not None:
                img = self._img.scaled(crect.size(),
                                       QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                       QtCore.Qt.TransformationMode.SmoothTransformation)
                p.drawImage(crect.center() - QtCore.QPoint(img.width() // 2, img.height() // 2), img)
            elif self.banner:
                p.setPen(QtGui.QColor("#e8edf4"))
                f = p.font(); f.setPointSizeF(max(15.0, s * 0.16)); f.setBold(True); p.setFont(f)
                p.drawText(crect, QtCore.Qt.AlignmentFlag.AlignCenter, self.banner)
            else:
                self._paint_output(p, crect, s)
            self._paint_scores(p, crect)
            if self.status:
                p.setPen(QtGui.QColor("#8b95a5"))
                f = p.font(); f.setPointSizeF(12); f.setBold(False); p.setFont(f)
                p.drawText(QtCore.QRect(0, self.height() - 34, self.width(), 28),
                           QtCore.Qt.AlignmentFlag.AlignCenter, self.status)
            p.end()

        def _paint_output(self, p, crect, s):
            from PyQt6 import QtGui, QtCore
            name = self.output or "—"
            arrow = {"forward": "↑", "back": "↓", "left": "←", "right": "→",
                     "up": "⇧", "down": "⇩", "takeoff": "⤒", "land": "⤓"}.get(name, "·")
            colour = "#2ecc71" if self.output else "#5a6472"
            p.setPen(QtGui.QColor(colour))
            f = p.font(); f.setPointSizeF(max(28.0, s * 0.55)); f.setBold(True); p.setFont(f)
            p.drawText(crect.adjusted(0, -int(s * 0.18), 0, -int(s * 0.18)),
                       QtCore.Qt.AlignmentFlag.AlignCenter, arrow)
            f.setPointSizeF(max(13.0, s * 0.17)); p.setFont(f)
            p.drawText(crect.adjusted(0, int(s * 0.42), 0, int(s * 0.42)),
                       QtCore.Qt.AlignmentFlag.AlignCenter,
                       name if self.output else "无判决 · hover")

        def _paint_scores(self, p, crect):
            """Small confidence bars — lets you see the decoder working in real time."""
            from PyQt6 import QtGui, QtCore
            if self.scores is None or not len(self.scores):
                return
            n = len(self.targets)
            bh = max(3, min(8, int((crect.height() * 0.30) / max(1, n)) - 2))
            bw = crect.width() - 24
            x0, y0 = crect.left() + 12, crect.bottom() - 10 - n * (bh + 2)
            mx = float(np.max(self.scores)) or 1.0
            for i, tg in enumerate(self.targets):
                v = float(self.scores[i]) / mx
                y = y0 + i * (bh + 2)
                p.fillRect(x0, y, bw, bh, QtGui.QColor("#20252e"))
                col = "#2ecc71" if self.output == tg.name else "#3a6ea5"
                p.fillRect(x0, y, int(bw * max(0.0, min(1.0, v))), bh, QtGui.QColor(col))

    return Stimulus


def make_stimulus(targets, mode="output", glasses=None):
    return _widget_class()(targets, mode=mode, glasses=glasses)


def run_glasses(n=4, distance_cm=60.0, screen=None, windowed=False, seconds=None,
                waveform=WAVEFORM):
    """AR preview — the same stimulus drawn at the angular size the Rokid Glasses would give.

    Sit at `distance_cm` from the monitor and the dashed box subtends exactly what the
    waveguide does. Use it to answer, before buying a dev cable, the question that actually
    decides the layout: how many targets can you separate inside 24°×18°?

    Compare `--glasses --targets 4` against `--glasses --targets 12`. If the 12-target tiles
    look crowded here, they will be worse on the glasses, because the preview flatters them:
    it is opaque, the room behind it is not showing through, and the contrast is a monitor's
    rather than an additive see-through display's."""
    from PyQt6 import QtWidgets, QtCore
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    scr = app.screens()
    i = (1 if len(scr) > 1 else 0) if screen is None else max(0, min(screen, len(scr) - 1))
    gv = glasses_view(scr[i], distance_cm)

    targets = default_targets(n)
    w = make_stimulus(targets, mode="output", glasses=gv)
    w.waveform = waveform
    w.set_output(None, np.zeros(n))

    tile_deg = gv.deg_per_px * (min(gv.px) * 0.96 / grid_size(n)) * 0.80
    print(f"\n  屏幕物理 DPI    : {gv.dpi:.0f}")
    print(f"  视距            : {distance_cm:.0f} cm")
    print(f"  眼镜视场        : {gv.fov_deg[0]:.1f}° × {gv.fov_deg[1]:.1f}°"
          f"  → 屏幕上 {gv.px[0]}×{gv.px[1]} px")
    print(f"  {n} 目标时每块   : 约 {tile_deg:.1f}° 视角")
    if tile_deg < 2.0:
        print("  ⚠ 单块 < 2° —— 太小,SSVEP 幅度会明显下降,且相邻目标串扰严重")
    elif tile_deg < 3.5:
        print("  ⚠ 单块 2–3.5° —— 偏小,建议减少目标数")
    else:
        print("  ✅ 单块 ≥ 3.5° —— 尺寸合理")
    if max(gv.px) > min(scr[i].geometry().width(), scr[i].geometry().height()):
        print("  ⚠ 预览框比屏幕还大 —— 坐远一点,或用 --distance 调小")

    def tick():
        st = w.stats()
        w.status = (f"[AR 预览 · 非真机] {n} 目标 · 单块≈{tile_deg:.1f}° · "
                    f"{waveform} · 帧率 {st['fps']:.0f}Hz 抖动 {st['jitter_ms']:.1f}ms")
    t = QtCore.QTimer(); t.timeout.connect(tick); t.start(250)

    place(w, screen, windowed)
    if seconds:
        QtCore.QTimer.singleShot(int(seconds * 1000), app.quit)
    app.exec()


def place(widget, screen_idx=None, windowed=False):
    from PyQt6 import QtWidgets
    app = QtWidgets.QApplication.instance()
    scr = app.screens()
    i = (1 if len(scr) > 1 else 0) if screen_idx is None else max(0, min(screen_idx, len(scr) - 1))
    geo = scr[i].geometry()
    if windowed:
        widget.setGeometry(geo.x() + 60, geo.y() + 60, 1000, 1000); widget.show()
    else:
        widget.setGeometry(geo); widget.showFullScreen()
    widget.raise_(); widget.activateWindow()
    return i, len(scr), scr[i].refreshRate()


# ----------------------------------------------------------------------- modes
def run_check(seconds=6.0, n=4):
    """Measure the display's real frame timing — do this BEFORE trusting any SSVEP result."""
    from PyQt6 import QtWidgets, QtCore
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = make_stimulus(default_targets(n))
    idx, nscr, hz = place(w, windowed=True)
    w.status = f"测量帧率中… {seconds:.0f}s (ESC 退出)"
    QtCore.QTimer.singleShot(int(seconds * 1000), app.quit)
    app.exec()
    st = w.stats()
    print(f"\n  显示器标称刷新率 : {hz:.1f} Hz (screen {idx} of {nscr})")
    print(f"  实测重绘率       : {st['fps']:.1f} Hz   ({st['frames']} frames)")
    print(f"  帧间抖动 (std)   : {st['jitter_ms']:.2f} ms")
    print(f"  最坏一帧         : {st['worst_ms']:.1f} ms")
    ok = st["jitter_ms"] < 3.0 and st["fps"] > 45
    print("\n  " + ("✅ 时序可用于 SSVEP" if ok else
                    "⚠ 时序偏差较大 —— 关掉其他程序/外接屏,或降低刺激目标数"))
    print("  注:亮度按墙钟时间计算,掉帧只损失幅度、不会改变频率。")


def run_sim(n=4, mode="output", screen=None, windowed=False, seconds=None):
    """Sim A (mode=output) / Sim B (mode=mujoco) driven by a FAKE decoder, so you can see the
    whole loop before any EEG is involved. Replace `fake_decode` with the real online loop."""
    from PyQt6 import QtWidgets, QtCore
    sys.path.insert(0, str(HERE.parent / "control"))
    from drone import SafePilot, SafetyConfig, SimDrone

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    targets = default_targets(n)
    w = make_stimulus(targets, mode=mode)

    if mode == "mujoco":
        from sim_mujoco import MuJoCoDrone
        drone = MuJoCoDrone(verbose=False); drone.connect(); drone.start(); drone.takeoff()
    else:
        drone = SimDrone(verbose=False); drone.connect(); drone.takeoff()
    pilot = SafePilot(drone, SafetyConfig(step_cm=30, min_interval=0.4, hover_after=1.2,
                                          land_after=1e9, allow_risky=True, dwell_windows=3))

    rng = np.random.default_rng(0)
    state = {"k": 0, "t": time.time()}

    def fake_decode():
        """Stand-in for the real decoder: drifts between targets with noisy scores."""
        if time.time() - state["t"] > 2.5:
            state["k"] = int(rng.integers(0, len(targets))); state["t"] = time.time()
        s = rng.uniform(0.1, 0.4, len(targets)); s[state["k"]] = rng.uniform(0.7, 1.0)
        return targets[state["k"]].name, s

    def tick():
        cmd, scores = fake_decode()
        did = pilot.update(cmd, float(np.max(scores)))
        w.set_output(cmd, scores,
                     f"[模拟解码器] 指令={did or '—'}   "
                     f"帧率 {w.stats()['fps']:.0f}Hz 抖动 {w.stats()['jitter_ms']:.1f}ms")
        if mode == "mujoco":
            w.set_image(drone.render("chase", 520, 400))
    t = QtCore.QTimer(); t.timeout.connect(tick); t.start(250)     # 4 Hz decision loop

    place(w, screen, windowed)
    if seconds:
        QtCore.QTimer.singleShot(int(seconds * 1000), app.quit)
    app.exec()
    if mode == "mujoco":
        drone.stop()


def screenshot(out, n=4, mode="output", glasses=False, distance_cm=60.0):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    targets = default_targets(n)
    gv = None
    if glasses:
        # Offscreen has no real screen to query, so glasses_view() falls back to 96 dpi.
        # That is fine for a picture — only the on-screen preview needs true physical size.
        gv = glasses_view(app.primaryScreen(), distance_cm)
    w = make_stimulus(targets, mode=mode, glasses=gv); w.resize(980, 980)
    if mode == "mujoco":
        from sim_mujoco import MuJoCoDrone
        d = MuJoCoDrone(verbose=False); d.takeoff()
        d.step(1200); d.move("forward", 40); d.step(900)
        w.set_image(d.render("chase", 520, 400))
    rng = np.random.default_rng(3)
    sc = rng.uniform(0.15, 0.4, n); sc[min(2, n - 1)] = 0.95
    w.set_output(targets[min(2, n - 1)].name, sc, "Sim A:中间显示解码输出 · 四周闪烁目标")
    if mode == "mujoco":
        w.status = "Sim B:中间是 MuJoCo 物理仿真的 Tello(第一人称/追尾视角)"
    w.show(); app.processEvents(); w.repaint()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    w.grab().save(str(out)); print("saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", type=int, default=4, choices=[1,2,3,4,5,6,7,8,12])
    ap.add_argument("--tile", type=float, default=None, help="tile size fraction")
    ap.add_argument("--waveform", default=WAVEFORM, choices=["square", "sine"])
    ap.add_argument("--mode", default="output", choices=["output", "mujoco"])
    ap.add_argument("--check", action="store_true", help="measure display frame timing")
    ap.add_argument("--screen", type=int, default=None)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--screenshot", default=None)
    ap.add_argument("--glasses", action="store_true",
                    help="AR preview: draw at the Rokid Glasses' true 24°x18° visual angle")
    ap.add_argument("--distance", type=float, default=60.0,
                    help="viewing distance in cm, for --glasses (default 60)")
    args = ap.parse_args()
    if args.check:
        run_check(n=args.targets)
    elif args.screenshot:
        screenshot(args.screenshot, args.targets, args.mode, args.glasses, args.distance)
    elif args.glasses:
        run_glasses(args.targets, args.distance, args.screen, args.windowed,
                    args.seconds, args.waveform)
    else:
        run_sim(args.targets, args.mode, args.screen, args.windowed, args.seconds)


if __name__ == "__main__":
    main()

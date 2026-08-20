#!/usr/bin/env python
"""Drone back-ends behind one interface + the safety layer.

    SimDrone   — virtual Tello: same commands, tracks pose, prints/plots. No hardware, no
                 WiFi conflict. Develop the whole BCI against this.
    TelloDrone — real Tello via djitellopy (M4).
    SafePilot  — the layer that must sit between the decoder and ANY drone:
                   * idle  -> hover (never "keep doing the last command")
                   * dead-man: no confident decision for `hover_after` s -> hover,
                     for `land_after` s -> land
                   * rate limiting + per-command distance caps
                   * takeoff/land/flip gated behind explicit confirmation

  python drone.py --demo        # drive the simulator with a scripted command stream
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

# Tello motion commands we use. Distances in cm, rotations in degrees, per SDK.
MOVES = ("forward", "back", "left", "right", "up", "down")
ROTATES = ("rotate_cw", "rotate_ccw")
# Commands that are hard to undo or can hurt the drone — these need DWELL confirmation
# (several consecutive agreeing decisions = sustained gaze), never a single window.
RISKY = ("takeoff", "land", "flip")


# ------------------------------------------------------------------ back-ends
class SimDrone:
    """Virtual Tello — same command surface, tracks pose so you can sanity-check control."""

    def __init__(self, verbose=True):
        self.x = self.y = self.z = 0.0        # cm; z = altitude
        self.yaw = 0.0                        # degrees
        self.flying = False
        self.log = []
        self.verbose = verbose

    def _say(self, msg):
        self.log.append((time.time(), msg))
        if self.verbose:
            print(f"    [sim] {msg:<22} pos=({self.x:+6.0f},{self.y:+6.0f},{self.z:5.0f})cm")

    def connect(self):
        self._say("connect"); return True

    def takeoff(self):
        self.flying, self.z = True, 80.0; self._say("takeoff")

    def land(self):
        self.flying, self.z = False, 0.0; self._say("land")

    def hover(self):
        self._say("hover")

    def move(self, direction, cm):
        if not self.flying:
            self._say(f"IGNORED {direction} (not flying)"); return
        d = {"forward": ("y", +1), "back": ("y", -1), "left": ("x", -1), "right": ("x", +1),
             "up": ("z", +1), "down": ("z", -1)}[direction]
        setattr(self, d[0], getattr(self, d[0]) + d[1] * cm)
        self.z = max(0.0, self.z)
        self._say(f"{direction} {cm}cm")

    def rotate(self, direction, deg):
        if not self.flying:
            self._say(f"IGNORED {direction} (not flying)"); return
        self.yaw = (self.yaw + (deg if direction == "rotate_cw" else -deg)) % 360
        self._say(f"{direction} {deg}deg -> yaw {self.yaw:.0f}")

    def flip(self, direction="f"):
        if self.flying:
            self._say(f"flip {direction}")

    def battery(self):
        return 100


class TelloDrone:
    """Real Tello via djitellopy (M4). Requires the Mac to be on the drone's WiFi."""

    def __init__(self, verbose=True):
        from djitellopy import Tello           # imported lazily: only needed for real flight
        self.t = Tello()
        self.verbose = verbose
        self.flying = False

    def connect(self):
        self.t.connect()
        if self.verbose:
            print(f"    [tello] connected, battery {self.t.get_battery()}%")
        return True

    def takeoff(self):
        self.t.takeoff(); self.flying = True

    def land(self):
        self.t.land(); self.flying = False

    def hover(self):
        self.t.send_rc_control(0, 0, 0, 0)     # zero velocities = hold position

    def move(self, direction, cm):
        cm = int(max(20, min(500, cm)))        # Tello SDK accepts 20–500 cm
        getattr(self.t, f"move_{direction}")(cm)

    def rotate(self, direction, deg):
        deg = int(max(1, min(360, deg)))
        (self.t.rotate_clockwise if direction == "rotate_cw"
         else self.t.rotate_counter_clockwise)(deg)

    def flip(self, direction="f"):
        self.t.flip(direction)

    def battery(self):
        return self.t.get_battery()


# ------------------------------------------------------------------ safety layer
@dataclass
class SafetyConfig:
    step_cm: int = 30              # distance per accepted command
    step_deg: int = 30             # rotation per accepted command
    dwell_windows: int = 3         # consecutive agreeing decisions needed for a RISKY command
    min_interval: float = 0.35     # s between commands sent to the drone (rate limit)
    hover_after: float = 1.0       # s with no confident decision -> hover
    land_after: float = 8.0        # s with no confident decision -> land
    allow_risky: bool = False      # takeoff/land/flip from the BCI? default NO
    confidence: float = 0.0        # minimum score to act (set from your calibration)


@dataclass
class SafePilot:
    """Turns decoder output into safe drone commands.

    Feed it `update(command, score)` every decision window — including `None` when the
    decoder is not confident. It decides what (if anything) actually reaches the drone."""

    drone: object
    cfg: SafetyConfig = field(default_factory=SafetyConfig)
    _last_cmd_t: float = 0.0
    _last_ok_t: float = field(default_factory=time.time)
    _hovering: bool = False
    _landed_by_safety: bool = False
    _streak_cmd: str = ""
    _streak_n: int = 0

    def update(self, command, score=1.0, now=None):
        """command: one of MOVES / RISKY / None (=no confident decision). Returns what it did."""
        now = now or time.time()
        confident = command is not None and score >= self.cfg.confidence

        if not confident:
            idle = now - self._last_ok_t
            if idle >= self.cfg.land_after and getattr(self.drone, "flying", False) \
                    and not self._landed_by_safety:
                self.drone.land(); self._landed_by_safety = True
                return "SAFETY-LAND"
            if idle >= self.cfg.hover_after and not self._hovering:
                self.drone.hover(); self._hovering = True
                return "hover"
            return None

        self._last_ok_t = now
        # dwell: a risky command must be held for several consecutive windows
        self._streak_n = self._streak_n + 1 if command == self._streak_cmd else 1
        self._streak_cmd = command
        if command in RISKY:
            if not self.cfg.allow_risky:
                return f"BLOCKED:{command}"                   # disabled entirely
            if self._streak_n < self.cfg.dwell_windows:
                return f"DWELL:{command} {self._streak_n}/{self.cfg.dwell_windows}"
        if now - self._last_cmd_t < self.cfg.min_interval:
            return None                                       # rate-limited
        self._last_cmd_t, self._hovering = now, False

        if command in MOVES:
            self.drone.move(command, self.cfg.step_cm); return command
        if command in ROTATES:
            self.drone.rotate(command, self.cfg.step_deg); return command
        if command == "hover":
            self.drone.hover(); self._hovering = True; return "hover"
        if command == "takeoff":
            self.drone.takeoff(); self._landed_by_safety = False; return "takeoff"
        if command == "land":
            self.drone.land(); return "land"
        if command == "flip":
            self.drone.flip(); self._streak_n = 0; return "flip"
        return None


# ----------------------------------------------------------------------- demo
def _demo():
    print("虚拟无人机 + 安全层演示(不需要真机)\n")
    d = SimDrone()
    d.connect()
    pilot = SafePilot(d, SafetyConfig(hover_after=0.6, land_after=2.5))

    print("  1) BCI 想起飞 —— 应被安全层拦截:")
    print("     ->", pilot.update("takeoff"))
    print("  2) 手动起飞(键盘/按钮),然后飞一段:")
    d.takeoff()
    t = time.time()
    for cmd in ["forward", "forward", "left", "up", "right", "back"]:
        t += 0.4
        print("     ->", pilot.update(cmd, 1.0, now=t))
    print("  3) 用户看向别处 —— 解码器不自信,应自动悬停再降落:")
    for dt in (0.7, 1.5, 3.0):
        print(f"     idle {dt}s ->", pilot.update(None, 0.0, now=t + dt))
    print("\n  最终位置: "
          f"x={d.x:+.0f} y={d.y:+.0f} z={d.z:.0f} cm, flying={d.flying}")


if __name__ == "__main__":
    _demo()

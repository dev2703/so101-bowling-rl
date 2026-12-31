"""Barebone hardware bridge wiring SO-101 bowling sim and Feetech servos."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import torch

from so101_bowling.assets import SceneEntityIds
from so101_bowling.config import (
    ACTIVE_JOINTS, ALL_JOINTS, CalibrationMap, WorkspaceConfig,
    hw_to_mjcf, intersect_joint_limits, load_calibration, load_config, mjcf_to_hw,
)
from so101_bowling.env import SO101BowlingEnv
from so101_bowling.policy import ActorHistoryWrapper, load_any_actor
from so101_bowling.scorer import DeliveryPhase

# Bare joint keys + floats required by lerobot ensure_safe_goal_position().
# 30 deg/tick clears measured 20 Hz STS3215 dynamic lag while policy actions stay EMA+clamped (0.15 rad).
MAX_RELATIVE_TARGET: dict[str, float] = {
    "shoulder_pan": 30.0, "shoulder_lift": 30.0, "elbow_flex": 30.0,
    "wrist_flex": 30.0, "wrist_roll": 5.0, "gripper": 5.0,
}
DEFAULT_ROBOT_ID = "aligned_follower"
DEFAULT_OUT_DIR = Path("runs/real")
NOMINAL_DT_S = 0.05  # 20 Hz control tick
GRAVITY_JOINTS = ("shoulder_lift", "elbow_flex")
GRAVITY_SETTLE_TOL = 0.09
SETTLE_VEL_TOL = 0.015  # rad of motion per nominal tick


class SafetyFault(RuntimeError):
    """Hardware, calibration, limit, tracking, FK, or timing safety violation."""


class SafeExitRequested(Exception):
    """First SIGINT triggers a safe ramp home."""


def _q6_vec(q6: Mapping[str, float]) -> np.ndarray:
    return np.array([float(q6[j]) for j in ALL_JOINTS], dtype=np.float64)


def _hold_present(robot: Any) -> dict[str, float]:
    obs = robot.get_observation()
    robot.send_action({f"{j}.pos": float(obs[f"{j}.pos"]) for j in ALL_JOINTS})
    return obs


def home_q6(cfg: WorkspaceConfig, limits: Mapping[str, tuple[float, float]], cal: CalibrationMap) -> dict[str, float]:
    out: dict[str, float] = {}
    for j in ALL_JOINTS:
        lo, hi = limits[j]
        jc = cal.joints[j]
        inset = (2.0 * (jc.mjcf_max - jc.mjcf_min) / (jc.range_max - jc.range_min)
                 if jc.norm_mode == "range_0_100" else 2.0 * (2.0 * math.pi) / (cal.counts_per_rev - 1))
        out[j] = float(np.clip(cfg.robot.home_qpos[j], lo + inset, hi - inset))
    return out


def q6_from_active(q4: np.ndarray, home6: Mapping[str, float]) -> dict[str, float]:
    arr = np.asarray(q4, dtype=np.float64)
    if arr.shape != (len(ACTIVE_JOINTS),):
        raise ValueError(f"Expected 4 active joint targets, got shape {arr.shape}")
    return {j: float(arr[i]) for i, j in enumerate(ACTIVE_JOINTS)} | {
        "wrist_roll": float(home6["wrist_roll"]), "gripper": float(home6["gripper"]),
    }


def active_from_q6(q6: Mapping[str, float]) -> np.ndarray:
    return np.array([float(q6[j]) for j in ACTIVE_JOINTS], dtype=np.float64)


def parse_joint_signs(raw: str | None) -> dict[str, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    deg_joints = ALL_JOINTS[:5]
    if len(parts) != len(deg_joints):
        raise ValueError(f"--joint-signs needs {len(deg_joints)} +-1 values for {deg_joints}, got {raw!r}")
    out: dict[str, float] = {}
    for j, tok in zip(deg_joints, parts):
        if tok in ("1", "+1", "1.0", "+1.0"):
            out[j] = 1.0
        elif tok in ("-1", "-1.0"):
            out[j] = -1.0
        else:
            raise ValueError(f"Invalid sign {tok!r} for {j}; expected +1 or -1")
    return out


def _apply_elbow_sag(goal_hw: Mapping[str, float], cur_hw: Mapping[str, float], cal: CalibrationMap,
                     signs: Mapping[str, float] | None, sag_rad: float) -> dict[str, float]:
    """Stall a lifting elbow (decreasing mjcf elbow_flex) sag_rad short of its goal; lowering tracks."""
    out = dict(goal_hw)
    if sag_rad > 0.0:
        goal, cur = hw_to_mjcf(goal_hw, cal, signs), hw_to_mjcf(cur_hw, cal, signs)
        if goal["elbow_flex"] < cur["elbow_flex"]:
            goal["elbow_flex"] = min(cur["elbow_flex"], goal["elbow_flex"] + sag_rad)
            out["elbow_flex.pos"] = mjcf_to_hw(goal, cal, signs)["elbow_flex.pos"]
    return out


class _DryRunArm:
    """Minimal first-order lag arm for default offline dry runs."""

    def __init__(self, cal: CalibrationMap, home6: Mapping[str, float], *,
                 signs: Mapping[str, float] | None = None, tau_s: float = 0.05, dt_s: float = 0.05,
                 dead_ticks: int = 0, elbow_sag: float = 0.0) -> None:
        self._tau_s, self._dt_s = float(tau_s), float(dt_s)
        self._cal, self._signs, self._elbow_sag = cal, signs, float(elbow_sag)
        self.is_calibrated = True
        self.config = SimpleNamespace(
            position_p_coefficient=16, position_i_coefficient=0, position_d_coefficient=32,
            max_relative_target=dict(MAX_RELATIVE_TARGET), disable_torque_on_disconnect=True,
        )
        self.calibration = {
            j: SimpleNamespace(drive_mode=jc.drive_mode, homing_offset=jc.homing_offset,
                               range_min=jc.range_min, range_max=jc.range_max)
            for j, jc in cal.joints.items()
        }
        q0 = {j: float(home6[j]) + off for j, off in zip(ALL_JOINTS, (0.02, -0.02, 0.02, -0.02, 0.0, 0.0))}
        hw0 = mjcf_to_hw(q0, cal, signs)
        self._hw_pos = {j: float(hw0[f"{j}.pos"]) for j in ALL_JOINTS}
        # Deadtime is given in 20 Hz ticks so it stays constant in seconds at interpolated sub-dt.
        self._pending = deque(dict(hw0) for _ in range(max(0, round(dead_ticks * NOMINAL_DT_S / self._dt_s))))
        self.bus = SimpleNamespace(
            is_connected=False,
            disconnect=lambda disable_torque=True: setattr(self.bus, "is_connected", False),
        )

    @property
    def is_connected(self) -> bool:
        return bool(self.bus.is_connected)

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        self.bus.is_connected = True

    def get_observation(self) -> dict[str, float]:
        return {f"{j}.pos": float(self._hw_pos[j]) for j in ALL_JOINTS}

    def send_action(self, action: Mapping[str, float]) -> dict[str, float]:
        caps = self.config.max_relative_target
        alpha = 1.0 - math.exp(-self._dt_s / self._tau_s) if self._tau_s > 0.0 else 1.0
        sent: dict[str, float] = {}
        for j in ALL_JOINTS:
            cur, cap = self._hw_pos[j], float(caps[j])
            sent[f"{j}.pos"] = cur + max(-cap, min(cap, float(action[f"{j}.pos"]) - cur))
        self._pending.append(sent)
        goal = _apply_elbow_sag(self._pending.popleft(), self.get_observation(), self._cal, self._signs,
                                self._elbow_sag)
        for j in ALL_JOINTS:
            self._hw_pos[j] += alpha * (goal[f"{j}.pos"] - self._hw_pos[j])
        return sent

    def disconnect(self) -> None:
        self.bus.disconnect(disable_torque=self.config.disable_torque_on_disconnect)


def make_robot(port: str, robot_id: str, *, servo_p: int = 16) -> Any:
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as exc:
        print("Missing 'hardware' extra (lerobot). Install with: uv pip install -e '.[hardware]'", file=sys.stderr)
        raise SystemExit(2) from exc
    return SO101Follower(SO101FollowerConfig(
        port=port,
        id=robot_id,
        use_degrees=True,
        max_relative_target=dict(MAX_RELATIVE_TARGET),
        position_p_coefficient=int(servo_p),
    ))


def verify_calibration(robot: Any, cal: CalibrationMap) -> None:
    rc_map = getattr(robot, "calibration", None) or {}
    bad = []
    for name in ALL_JOINTS:
        if name not in rc_map:
            bad.append(f"{name}: missing from robot.calibration")
        else:
            for attr in ("range_min", "range_max", "homing_offset", "drive_mode"):
                got, exp = int(getattr(rc_map[name], attr)), int(getattr(cal.joints[name], attr))
                if got != exp:
                    bad.append(f"{name}.{attr}: robot={got} != yaml={exp}")
    if bad:
        fpath = getattr(robot, "calibration_fpath", None)
        suffix = f" ({fpath})" if fpath else ""
        raise SafetyFault(f"Calibration mismatch{suffix} vs so101_calibration.yaml:\n  " + "\n  ".join(bad))


class SafetyGuard:
    """Joint-limit, tracking divergence, and isolated-MjData FK floor/foul-line guard."""

    def __init__(self, model: mujoco.MjModel, ids: SceneEntityIds, limits: Mapping[str, tuple[float, float]],
                 *, z_floor: float, x_max: float, max_tracking_err: float = 0.60) -> None:
        self._model, self._data, self._ids = model, mujoco.MjData(model), ids
        self.limits, self.z_floor, self.x_max = dict(limits), float(z_floor), float(x_max)
        self.max_tracking_err = float(max_tracking_err)
        self._qpos_addrs = model.jnt_qposadr[ids.all_joint_ids]
        self._arm = np.array(sorted(ids.arm_geom_ids), dtype=np.intp)
        arm_ab = model.geom_aabb[self._arm].reshape(-1, 2, 3)
        self._arm_c, self._arm_h = arm_ab[:, 0].copy(), arm_ab[:, 1].copy()
        bs = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("base", "shoulder")}
        self._dist = np.array([g for g in self._arm if int(model.geom_bodyid[g]) not in bs], dtype=np.intp)
        dist_ab = model.geom_aabb[self._dist].reshape(-1, 2, 3)
        self._dist_c, self._dist_h = dist_ab[:, 0].copy(), dist_ab[:, 1].copy()

    def fk_bounds(self, q6: Mapping[str, float]) -> tuple[float, float, np.ndarray]:
        self._data.qpos[self._qpos_addrs] = _q6_vec(q6)
        mujoco.mj_kinematics(self._model, self._data)
        paddle = self._data.site_xpos[self._ids.gripper_site_id].copy()
        xr = self._data.geom_xmat[self._arm, :3]
        arm_x = self._data.geom_xpos[self._arm, 0] + np.sum(xr * self._arm_c + np.abs(xr) * self._arm_h, axis=1)
        max_x = max(float(arm_x.max()), float(paddle[0]))
        zr = self._data.geom_xmat[self._dist, 6:9]
        dist_z = self._data.geom_xpos[self._dist, 2] + np.sum(zr * self._dist_c - np.abs(zr) * self._dist_h, axis=1)
        min_z = min(float(dist_z.min()), float(paddle[2]))
        return min_z, max_x, paddle

    def check_pose(self, q6: Mapping[str, float], *, label: str, limit_slack: float = 0.0) -> None:
        for j in ALL_JOINTS:
            if j not in q6:
                raise SafetyFault(f"[{label}] Missing joint {j!r}")
            v = float(q6[j])
            if not math.isfinite(v):
                raise SafetyFault(f"[{label}] Non-finite angle for {j}: {v!r}")
            lo, hi = self.limits[j]
            if v < lo - limit_slack or v > hi + limit_slack:
                raise SafetyFault(
                    f"[{label}] Joint {j}={v:.4f} rad outside limits [{lo - limit_slack:.4f}, {hi + limit_slack:.4f}]"
                )
        min_z, max_x, _ = self.fk_bounds(q6)
        if min_z < self.z_floor:
            raise SafetyFault(f"[{label}] Distal arm z_min={min_z:.4f}m below floor limit {self.z_floor:.4f}m")
        if max_x > self.x_max:
            raise SafetyFault(f"[{label}] Arm reach max_x={max_x:.4f}m exceeds foul line {self.x_max:.4f}m")

    def check_target(self, target6: Mapping[str, float], q_meas6: Mapping[str, float] | None = None,
                     *, target_limit_slack: float = 0.0) -> None:
        self.check_pose(target6, label="target", limit_slack=target_limit_slack)
        if q_meas6 is not None:
            self.check_pose(q_meas6, label="measured", limit_slack=0.15)
            wj = max(ALL_JOINTS, key=lambda j: abs(float(target6[j]) - float(q_meas6[j])))
            err = abs(float(target6[wj]) - float(q_meas6[wj]))
            if err > self.max_tracking_err:
                raise SafetyFault(
                    f"Tracking divergence / stall / collision on {wj}: "
                    f"|target - q_meas|={err:.4f} > {self.max_tracking_err:.4f} rad"
                )


class Runner:
    """Guarded 20 Hz session lifecycle (pre-torque sync, ramp, pacing, fault hold, SIGINT)."""

    def __init__(self, robot: Any, cal: CalibrationMap, guard: SafetyGuard, home6: Mapping[str, float], *,
                 signs: Mapping[str, float] | None = None, dt_s: float = 0.05, live: bool = False,
                 clock: Callable[[], float] = time.perf_counter,
                 on_tick: Callable[[dict[str, float]], None] | None = None) -> None:
        self.robot, self.cal, self.guard = robot, cal, guard
        self.home6 = {j: float(home6[j]) for j in ALL_JOINTS}
        self.signs, self.dt_s, self._live = signs, float(dt_s), bool(live)
        self.clock = clock
        self.on_tick = on_tick
        self.sleep_fn = time.sleep if live else (lambda _s: None)
        self.q_meas: dict[str, float] | None = None
        self.last_target = dict(self.home6)
        self.sigint_requested = self.interrupted = False
        self._connected = self._disconnected = self._motion_started = False
        self._t0: float | None = None
        self._t_next: float | None = None
        self._overruns = 0
        self.t: list[float] = []
        self.target_log: list[np.ndarray] = []
        self.q_real_log: list[np.ndarray] = []
        self.send_ms: list[float] = []
        self.read_ms: list[float] = []
        self.loop_ms: list[float] = []
        self.dwell_ms: list[float] = []
        self.ramp_t: list[float] = []
        self.ramp_target_log: list[np.ndarray] = []
        self.ramp_q_real_log: list[np.ndarray] = []

    def log_arrays(self) -> dict[str, np.ndarray]:
        empty6 = np.zeros((0, len(ALL_JOINTS)), dtype=np.float64)
        return {
            "t": np.asarray(self.t, dtype=np.float64),
            "target": np.asarray(self.target_log, dtype=np.float64) if self.t else empty6,
            "q_real": np.asarray(self.q_real_log, dtype=np.float64) if self.t else empty6,
            "send_ms": np.asarray(self.send_ms, dtype=np.float64),
            "read_ms": np.asarray(self.read_ms, dtype=np.float64),
            "loop_ms": np.asarray(self.loop_ms, dtype=np.float64),
            "dwell_ms": np.asarray(self.dwell_ms, dtype=np.float64),
            "ramp_t": np.asarray(self.ramp_t, dtype=np.float64),
            "ramp_target": np.asarray(self.ramp_target_log, dtype=np.float64) if self.ramp_t else empty6,
            "ramp_q_real": np.asarray(self.ramp_q_real_log, dtype=np.float64) if self.ramp_t else empty6,
        }

    def connect_and_verify(self) -> None:
        verify_calibration(self.robot, self.cal)
        if self._live:
            print("NOTE: support/power-cycle arm before connect (configure() briefly disables torque).", flush=True)
        self._connected = True
        bus = getattr(self.robot, "bus", None)
        orig_enable = getattr(bus, "enable_torque", None) if bus is not None else None
        if orig_enable is not None:
            def _enable_synced(motors: Any = None, num_retry: int = 0) -> None:
                if not self.robot.is_calibrated:
                    raise SafetyFault("Robot EEPROM calibration != file; refusing to enable torque")
                present = bus.sync_read("Present_Position", motors, normalize=False, num_retry=2)
                bus.sync_write("Goal_Position", present, normalize=False)
                orig_enable(motors, num_retry)
            bus.enable_torque = _enable_synced
        try:
            self.robot.connect(calibrate=False)
        finally:
            if orig_enable is not None:
                bus.enable_torque = orig_enable
        if not self.robot.is_calibrated:
            raise SafetyFault("Robot EEPROM is not calibrated; refusing interactive recalibration")
        try:
            obs0 = _hold_present(self.robot)
        except Exception as exc:
            raise SafetyFault(f"Failed initial position read/hold on connect: {exc}") from exc
        q0 = hw_to_mjcf(obs0, self.cal, self.signs)
        try:
            self.guard.check_pose(q0, label="initial", limit_slack=0.15)
        except SafetyFault as exc:
            deg = {j: round(math.degrees(q0[j]), 1) for j in ALL_JOINTS}
            raise SafetyFault(
                f"{exc} (measured deg={deg}) — lift arm clear of table toward ready pose "
                "(see README pose diagram) and move the arm closer to home by hand"
            ) from exc
        self.q_meas, self.last_target = q0, dict(q0)

    def tick(self, target6: Mapping[str, float], *, enforce_sigint: bool = True,
             record: bool = True, ramp: bool = False, target_limit_slack: float = 0.0) -> dict[str, float]:
        if enforce_sigint and self.sigint_requested:
            raise SafeExitRequested("SIGINT requested")
        t_loop0 = float(self.clock())
        self._t0 = t_loop0 if self._t0 is None else self._t0
        # Lock periodic cadence to the += dt_s grid; reserve min_dwell before get_observation.
        min_dwell = max(0.0, min(0.65 * self.dt_s, self.dt_s - 0.005))
        self._t_next = (t_loop0 + self.dt_s) if self._t_next is None else (self._t_next + self.dt_s)
        self.guard.check_target(target6, self.q_meas, target_limit_slack=target_limit_slack)
        hw_cmd = mjcf_to_hw(target6, self.cal, self.signs)
        self._motion_started = True

        t_s0 = float(self.clock())
        try:
            sent = self.robot.send_action(hw_cmd)
        except Exception as exc:
            raise SafetyFault(f"send_action failed: {exc}") from exc
        t_s1 = float(self.clock())
        send_ms = (t_s1 - t_s0) * 1000.0
        clipped = [j for j in ALL_JOINTS if abs(float(sent[f"{j}.pos"]) - float(hw_cmd[f"{j}.pos"])) > 1e-3]
        if clipped:
            print(f"WARNING: max_relative_target clipped joints: {clipped}", file=sys.stderr, flush=True)

        now = float(self.clock())
        pre_overrun = now > self._t_next + self.dt_s
        if not pre_overrun:
            t_wake = max(self._t_next, t_s1 + min_dwell)
            if t_wake > now:
                self.sleep_fn(t_wake - now)

        t_r0 = float(self.clock())
        try:
            obs = self.robot.get_observation()
        except Exception as exc:
            raise SafetyFault(f"get_observation failed: {exc}") from exc
        t_r1 = float(self.clock())
        if t_r1 > self._t_next + self.dt_s:
            self._overruns += 1
            if self._overruns >= 3:
                raise SafetyFault(f"Control loop overran deadline {self._overruns} times in a row")
            if pre_overrun:
                self._t_next = t_r1
        else:
            self._overruns = 0
        q_new = hw_to_mjcf(obs, self.cal, self.signs)
        self.guard.check_pose(q_new, label="measured", limit_slack=0.15)
        self.q_meas, self.last_target = q_new, {j: float(target6[j]) for j in ALL_JOINTS}
        if record:
            self.t.append(t_r1 - self._t0)
            self.target_log.append(_q6_vec(self.last_target))
            self.q_real_log.append(_q6_vec(q_new))
            self.send_ms.append(send_ms)
            self.read_ms.append((t_r1 - t_r0) * 1000.0)
            self.loop_ms.append((t_r1 - t_loop0) * 1000.0)
            self.dwell_ms.append((t_r0 - t_s1) * 1000.0)
        elif ramp:
            self.ramp_t.append(t_r1 - self._t0)
            self.ramp_target_log.append(_q6_vec(self.last_target))
            self.ramp_q_real_log.append(_q6_vec(q_new))
        if self.on_tick is not None:
            self.on_tick(q_new)
        return q_new

    def ramp_to(self, goal6: Mapping[str, float], *, max_vel_rad_s: float = 0.5, settle_tol: float = 0.06,
                settle_ticks: int = 10, max_settle_s: float = 3.0, enforce_sigint: bool = True) -> None:
        if self.q_meas is None:
            raise SafetyFault("Cannot ramp before initial measurement")
        self.guard.check_pose(goal6, label="ramp_goal", limit_slack=0.0)
        q0, q1 = _q6_vec(self.q_meas), _q6_vec(goal6)
        lims = [self.guard.limits[j] for j in ALL_JOINTS]
        excess = max(0.0, *(max(lo - v, v - hi) for v, (lo, hi) in zip(q0, lims)))
        dist = float(np.max(np.abs(q1 - q0)))
        n_steps = max(1, math.ceil(dist / (float(max_vel_rad_s) * self.dt_s))) if dist > 0.0 else 0
        wps: list[tuple[dict[str, float], float]] = []
        for k in range(1, n_steps + 1):
            slack = 0.0 if k == n_steps else excess
            wp = {j: float(q0[i] + (k / n_steps) * (q1[i] - q0[i])) for i, j in enumerate(ALL_JOINTS)}
            try:
                self.guard.check_pose(wp, label="ramp_waypoint", limit_slack=slack)
            except SafetyFault as exc:
                raise SafetyFault(f"Unsafe ramp waypoint ({exc}) — move the arm closer to home by hand") from exc
            wps.append((wp, slack))
        for wp, slack in wps:
            self.tick(wp, enforce_sigint=enforce_sigint, record=False, ramp=True, target_limit_slack=slack)
        tol = {j: max(settle_tol, GRAVITY_SETTLE_TOL) if j in GRAVITY_JOINTS else settle_tol for j in ALL_JOINTS}
        # At interpolated sub-dt, span the same wall time so encoder jitter is not read as motion.
        span = max(1, round(NOMINAL_DT_S / self.dt_s))
        need, streak = settle_ticks * span, 0
        q_hist = deque([self.q_meas], maxlen=span + 1)
        for _ in range(max(need, math.ceil(max_settle_s / self.dt_s))):
            q_cur = self.tick(goal6, enforce_sigint=enforce_sigint, record=False, ramp=True)
            q_hist.append(q_cur)
            settled = all(abs(q_cur[j] - float(goal6[j])) < tol[j] for j in ALL_JOINTS)
            still = (
                max(max(q[j] for q in q_hist) - min(q[j] for q in q_hist) for j in ALL_JOINTS) < SETTLE_VEL_TOL
            )
            streak = streak + 1 if settled and still else 0
            if streak >= need:
                return
        errs = {j: round(abs(q_hist[-1][j] - float(goal6[j])), 4) for j in ALL_JOINTS}
        raise SafetyFault(
            f"Arm failed to settle within {settle_tol} rad ({'/'.join(GRAVITY_JOINTS)}: "
            f"{max(settle_tol, GRAVITY_SETTLE_TOL)}) of target in {max_settle_s:.1f}s; |err|={errs}"
        )

    def hold_ticks(self, target6: Mapping[str, float], n_ticks: int, *, enforce_sigint: bool = True) -> None:
        for _ in range(n_ticks):
            self.tick(target6, enforce_sigint=enforce_sigint, record=False)

    def shutdown(self, *, fault: bool) -> None:
        if not self._connected or self._disconnected:
            return
        self._disconnected = True
        bus = getattr(self.robot, "bus", None)
        if bus is not None and not getattr(bus, "is_connected", True):
            return
        if fault and self._motion_started:
            try:
                _hold_present(self.robot)
            except Exception as exc:
                print(f"WARNING: could not refresh present hold on fault: {exc}", file=sys.stderr, flush=True)
            print("WARNING: FAULT — arm still torqued — support it and power off", file=sys.stderr, flush=True)
            if bus is not None:
                try:
                    bus.disconnect(disable_torque=False)
                except Exception as exc:
                    print(f"WARNING: disconnect after fault failed: {exc}", file=sys.stderr, flush=True)
        elif getattr(self.robot, "is_connected", True):
            self.robot.disconnect()
        elif bus is not None:
            bus.disconnect(disable_torque=True)

    def run_session(self, run_fn: Callable[[Runner], None], *, settle_ticks: int = 0) -> None:
        fault = True
        is_main = threading.current_thread() is threading.main_thread()
        prev = signal.getsignal(signal.SIGINT) if is_main else None

        def _on_sigint(_sig: int, _frame: Any) -> None:
            if self.sigint_requested:
                signal.signal(signal.SIGINT, signal.SIG_DFL)
                raise KeyboardInterrupt("Second SIGINT received")
            self.sigint_requested = True

        if is_main:
            signal.signal(signal.SIGINT, _on_sigint)
        try:
            try:
                self.connect_and_verify()
                if self.sigint_requested:
                    raise SafeExitRequested("SIGINT requested")
                self.ramp_to(self.home6, enforce_sigint=True)
                run_fn(self)
                if settle_ticks > 0:
                    # Stop on release: hold the measured pose rather than chasing the mid-swing target.
                    hold = dict(self.last_target) if self.q_meas is None else {
                        j: float(np.clip(self.q_meas[j], *self.guard.limits[j])) for j in ALL_JOINTS
                    }
                    self.hold_ticks(hold, settle_ticks, enforce_sigint=True)
            except SafeExitRequested:
                self.interrupted = True
                print("SIGINT received — executing safe exit...", flush=True)
            if self._motion_started:
                self.ramp_to(self.home6, enforce_sigint=False)
            fault = False
        finally:
            try:
                self.shutdown(fault=fault)
            finally:
                if is_main and prev is not None:
                    signal.signal(signal.SIGINT, prev)


def _wrap_history(env: Any, history_len: int) -> Any:
    if history_len <= 1:
        return env
    return ActorHistoryWrapper(env, history_len=history_len)


def load_validated_actor(
    ckpt_path: str | Path, env: SO101BowlingEnv
) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load PPO, PPO-History, SAC, or TD3 checkpoint; verify layout, dims, and action params."""
    actor, obs_mean, obs_std, meta = load_any_actor(
        ckpt_path, expected_layout_version=env.obs_layout_version
    )
    history_len = int(meta["history_len"])
    obs_dim = int(env.observation_space["actor"].shape[0]) * history_len
    act_dim = int(env.action_space.shape[0])
    if obs_mean.shape != (obs_dim,):
        raise ValueError(f"Checkpoint expects {obs_mean.shape[0]}D actor observations, but env returns {obs_dim}D")
    out_dim = int(actor.mean.out_features if hasattr(actor, "mean") else actor.net[-2].out_features)
    if out_dim != act_dim:
        raise ValueError(f"Checkpoint expects {out_dim}D actions, but env expects {act_dim}D")
    ckpt_args = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True).get("args", {})
    missing: list[str] = []
    checks = (("max_action_rad", env.cfg.robot.max_action_rad), ("action_ema_alpha", env.cfg.robot.action_ema_alpha))
    for key, env_val in checks:
        val = ckpt_args.get(key) if isinstance(ckpt_args, Mapping) else None
        if val is None:
            missing.append(key)
        elif not math.isclose(float(val), float(env_val), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Checkpoint args[{key!r}]={val} != workspace config {env_val}")
    if missing:
        print(
            f"WARNING: checkpoint args omit {missing}; verify workspace "
            f"max_action_rad={env.cfg.robot.max_action_rad} "
            f"and action_ema_alpha={env.cfg.robot.action_ema_alpha} match training.",
            file=sys.stderr,
            flush=True,
        )
    return actor, obs_mean, obs_std, meta


class TwinEnv(SO101BowlingEnv):
    """Sim twin: arm kinematically slaved to physical arm; ball/pins remain physical."""

    def __init__(self, exchange: Callable[[np.ndarray], np.ndarray] | None = None, **kw: Any) -> None:
        kw["dr"] = False
        super().__init__(**kw)
        self.exchange, self._sub, self._q0, self._q1 = exchange, 0, None, None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._sub, self._q0, self._q1 = 0, None, None
        out = super().reset(seed=seed, options=options)
        assert self._action_delay == 0
        return out

    def step(self, action):
        self._sub = 0
        return super().step(action)

    def _advance(self):
        if self._sub < self.substeps:
            qa, va = self.ids.active_qpos_addrs, self.ids.active_qvel_addrs
            if self._sub == 0:
                assert self.exchange is not None
                self._q0 = self.data.qpos[qa].copy()
                self._q1 = np.asarray(self.exchange(self._cmd_target.copy()), dtype=np.float64)
            s0, s1 = self._sub / self.substeps, (self._sub + 1) / self.substeps
            self.data.qpos[qa] = self._q0 + s0 * (self._q1 - self._q0)
            self.data.qvel[va] = (self._q1 - self._q0) / self._control_dt
            self.data.ctrl[self.ids.active_actuator_ids] = self._q0 + s1 * (self._q1 - self._q0)
        self._sub += 1
        snap = super()._advance()
        end_of_step = self._sub == self.substeps or self.scorer.phase == DeliveryPhase.INVALID
        if self._sub <= self.substeps and end_of_step and self._q1 is not None:
            self.data.qpos[self.ids.active_qpos_addrs] = self._q1
        return snap


def _make_arm(args: argparse.Namespace, cal: CalibrationMap, home6: Mapping[str, float],
              signs: Mapping[str, float] | None, dt_s: float) -> Any:
    if args.live:
        return make_robot(args.port, args.robot_id, servo_p=int(getattr(args, "servo_p", 16)))
    return _DryRunArm(cal, home6, signs=signs, tau_s=args.fake_tau_s, dt_s=dt_s,
                      dead_ticks=args.fake_dead_ticks, elbow_sag=args.fake_elbow_sag)


def place_ball(cfg: WorkspaceConfig, raw: str) -> WorkspaceConfig:
    """Move the simulated ball to its measured "X,Y" (metres), within the spawn range policies trained on."""
    try:
        x, y = (float(v) for v in raw.split(","))
    except ValueError:
        raise ValueError(f"--ball-xy needs two numbers X,Y in metres, got {raw!r}") from None
    (x0, y0), dx, dy = cfg.ball.spawn_pos, cfg.dr.ball_spawn_dx, cfg.dr.ball_spawn_dy
    if not (abs(x - x0) <= dx + 1e-9 and abs(y - y0) <= dy + 1e-9):
        raise ValueError(
            f"--ball-xy {raw} is outside the trained spawn range "
            f"x=[{x0 - dx:.3f}, {x0 + dx:.3f}] y=[{y0 - dy:.3f}, {y0 + dy:.3f}] m; move the ball"
        )
    return replace(cfg, ball=replace(cfg.ball, spawn_pos=(x, y)))


def _setup(
    args: argparse.Namespace,
) -> tuple[WorkspaceConfig, CalibrationMap, SO101BowlingEnv, SafetyGuard, dict[str, float]]:
    ws_cfg_arg = getattr(args, "workspace_config", None)
    max_track = float(getattr(args, "max_tracking_err", 0.60))
    cfg, cal = load_config(ws_cfg_arg), load_calibration()
    if getattr(args, "ball_xy", None) is not None:
        try:
            cfg = place_ball(cfg, args.ball_xy)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
    limits = intersect_joint_limits(cal)
    env = SO101BowlingEnv(cfg=cfg, cal=cal, dr=False)
    guard = SafetyGuard(
        env.model,
        env.ids,
        limits,
        z_floor=cfg.table.pad_thickness + 0.015,
        x_max=cfg.delivery.foul_line_x,
        max_tracking_err=max_track,
    )
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    return cfg, cal, env, guard, home_q6(cfg, limits, cal)


def _run_and_save(prefix: str, args: argparse.Namespace, cal: CalibrationMap, guard: SafetyGuard,
                  home6: Mapping[str, float], signs: Mapping[str, float] | None, dt_s: float,
                  run_fn: Callable[[Runner], None], finalize: Callable[[Runner, dict[str, np.ndarray]], dict[str, Any]],
                  *, settle_ticks: int = 0, on_tick: Callable[[dict[str, float]], None] | None = None) -> int:
    robot = _make_arm(args, cal, home6, signs, dt_s)
    runner = Runner(robot, cal, guard, home6, signs=signs, dt_s=dt_s, live=args.live, on_tick=on_tick)
    faulted, fault_reason, fault_traceback = False, "", ""
    try:
        runner.run_session(run_fn, settle_ticks=settle_ticks)
    except BaseException as exc:
        faulted, fault_reason, fault_traceback = True, repr(exc), traceback.format_exc()
        raise
    finally:
        arrs = runner.log_arrays()
        extra = finalize(runner, arrs)
        if len(arrs["t"]) > 0:
            for key in ("send_ms", "read_ms", "loop_ms", "dwell_ms"):
                p50, p95, vmax = np.percentile(arrs[key], [50, 95, 100])
                print(f"Latency {key:8s}: p50={p50:.2f}ms  p95={p95:.2f}ms  max={vmax:.2f}ms", flush=True)
            dwell_p50 = float(np.median(arrs["dwell_ms"]))
            dwell_min = 0.80 * max(0.0, min(0.65 * dt_s, dt_s - 0.005)) * 1000.0
            if args.live and dwell_p50 < dwell_min:
                print(
                    f"WARNING: p50(dwell_ms)={dwell_p50:.2f} < {dwell_min:.1f}ms — servos get too little time "
                    "between send_action and get_observation",
                    file=sys.stderr,
                    flush=True,
                )
        out_path = Path(args.out_dir) / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        np.savez(out_path, **arrs, **extra, fault=np.bool_(faulted), interrupted=np.bool_(runner.interrupted),
                 fault_reason=fault_reason, fault_traceback=fault_traceback)
        print(f"[{prefix}] Saved telemetry to {out_path}", flush=True)
    return 130 if runner.interrupted else 0


def _rollout_nominal(
    env: SO101BowlingEnv, guard: SafetyGuard, home6: Mapping[str, float],
    actor: Any, obs_mean: np.ndarray, obs_std: np.ndarray, seed: int, *, history_len: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    roll_env = _wrap_history(env, history_len)
    obs, _ = roll_env.reset(seed=seed)
    done, info, targets, qpos_list, paddles = False, {}, [], [], []
    while not done:
        obs, _r, term, trunc, info = roll_env.step(actor.act(obs["actor"], obs_mean, obs_std, deterministic=True))
        targets.append(env._cmd_target.copy())
        qpos_list.append(env.data.qpos[env.ids.active_qpos_addrs].copy())
        paddles.append(env.data.site_xpos[env.ids.gripper_site_id].copy())
        done = bool(term or trunc)
    for t4 in targets:
        guard.check_target(q6_from_active(t4, home6))
    return targets, qpos_list, paddles, info


def run_shadow(args: argparse.Namespace, signs: Mapping[str, float] | None) -> int:
    _cfg, cal, env, guard, home6 = _setup(args)
    env.reset(seed=0)
    steps_per_joint = (
        (0.0, 20, "home"), (+0.15, 30, "+0.15"), (0.0, 30, "home"), (-0.15, 30, "-0.15"), (0.0, 30, "home")
    )
    raw_sched = [(j, d, n, f"{j} {sfx}") for j in ACTIVE_JOINTS for d, n, sfx in steps_per_joint]
    sched, rem = [], args.max_ticks
    for j, d, n, lbl in raw_sched:
        take = n if rem is None else min(max(0, rem), n)
        if take <= 0:
            break
        t6 = {**home6, j: home6[j] + d}
        guard.check_target(t6)
        sched.append((j, d, take, lbl, t6))
        if rem is not None:
            rem -= take
    min_z, _mx, home_paddle = guard.fk_bounds(home6)
    print(
        f"[shadow] Home FK paddle=({home_paddle[0]:.3f}, {home_paddle[1]:+.3f}, {home_paddle[2]:.3f})m "
        f"z_min={min_z:.3f}m — ruler-check against real arm (shoulder_lift ~6.7 deg midpoint vs half-turn)",
        flush=True,
    )
    q_sim, recs = [], []

    def _run(r: Runner) -> None:
        cur = 0
        for j, d, n, lbl, t6 in sched:
            if d != 0.0:
                dp = (guard.fk_bounds(t6)[2] - home_paddle) * 100.0
                print(
                    f"[shadow] {lbl} -> expected paddle dx={dp[0]:+.1f}cm dy={dp[1]:+.1f}cm dz={dp[2]:+.1f}cm",
                    flush=True,
                )
            j_idx = ACTIVE_JOINTS.index(j)
            q0_r, q0_s, s0 = float(r.q_meas[j]), float(env.data.qpos[env.ids.active_qpos_addrs[j_idx]]), cur
            for _ in range(n):
                r.tick(t6, enforce_sigint=True, record=True)
                env.data.ctrl[env.ids.active_actuator_ids] = active_from_q6(t6)
                mujoco.mj_step(env.model, env.data, nstep=env.substeps)
                q_sim.append(env.data.qpos[env.ids.active_qpos_addrs].copy())
                cur += 1
            if d != 0.0:
                recs.append((lbl, j_idx, s0, cur, q0_r, q0_s))

    def _fin(r: Runner, arrs: dict[str, np.ndarray]) -> dict[str, Any]:
        qs = np.asarray(q_sim, dtype=np.float64) if q_sim else np.zeros((0, 4), dtype=np.float64)
        cfg_r = r.robot.config
        pid = (cfg_r.position_p_coefficient, cfg_r.position_i_coefficient, cfg_r.position_d_coefficient)
        kp_sim = np.round(env.model.actuator_gainprm[env.ids.active_actuator_ids, 0], 2).tolist()
        print(f"[shadow] Real P/I/D={pid} Sim kp={kp_sim}", flush=True)
        for lbl, ji, s0, e0, q0r, q0s in recs:
            t_seg, r_seg, s_seg = arrs["target"][s0:e0, ji], arrs["q_real"][s0:e0, ji], qs[s0:e0, ji]

            def _m(a: np.ndarray, q0: float) -> tuple[str, str, float]:
                dead = next((str(i) for i, v in enumerate(a) if abs(v - q0) > 0.01), "n/a")
                tail = min(10, len(a))
                span = float(np.mean(a[-tail:])) - q0
                t90 = "n/a"
                if abs(span) > 0.02:
                    t90 = next(
                        (f"{i * env._control_dt:.2f}s" for i, v in enumerate(a) if (v - q0) / span >= 0.9),
                        "n/a",
                    )
                return dead, t90, float(np.mean(t_seg[-tail:] - a[-tail:]))

            rd, rt, rss = _m(r_seg, q0r)
            sd, st, sss = _m(s_seg, q0s)
            rms = np.sqrt(np.mean((t_seg - r_seg) ** 2))
            print(
                f"  {lbl:18s} | dead r={rd} s={sd} | t90 r={rt} s={st} "
                f"| ss r={rss:+.4f} s={sss:+.4f} | rms={rms:.4f}",
                flush=True,
            )
        return {"q_sim": qs}

    return _run_and_save("shadow", args, cal, guard, home6, signs, env._control_dt, _run, _fin)


def _compensate_replay(
    seq: list[dict[str, float]], guard: SafetyGuard, home6: Mapping[str, float], dt_s: float,
    n_sub: int, lead_s: float, elbow_ff: float,
) -> list[dict[str, float]]:
    """Velocity-lead + elbow-lift feedforward + linear sub-step interpolation, guard-checked before motion."""
    out: list[dict[str, float]] = []
    q_prev, cmd_prev = dict(home6), dict(home6)
    for q6 in seq:
        cmd = dict(q6)
        for j in ACTIVE_JOINTS:
            v = q6[j] + lead_s * (q6[j] - q_prev[j]) / dt_s
            if j == "elbow_flex":
                v -= elbow_ff  # decreasing elbow_flex lifts the forearm
            cmd[j] = float(np.clip(v, *guard.limits[j]))
        for s in range(1, n_sub + 1):
            wp = cmd if s == n_sub else {j: cmd_prev[j] + (s / n_sub) * (cmd[j] - cmd_prev[j]) for j in ALL_JOINTS}
            guard.check_pose(wp, label="target")
            out.append(wp)
        q_prev, cmd_prev = q6, cmd
    return out


def run_replay(args: argparse.Namespace, signs: Mapping[str, float] | None) -> int:
    cfg, cal, env, guard, home6 = _setup(args)
    actor, obs_mean, obs_std, meta = load_validated_actor(args.checkpoint, env)
    t_list, q_list, p_list, info = _rollout_nominal(
        env, guard, home6, actor, obs_mean, obs_std, args.seed, history_len=int(meta["history_len"])
    )
    legal, pins = bool(info.get("legal_delivery")), int(info.get("credited_pins", 0))
    strike, reason = bool(info.get("legal_strike")), str(info.get("end_reason", "unknown"))
    if not strike and not args.allow_non_strike:
        print(
            f"Error: Replay rollout did not score a legal strike "
            f"(legal={int(legal)} pins={pins} reason={reason}); pass --allow-non-strike",
            file=sys.stderr,
        )
        raise SystemExit(2)
    lim = len(t_list) if args.max_ticks is None else max(0, int(args.max_ticks))
    truncated = lim < len(t_list)
    seq = [q6_from_active(t4, home6) for t4 in t_list[:lim]]
    n_sub, lead_s, elbow_ff = int(args.interp_substeps), float(args.lead_s), float(args.elbow_ff)
    if n_sub > 1 or lead_s != 0.0 or elbow_ff != 0.0:
        seq = _compensate_replay(seq, guard, home6, env._control_dt, n_sub, lead_s, elbow_ff)
    q_sim = np.asarray(q_list[:lim], dtype=np.float64) if lim else np.zeros((0, 4), dtype=np.float64)
    p_sim = np.asarray(p_list[:lim], dtype=np.float64) if lim else np.zeros((0, 3), dtype=np.float64)
    if args.live:
        print("[replay] Ensure signs and home ruler-check were confirmed via shadow.", flush=True)

    def _run(r: Runner) -> None:
        for q6 in seq:
            r.tick(q6, enforce_sigint=True, record=True)

    def _fin(_r: Runner, arrs: dict[str, np.ndarray]) -> dict[str, Any]:
        print(
            f"[replay] Sim rollout: steps={len(q_sim)} legal={int(legal)} "
            f"pins={pins} strike={int(strike)} reason={reason}",
            flush=True,
        )
        q_end = arrs["q_real"][n_sub - 1::n_sub]  # measured pose at the end of each policy step
        n = len(q_end)
        if n > 0 and len(q_sim) >= n:
            rms = np.sqrt(np.mean((q_end[:, :4] - q_sim[:n]) ** 2, axis=0))
            gap = max(
                float(np.linalg.norm(guard.fk_bounds(dict(zip(ALL_JOINTS, q_end[k].tolist())))[2] - p_sim[k]))
                for k in range(n)
            )
            print(
                f"[replay] Real vs sim RMS (rad): {np.round(rms, 4).tolist()} "
                f"| max FK paddle gap: {gap * 100:.2f} cm",
                flush=True,
            )
        return {
            "q_sim": q_sim,
            "paddle_sim": p_sim,
            "sim_legal_strike": np.bool_(strike),
            "sim_credited_pins": np.int64(pins),
            "ball_xy": np.asarray(cfg.ball.spawn_pos, dtype=np.float64),
            "truncated": np.bool_(truncated),
            "interp_substeps": np.int64(n_sub),
            "lead_s": np.float64(lead_s),
            "elbow_ff": np.float64(elbow_ff),
        }

    return _run_and_save(
        "replay", args, cal, guard, home6, signs, env._control_dt / n_sub, _run, _fin, settle_ticks=20 * n_sub
    )


def run_tandem(args: argparse.Namespace, signs: Mapping[str, float] | None) -> int:
    cfg, cal, env, guard, home6 = _setup(args)
    actor, obs_mean, obs_std, meta = load_validated_actor(args.checkpoint, env)
    history_len = int(meta["history_len"])
    _rollout_nominal(env, guard, home6, actor, obs_mean, obs_std, args.seed, history_len=history_len)
    viewer = None
    state: dict[str, Any] = {"steps": 0, "info": {}, "in_step": False, "runner": None, "coast_held": False}

    def _sync_coast(dt_s: float | None = None) -> None:
        r = state["runner"]
        if r is not None and not state["coast_held"]:
            state["coast_held"] = True
            # Stop chasing the mid-swing target; later holds and ramps start from this pose.
            r.q_meas = hw_to_mjcf(_hold_present(r.robot), r.cal, r.signs)
            r.guard.check_pose(r.q_meas, label="measured", limit_slack=0.15)
        if viewer is not None and viewer.is_running():
            viewer.sync()
            if dt_s is None or dt_s > 0.0:
                time.sleep(env._control_dt if dt_s is None else max(0.0, float(dt_s)))

    twin = TwinEnv(cfg=cfg, cal=cal, on_coast_step=_sync_coast)
    wrapped_twin = _wrap_history(twin, history_len)
    obs_cur, _ = wrapped_twin.reset(seed=args.seed)
    if args.live:
        print("[tandem] Ensure signs and home ruler-check were confirmed via shadow.", flush=True)
    base_obs_dim = int(twin.observation_space["actor"].shape[0])
    wrapped_obs_dim = int(wrapped_twin.observation_space["actor"].shape[0])
    obs_hist, qd_hist = [], []
    if args.gui:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(twin.model, twin.data)

    def _on_tick(q_new: dict[str, float]) -> None:
        if viewer is not None and viewer.is_running() and not state["in_step"]:
            twin.data.qpos[twin.model.jnt_qposadr[twin.ids.all_joint_ids]] = _q6_vec(q_new)
            mujoco.mj_kinematics(twin.model, twin.data)
            viewer.sync()

    def _run(r: Runner) -> None:
        state["runner"] = r
        twin.exchange = lambda t4: active_from_q6(r.tick(q6_from_active(t4, home6), enforce_sigint=True, record=True))
        n_eps = max(1, int(args.episodes))
        ticks_rem = None if args.max_ticks is None else int(args.max_ticks)
        for ep in range(n_eps):
            if ep > 0:
                r.ramp_to(home6, enforce_sigint=True)
                delay_end = time.perf_counter() + max(0.0, float(args.reset_delay))
                while time.perf_counter() < delay_end:
                    if r.sigint_requested:
                        raise SafeExitRequested("SIGINT requested")
                    if viewer is not None and viewer.is_running():
                        viewer.sync()
                    time.sleep(min(0.05, max(0.0, delay_end - time.perf_counter())))
                r._t_next = None
                obs, _ = wrapped_twin.reset(seed=args.seed + ep)
            elif args.gui:
                obs, _ = wrapped_twin.reset(seed=args.seed)  # drop any ramp preview pose from the twin
            else:
                obs = obs_cur
            if viewer is not None and viewer.is_running():
                viewer.sync()
            ep_steps, done, state["info"], state["coast_held"] = 0, False, {}, False
            while not done and (ticks_rem is None or ticks_rem > 0):
                if viewer is not None and not viewer.is_running():
                    return
                state["in_step"] = True
                try:
                    obs, _rew, term, trunc, info = wrapped_twin.step(
                        actor.act(obs["actor"], obs_mean, obs_std, deterministic=True)
                    )
                finally:
                    state["in_step"] = False
                if info:
                    state["info"] = info
                obs_hist.append(obs["actor"].copy())
                qd_hist.append(obs["actor"][-base_obs_dim + 4 : -base_obs_dim + 8].copy())
                if ticks_rem is not None:
                    ticks_rem -= 1
                done = bool(term or trunc)
                # Live GUI: sync every 4th step (plus the final frame) to keep viewer cost off the control loop.
                due = not args.live or ep_steps % 4 == 0 or done or ticks_rem == 0
                state["steps"] += 1
                ep_steps += 1
                if due and viewer is not None and viewer.is_running():
                    viewer.sync()
            if n_eps > 1:
                ep_info = state["info"]
                print(
                    f"[tandem ep={ep}] steps={ep_steps} legal={int(bool(ep_info.get('legal_delivery')))} "
                    f"pins={int(ep_info.get('credited_pins', 0))} "
                    f"strike={int(bool(ep_info.get('legal_strike')))} "
                    f"reason={ep_info.get('end_reason', 'incomplete')}",
                    flush=True,
                )
            if ticks_rem is not None and ticks_rem <= 0:
                break

    def _fin(_r: Runner, arrs: dict[str, np.ndarray]) -> dict[str, Any]:
        info = state["info"]
        legal, pins = bool(info.get("legal_delivery")), int(info.get("credited_pins", 0))
        strike, reason = bool(info.get("legal_strike")), info.get("end_reason", "incomplete")
        print(
            f"[tandem] Simulated twin (not the real pins): steps={state['steps']} legal={int(legal)} "
            f"pins={pins} strike={int(strike)} reason={reason}",
            flush=True,
        )
        if len(arrs["t"]) > 0:
            rms = np.round(np.sqrt(np.mean((arrs["target"][:, :4] - arrs["q_real"][:, :4]) ** 2, axis=0)), 4)
            print(f"[tandem] Command vs real RMS (rad): {rms.tolist()}", flush=True)
        return {
            "obs_actor": (
                np.asarray(obs_hist, dtype=np.float32) if obs_hist else np.zeros((0, wrapped_obs_dim), dtype=np.float32)
            ),
            "qd": np.asarray(qd_hist, dtype=np.float32) if qd_hist else np.zeros((0, 4), dtype=np.float32),
            "sim_legal_strike": np.bool_(strike),
            "sim_credited_pins": np.int64(pins),
            "ball_xy": np.asarray(cfg.ball.spawn_pos, dtype=np.float64),
        }

    try:
        return _run_and_save(
            "tandem", args, cal, guard, home6, signs, env._control_dt, _run, _fin,
            settle_ticks=20, on_tick=_on_tick if args.gui else None,
        )
    finally:
        if viewer is not None:
            hold_s = max(0.0, float(args.hold_gui_s))
            if hold_s > 0.0:
                hold_end = time.perf_counter() + hold_s
                while viewer.is_running() and time.perf_counter() < hold_end:
                    viewer.sync()
                    time.sleep(0.05)
            viewer.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SO-101 bowling real-hardware safety bridge.")
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, htxt in (("shadow", "+-0.15 rad step diagnostics vs sim."),
                       ("replay", "Roll out dr=False policy and replay open-loop."),
                       ("tandem", "Closed-loop TwinEnv policy synced with real/fake arm.")):
        sp = sub.add_parser(mode, help=htxt)
        sp.add_argument("--live", action="store_true", help="Connect to real SO-101 servos.")
        sp.add_argument("--port", type=str, default=None, help="Serial port for live SO-101 servos.")
        sp.add_argument("--robot-id", type=str, default=DEFAULT_ROBOT_ID, help="lerobot calibration id.")
        sp.add_argument("--joint-signs", type=str, default=None, help="5 comma-separated +-1 signs for arm joints.")
        sp.add_argument("--workspace-config", type=str, default=None, help="Path to workspace YAML config.")
        sp.add_argument(
            "--max-tracking-err", type=float, default=0.60, help="Max allowed |target - q_meas| (rad) before fault."
        )
        sp.add_argument("--servo-p", type=int, default=16, help="Feetech P_Coefficient written at connect time.")
        sp.add_argument(
            "--fake-tau-s", type=float, default=0.05, help="Lag tau (s) for dry-run arm (match shadow t90/2.3)."
        )
        sp.add_argument("--fake-dead-ticks", type=int, default=0, help="Dry-run arm deadtime in 20 Hz ticks.")
        sp.add_argument(
            "--fake-elbow-sag", type=float, default=0.0, help="Dry-run arm shortfall (rad, >=0) when the elbow lifts."
        )
        sp.add_argument("--max-ticks", type=int, default=None, help="Limit number of run ticks.")
        sp.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for saved telemetry .npz.")
        if mode in ("replay", "tandem"):
            sp.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint.")
            sp.add_argument(
                "--ball-xy", type=str, default=None, metavar="X,Y",
                help="Measured real ball centre in metres from the robot base (default: workspace spawn_pos). "
                     "The policy only sees this simulated ball, never the real one.",
            )
            sp.add_argument("--seed", type=int, default=0, help="Reset seed (dr=False makes rollouts seed-invariant).")
        if mode == "tandem":
            sp.add_argument("--gui", action="store_true", help="Show twin sim in MuJoCo viewer (use mjpython on macOS).")
            sp.add_argument("--hold-gui-s", type=float, default=2.5, help="Seconds to keep tandem GUI open at end.")
            sp.add_argument("--episodes", type=int, default=1, help="Number of sequential tandem episodes.")
            sp.add_argument("--reset-delay", type=float, default=2.0, help="Pause (s) between tandem episodes.")
        if mode == "replay":
            sp.add_argument("--allow-non-strike", action="store_true", help="Allow replaying a non-striking rollout.")
            sp.add_argument(
                "--interp-substeps", type=int, default=1,
                help="Commands per policy step, linearly interpolated (--max-ticks still counts policy steps).",
            )
            sp.add_argument("--lead-s", type=float, default=0.0, help="Velocity lead feedforward time (s).")
            sp.add_argument("--elbow-ff", type=float, default=0.0, help="Upward elbow gravity feedforward (rad).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.live and not args.port:
        print("Error: --port is required when --live is set.", file=sys.stderr)
        raise SystemExit(2)
    if args.live and args.mode in ("replay", "tandem") and not args.joint_signs:
        print(
            f"Error: --joint-signs is required for --live {args.mode} after confirming signs in shadow.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if not 1 <= args.servo_p <= 64:
        print(f"Error: --servo-p must be in [1, 64], got {args.servo_p}.", file=sys.stderr)
        raise SystemExit(2)
    if args.fake_dead_ticks < 0:
        print(f"Error: --fake-dead-ticks must be >= 0, got {args.fake_dead_ticks}.", file=sys.stderr)
        raise SystemExit(2)
    if args.fake_elbow_sag < 0.0:
        print(f"Error: --fake-elbow-sag must be >= 0, got {args.fake_elbow_sag}.", file=sys.stderr)
        raise SystemExit(2)
    if args.mode == "replay" and not 1 <= args.interp_substeps <= 10:
        print(f"Error: --interp-substeps must be in [1, 10], got {args.interp_substeps}.", file=sys.stderr)
        raise SystemExit(2)
    try:
        signs = parse_joint_signs(args.joint_signs)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    return {"shadow": run_shadow, "replay": run_replay, "tandem": run_tandem}[args.mode](args, signs)


if __name__ == "__main__":
    raise SystemExit(main())

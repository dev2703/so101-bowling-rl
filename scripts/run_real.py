"""Real-hardware bridge and safety runner for SO-101 bowling (Phase 1)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import signal
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import torch

from so101_bowling.assets import SceneEntityIds
from so101_bowling.config import (
    ACTIVE_JOINTS,
    ALL_JOINTS,
    CalibrationMap,
    WorkspaceConfig,
    hw_to_mjcf,
    intersect_joint_limits,
    load_calibration,
    load_config,
    mjcf_to_hw,
)
from so101_bowling.env import SO101BowlingEnv
from so101_bowling.policy import load_actor
from so101_bowling.scorer import DeliveryPhase

# Bare joint keys and floats are required by lerobot's ensure_safe_goal_position().
MAX_RELATIVE_TARGET: dict[str, float] = {
    "shoulder_pan": 12.0,
    "shoulder_lift": 12.0,
    "elbow_flex": 12.0,
    "wrist_flex": 12.0,
    "wrist_roll": 5.0,
    "gripper": 5.0,
}
DEFAULT_ROBOT_ID = "aligned_follower"
DEFAULT_OUT_DIR = Path("runs/real")


class SafetyFault(RuntimeError):
    """Raised when a hardware, calibration, limit, tracking, FK, or timing safety check fails."""


class SafeExitRequested(Exception):
    """Raised on the first SIGINT so the runner aborts cleanly."""


def home_q6(
    cfg: WorkspaceConfig,
    limits: Mapping[str, tuple[float, float]],
    cal: CalibrationMap,
) -> dict[str, float]:
    """Return 6-joint home pose clipped at least 2 encoder counts inside intersected limits."""
    out: dict[str, float] = {}
    for j in ALL_JOINTS:
        lo, hi = limits[j]
        jc = cal.joints[j]
        if jc.norm_mode == "range_0_100":
            inset = 2.0 * (jc.mjcf_max - jc.mjcf_min) / (jc.range_max - jc.range_min)
        else:
            inset = 2.0 * (2.0 * math.pi) / (cal.counts_per_rev - 1)
        out[j] = float(np.clip(cfg.robot.home_qpos[j], lo + inset, hi - inset))
    return out


def q6_from_active(q4: np.ndarray, home6: Mapping[str, float]) -> dict[str, float]:
    """Build a 6-joint dict from active 4-DOF targets plus held wrist_roll and gripper from home6."""
    arr = np.asarray(q4, dtype=np.float64)
    if arr.shape != (len(ACTIVE_JOINTS),):
        raise ValueError(f"Expected 4 active joint targets, got shape {arr.shape}")
    out = {j: float(arr[i]) for i, j in enumerate(ACTIVE_JOINTS)}
    out["wrist_roll"] = float(home6["wrist_roll"])
    out["gripper"] = float(home6["gripper"])
    return out


def active_from_q6(q6: Mapping[str, float]) -> np.ndarray:
    """Extract active 4-DOF array from a 6-joint dict."""
    return np.array([float(q6[j]) for j in ACTIVE_JOINTS], dtype=np.float64)


def parse_joint_signs(raw: str | None) -> dict[str, float] | None:
    """Parse 5 comma-separated +-1 signs matching ALL_JOINTS[:5]."""
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    deg_joints = ALL_JOINTS[:5]
    if len(parts) != len(deg_joints):
        raise ValueError(
            f"--joint-signs must have {len(deg_joints)} comma-separated +-1 values for {deg_joints}, got {raw!r}"
        )
    signs: dict[str, float] = {}
    for j, token in zip(deg_joints, parts):
        if token in ("1", "+1", "1.0", "+1.0"):
            signs[j] = 1.0
        elif token in ("-1", "-1.0"):
            signs[j] = -1.0
        else:
            raise ValueError(f"Invalid sign {token!r} for {j}; expected +1 or -1")
    return signs


class FakeBus:
    """Minimal mock of lerobot SerialMotorsBus modeling torque, stale goals, and disconnect."""

    def __init__(self, initial_raw: Mapping[str, int]) -> None:
        self.is_connected = False
        self.torque_enabled = False
        self.present_pos: dict[str, int] = {j: int(initial_raw[j]) for j in ALL_JOINTS}
        # Deliberately stale initial Goal_Position to catch pre-torque-enable P4 bugs.
        self.goal_pos: dict[str, int] = {j: 0 for j in ALL_JOINTS}
        self.goal_at_enable: dict[str, int] | None = None
        self.disconnect_calls: list[bool] = []

    def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        del motors, num_retry
        self.torque_enabled = False

    def enable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        del motors, num_retry
        self.goal_at_enable = dict(self.goal_pos)
        self.torque_enabled = True

    def sync_read(
        self,
        data_name: str,
        motors: Any = None,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> dict[str, int]:
        del num_retry
        if data_name != "Present_Position" or normalize:
            raise NotImplementedError(f"FakeBus.sync_read unsupported: {data_name!r}, normalize={normalize}")
        names = list(ALL_JOINTS) if motors is None else ([motors] if isinstance(motors, str) else list(motors))
        return {m: int(self.present_pos[m]) for m in names}

    def sync_write(
        self,
        data_name: str,
        values: Mapping[str, int] | int,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> None:
        del num_retry
        if data_name != "Goal_Position" or normalize or not isinstance(values, Mapping):
            raise NotImplementedError(f"FakeBus.sync_write unsupported: {data_name!r}, normalize={normalize}")
        for m, v in values.items():
            self.goal_pos[m] = int(v)

    def disconnect(self, disable_torque: bool = True) -> None:
        if not self.is_connected:
            return
        if disable_torque:
            self.disable_torque()
        self.is_connected = False
        self.disconnect_calls.append(bool(disable_torque))


class FakeArm:
    """First-order lag fake SO-101 arm speaking lerobot dicts/units (continuous or quantized)."""

    def __init__(
        self,
        cal: CalibrationMap,
        home6: Mapping[str, float],
        *,
        signs: Mapping[str, float] | None = None,
        init_offset_rad: tuple[float, ...] = (0.02, -0.02, 0.02, -0.02, 0.0, 0.0),
        tau_s: float = 0.05,
        dt_s: float = 0.05,
        quantize: bool = False,
    ) -> None:
        self._cal = cal
        self._tau_s = float(tau_s)
        self._dt_s = float(dt_s)
        self._quantize = bool(quantize)
        self.is_calibrated = True
        self.calibration_fpath = Path("fake_aligned_follower.json")
        self.config = SimpleNamespace(
            position_p_coefficient=16,
            position_i_coefficient=0,
            position_d_coefficient=32,
            max_relative_target=dict(MAX_RELATIVE_TARGET),
            disable_torque_on_disconnect=True,
        )
        self.calibration = {
            j: SimpleNamespace(
                id=idx + 1,
                drive_mode=jc.drive_mode,
                homing_offset=jc.homing_offset,
                range_min=jc.range_min,
                range_max=jc.range_max,
            )
            for idx, (j, jc) in enumerate(cal.joints.items())
        }
        if len(init_offset_rad) != len(ALL_JOINTS):
            raise ValueError(f"Expected {len(ALL_JOINTS)} initial offsets, got {len(init_offset_rad)}")
        q_init = {j: float(home6[j]) + float(off) for j, off in zip(ALL_JOINTS, init_offset_rad)}
        hw_init = mjcf_to_hw(q_init, cal, signs)
        self._hw_pos = {j: float(hw_init[f"{j}.pos"]) for j in ALL_JOINTS}
        raw_init = {j: self._to_raw(j, self._hw_pos[j]) for j in ALL_JOINTS}
        if self._quantize:
            for j in ALL_JOINTS:
                self._hw_pos[j] = self._from_raw(j, raw_init[j])
        self._raw_float = {j: float(raw_init[j]) for j in ALL_JOINTS}
        self.bus = FakeBus(raw_init)

    def _to_raw(self, j: str, hw_val: float) -> int:
        jc = self._cal.joints[j]
        if jc.norm_mode == "range_0_100":
            bounded = min(100.0, max(0.0, float(hw_val)))
            return int((bounded / 100.0) * (jc.range_max - jc.range_min) + jc.range_min)
        mid = 0.5 * (jc.range_min + jc.range_max)
        max_res = self._cal.counts_per_rev - 1
        return int((float(hw_val) * max_res / 360.0) + mid)

    def _from_raw(self, j: str, raw_val: int) -> float:
        jc = self._cal.joints[j]
        bounded = min(jc.range_max, max(jc.range_min, int(raw_val)))
        if jc.norm_mode == "range_0_100":
            return ((bounded - jc.range_min) / (jc.range_max - jc.range_min)) * 100.0
        mid = 0.5 * (jc.range_min + jc.range_max)
        max_res = self._cal.counts_per_rev - 1
        return (int(raw_val) - mid) * 360.0 / max_res

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    def _configure(self) -> None:
        """Hook mimicking SOFollower.configure() inside torque_disabled()."""

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        self.bus.is_connected = True
        self.bus.disable_torque()
        try:
            self._configure()
        finally:
            self.bus.enable_torque()

    def _current_obs(self) -> dict[str, float]:
        if self._quantize:
            return {f"{j}.pos": self._from_raw(j, self.bus.present_pos[j]) for j in ALL_JOINTS}
        return {f"{j}.pos": float(self._hw_pos[j]) for j in ALL_JOINTS}

    def get_observation(self) -> dict[str, float]:
        return self._current_obs()

    def send_action(self, action: Mapping[str, float]) -> dict[str, float]:
        caps = self.config.max_relative_target
        sent: dict[str, float] = {}
        alpha = 1.0 - math.exp(-self._dt_s / self._tau_s) if self._tau_s > 0.0 else 1.0
        obs_now = self._current_obs()
        for j in ALL_JOINTS:
            goal = float(action[f"{j}.pos"])
            cur = obs_now[f"{j}.pos"]
            cap = float(caps[j])
            clipped = cur + max(-cap, min(cap, goal - cur))
            raw_goal = self._to_raw(j, clipped)
            self.bus.goal_pos[j] = raw_goal
            if self._quantize:
                self._raw_float[j] += alpha * (raw_goal - self._raw_float[j])
                raw_now = int(round(self._raw_float[j]))
                self.bus.present_pos[j] = raw_now
                self._hw_pos[j] = self._from_raw(j, raw_now)
            else:
                self._hw_pos[j] = cur + alpha * (clipped - cur)
                self.bus.present_pos[j] = self._to_raw(j, self._hw_pos[j])
            sent[f"{j}.pos"] = clipped
        return sent

    def disconnect(self) -> None:
        self.bus.disconnect(disable_torque=self.config.disable_torque_on_disconnect)


def make_robot(port: str, robot_id: str = DEFAULT_ROBOT_ID) -> Any:
    """Lazily import lerobot and instantiate a live SO101Follower robot."""
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as exc:
        print(
            "Missing optional 'hardware' dependency (lerobot). "
            "Install with: uv pip install -e '.[hardware]' (or pip install -e '.[hardware]')",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    return SO101Follower(
        SO101FollowerConfig(
            port=port,
            id=robot_id,
            use_degrees=True,
            max_relative_target=dict(MAX_RELATIVE_TARGET),
        )
    )


def verify_calibration(robot: Any, cal: CalibrationMap) -> None:
    """Verify robot.calibration matches configs/so101_calibration.yaml before connecting."""
    robot_cal = getattr(robot, "calibration", None) or {}
    cal_path = getattr(robot, "calibration_fpath", None)
    mismatches: list[str] = []
    for name in ALL_JOINTS:
        if name not in robot_cal:
            mismatches.append(f"{name}: missing from robot.calibration")
            continue
        rc = robot_cal[name]
        jc = cal.joints[name]
        for attr in ("range_min", "range_max", "homing_offset", "drive_mode"):
            got = int(getattr(rc, attr))
            exp = int(getattr(jc, attr))
            if got != exp:
                mismatches.append(f"{name}.{attr}: robot={got} != yaml={exp}")
    if mismatches:
        src = f" ({cal_path})" if cal_path is not None else ""
        raise SafetyFault(f"Calibration mismatch{src} vs so101_calibration.yaml:\n  " + "\n  ".join(mismatches))


class SafetyGuard:
    """Per-pose joint-limit, tracking, and MuJoCo FK floor/foul-line safety guard."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ids: SceneEntityIds,
        limits: Mapping[str, tuple[float, float]],
        *,
        z_floor: float,
        x_max: float,
        max_tracking_err: float = 0.35,
    ) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self._ids = ids
        self.limits = dict(limits)
        self.z_floor = float(z_floor)
        self.x_max = float(x_max)
        self.max_tracking_err = float(max_tracking_err)

        self._all_qpos_addrs = model.jnt_qposadr[ids.all_joint_ids]
        self._arm_geoms = np.array(sorted(ids.arm_geom_ids), dtype=np.intp)
        arm_aabb = model.geom_aabb[self._arm_geoms].reshape(-1, 2, 3)
        self._arm_c = arm_aabb[:, 0].copy()
        self._arm_h = arm_aabb[:, 1].copy()

        base_shoulder = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("base", "shoulder")
        }
        self._distal_geoms = np.array(
            [g for g in self._arm_geoms if int(model.geom_bodyid[g]) not in base_shoulder],
            dtype=np.intp,
        )
        distal_aabb = model.geom_aabb[self._distal_geoms].reshape(-1, 2, 3)
        self._distal_c = distal_aabb[:, 0].copy()
        self._distal_h = distal_aabb[:, 1].copy()

    def fk_bounds(self, q6: Mapping[str, float]) -> tuple[float, float, np.ndarray]:
        """Compute (min_distal_z, max_arm_x, paddle_pos) on an isolated MjData."""
        self._data.qpos[self._all_qpos_addrs] = [float(q6[j]) for j in ALL_JOINTS]
        mujoco.mj_kinematics(self._model, self._data)
        paddle = self._data.site_xpos[self._ids.gripper_site_id].copy()

        x_axes = self._data.geom_xmat[self._arm_geoms, :3]
        max_x_vals = self._data.geom_xpos[self._arm_geoms, 0] + np.sum(
            x_axes * self._arm_c + np.abs(x_axes) * self._arm_h, axis=1
        )
        max_arm_x = max(float(max_x_vals.max()), float(paddle[0]))

        z_axes = self._data.geom_xmat[self._distal_geoms, 6:9]
        min_z_vals = self._data.geom_xpos[self._distal_geoms, 2] + np.sum(
            z_axes * self._distal_c - np.abs(z_axes) * self._distal_h, axis=1
        )
        min_distal_z = min(float(min_z_vals.min()), float(paddle[2]))
        return min_distal_z, max_arm_x, paddle

    def check_pose(self, q6: Mapping[str, float], *, label: str, limit_slack: float = 0.0) -> None:
        """Check finiteness, joint limits (+slack), FK floor clearance, and FK foul line."""
        for j in ALL_JOINTS:
            if j not in q6:
                raise SafetyFault(f"[{label}] Missing joint {j!r}")
            val = float(q6[j])
            if not math.isfinite(val):
                raise SafetyFault(f"[{label}] Non-finite angle for {j}: {val!r}")
            lo, hi = self.limits[j]
            if val < lo - limit_slack or val > hi + limit_slack:
                raise SafetyFault(
                    f"[{label}] Joint {j}={val:.4f} rad outside limits [{lo - limit_slack:.4f}, {hi + limit_slack:.4f}]"
                )
        min_z, max_x, _ = self.fk_bounds(q6)
        if min_z < self.z_floor:
            raise SafetyFault(f"[{label}] Distal arm z_min={min_z:.4f}m below floor limit {self.z_floor:.4f}m")
        if max_x > self.x_max:
            raise SafetyFault(f"[{label}] Arm reach max_x={max_x:.4f}m exceeds foul line {self.x_max:.4f}m")

    def check_target(
        self,
        target6: Mapping[str, float],
        q_meas6: Mapping[str, float] | None = None,
        *,
        target_limit_slack: float = 0.0,
    ) -> None:
        """Validate commanded target and optional measured tracking error + pose."""
        self.check_pose(target6, label="target", limit_slack=target_limit_slack)
        if q_meas6 is not None:
            self.check_pose(q_meas6, label="measured", limit_slack=0.15)
            worst_j = max(ALL_JOINTS, key=lambda j: abs(float(target6[j]) - float(q_meas6[j])))
            worst_err = abs(float(target6[worst_j]) - float(q_meas6[worst_j]))
            if worst_err > self.max_tracking_err:
                raise SafetyFault(
                    f"Tracking divergence / stall / collision on {worst_j}: "
                    f"|target - q_meas|={worst_err:.4f} > {self.max_tracking_err:.4f} rad"
                )


@dataclass
class RunLog:
    t: list[float] = field(default_factory=list)
    target: list[np.ndarray] = field(default_factory=list)
    q_real: list[np.ndarray] = field(default_factory=list)
    send_ms: list[float] = field(default_factory=list)
    read_ms: list[float] = field(default_factory=list)
    loop_ms: list[float] = field(default_factory=list)

    def as_arrays(self) -> dict[str, np.ndarray]:
        n = len(self.t)
        empty6 = np.zeros((0, len(ALL_JOINTS)), dtype=np.float64)
        return {
            "t": np.asarray(self.t, dtype=np.float64),
            "target": np.asarray(self.target, dtype=np.float64) if n else empty6,
            "q_real": np.asarray(self.q_real, dtype=np.float64) if n else empty6,
            "send_ms": np.asarray(self.send_ms, dtype=np.float64),
            "read_ms": np.asarray(self.read_ms, dtype=np.float64),
            "loop_ms": np.asarray(self.loop_ms, dtype=np.float64),
        }


class Runner:
    """Real/Fake hardware lifecycle, safety-guarded 20 Hz control ticks, and SIGINT handling."""

    def __init__(
        self,
        robot: Any,
        cal: CalibrationMap,
        guard: SafetyGuard,
        home6: Mapping[str, float],
        *,
        signs: Mapping[str, float] | None = None,
        dt_s: float = 0.05,
        live: bool = False,
        clock: Callable[[], float] = time.perf_counter,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.robot = robot
        self.cal = cal
        self.guard = guard
        self.home6 = {j: float(home6[j]) for j in ALL_JOINTS}
        self.signs = signs
        self.dt_s = float(dt_s)
        self._live = bool(live)
        self.clock = clock
        self.sleep_fn = sleep_fn if sleep_fn is not None else (time.sleep if live else (lambda _s: None))

        self.q_meas: dict[str, float] | None = None
        self.last_target: dict[str, float] = dict(self.home6)
        self.sigint_requested = False
        self.interrupted = False
        self.log = RunLog()

        self._connected = False
        self._disconnected = False
        self._motion_started = False
        self._t0: float | None = None
        self._t_next: float | None = None
        self._consecutive_overruns = 0

    def connect_and_verify(self) -> dict[str, float]:
        """PREFLIGHT->CONNECT->VERIFY: sync Goal_Position before torque, connect, verify pose."""
        verify_calibration(self.robot, self.cal)
        if self._live:
            print(
                "NOTE: ensure SO-101 arm is supported/power-cycled before connect "
                "(configure() briefly disables torque).",
                flush=True,
            )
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

        # Backup hold immediately after connect() as well.
        try:
            obs0 = self.robot.get_observation()
            hold0 = {f"{j}.pos": float(obs0[f"{j}.pos"]) for j in ALL_JOINTS}
            self.robot.send_action(hold0)
        except Exception as exc:
            raise SafetyFault(f"Failed initial position read/hold on connect: {exc}") from exc

        q0 = hw_to_mjcf(obs0, self.cal, self.signs)
        try:
            self.guard.check_pose(q0, label="initial", limit_slack=0.15)
        except SafetyFault as exc:
            raise SafetyFault(f"{exc} — move the arm closer to home by hand") from exc
        self.q_meas = q0
        self.last_target = dict(q0)
        return q0

    def tick(
        self,
        target6: Mapping[str, float],
        *,
        enforce_sigint: bool = True,
        record: bool = True,
        target_limit_slack: float = 0.0,
    ) -> dict[str, float]:
        """Run one guarded 20 Hz send -> pace -> read -> guard tick."""
        if enforce_sigint and self.sigint_requested:
            raise SafeExitRequested("SIGINT requested")

        t_loop0 = float(self.clock())
        if self._t0 is None:
            self._t0 = t_loop0
        self._t_next = (t_loop0 + self.dt_s) if self._t_next is None else (self._t_next + self.dt_s)

        self.guard.check_target(target6, self.q_meas, target_limit_slack=target_limit_slack)
        hw_cmd = mjcf_to_hw(target6, self.cal, self.signs)
        self._motion_started = True

        t_s0 = float(self.clock())
        try:
            sent = self.robot.send_action(hw_cmd)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            raise SafetyFault(f"send_action failed: {exc}") from exc
        send_ms = (float(self.clock()) - t_s0) * 1000.0

        clipped = [j for j in ALL_JOINTS if abs(float(sent[f"{j}.pos"]) - float(hw_cmd[f"{j}.pos"])) > 1e-3]
        if clipped:
            print(f"WARNING: max_relative_target clipped joints: {clipped}", file=sys.stderr, flush=True)

        now = float(self.clock())
        if now > self._t_next + self.dt_s:
            self._consecutive_overruns += 1
            self._t_next = now
            if self._consecutive_overruns >= 3:
                raise SafetyFault(f"Control loop overran deadline {self._consecutive_overruns} times in a row")
        else:
            self._consecutive_overruns = 0
            rem = self._t_next - now
            if rem > 0.0:
                self.sleep_fn(rem)

        t_r0 = float(self.clock())
        try:
            obs = self.robot.get_observation()
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            raise SafetyFault(f"get_observation failed: {exc}") from exc
        t_r1 = float(self.clock())
        read_ms = (t_r1 - t_r0) * 1000.0
        loop_ms = (t_r1 - t_loop0) * 1000.0

        q_new = hw_to_mjcf(obs, self.cal, self.signs)
        self.guard.check_pose(q_new, label="measured", limit_slack=0.15)
        self.q_meas = q_new
        self.last_target = {j: float(target6[j]) for j in ALL_JOINTS}

        if record:
            self.log.t.append(t_r1 - self._t0)
            self.log.target.append(np.array([self.last_target[j] for j in ALL_JOINTS], dtype=np.float64))
            self.log.q_real.append(np.array([q_new[j] for j in ALL_JOINTS], dtype=np.float64))
            self.log.send_ms.append(send_ms)
            self.log.read_ms.append(read_ms)
            self.log.loop_ms.append(loop_ms)
        return q_new

    def ramp_to(
        self,
        goal6: Mapping[str, float],
        *,
        max_vel_rad_s: float = 0.5,
        settle_tol: float = 0.06,
        settle_ticks: int = 10,
        max_settle_s: float = 3.0,
        enforce_sigint: bool = True,
    ) -> None:
        """Linearly ramp in joint space at <= max_vel_rad_s and wait for settle."""
        if self.q_meas is None:
            raise SafetyFault("Cannot ramp before initial measurement")
        self.guard.check_pose(goal6, label="ramp_goal", limit_slack=0.0)
        q_start = np.array([self.q_meas[j] for j in ALL_JOINTS], dtype=np.float64)
        q_goal = np.array([float(goal6[j]) for j in ALL_JOINTS], dtype=np.float64)

        start_excess = max(
            0.0,
            max(
                max(self.guard.limits[j][0] - q_start[i], q_start[i] - self.guard.limits[j][1])
                for i, j in enumerate(ALL_JOINTS)
            ),
        )
        max_step = float(max_vel_rad_s) * self.dt_s
        dist = float(np.max(np.abs(q_goal - q_start)))
        n_steps = max(1, math.ceil(dist / max_step)) if dist > 0.0 else 0

        waypoints: list[tuple[dict[str, float], float]] = []
        for k in range(1, n_steps + 1):
            frac = k / n_steps
            slack = 0.0 if k == n_steps else start_excess
            q_wp = {j: float(q_start[i] + frac * (q_goal[i] - q_start[i])) for i, j in enumerate(ALL_JOINTS)}
            try:
                self.guard.check_pose(q_wp, label="ramp_waypoint", limit_slack=slack)
            except SafetyFault as exc:
                raise SafetyFault(f"Unsafe ramp waypoint ({exc}) — move the arm closer to home by hand") from exc
            waypoints.append((q_wp, slack))

        for wp, slack in waypoints:
            self.tick(wp, enforce_sigint=enforce_sigint, record=False, target_limit_slack=slack)

        settled_run = 0
        max_wait_ticks = max(settle_ticks, math.ceil(max_settle_s / self.dt_s))
        for _ in range(max_wait_ticks):
            q_cur = self.tick(goal6, enforce_sigint=enforce_sigint, record=False, target_limit_slack=0.0)
            err = max(abs(q_cur[j] - float(goal6[j])) for j in ALL_JOINTS)
            settled_run = settled_run + 1 if err < settle_tol else 0
            if settled_run >= settle_ticks:
                return
        raise SafetyFault(f"Arm failed to settle within {settle_tol} rad of target in {max_settle_s:.1f}s")

    def hold_ticks(self, target6: Mapping[str, float], n_ticks: int, *, enforce_sigint: bool = True) -> None:
        """Hold a target pose for n_ticks control cycles."""
        for _ in range(n_ticks):
            self.tick(target6, enforce_sigint=enforce_sigint, record=False)

    def shutdown(self, *, fault: bool) -> None:
        """Disconnect once: torque ON only on in-motion fault; torque OFF cleanly or before motion."""
        if not self._connected or self._disconnected:
            return
        self._disconnected = True
        bus = getattr(self.robot, "bus", None)
        if bus is not None and not getattr(bus, "is_connected", True):
            return
        if fault and self._motion_started:
            try:
                obs = self.robot.get_observation()
                hold = {f"{j}.pos": float(obs[f"{j}.pos"]) for j in ALL_JOINTS}
                self.robot.send_action(hold)
            except Exception as exc:
                print(f"WARNING: could not refresh present hold on fault: {exc}", file=sys.stderr, flush=True)
            print(
                "WARNING: FAULT — arm still torqued — support it and power off",
                file=sys.stderr,
                flush=True,
            )
            try:
                bus.disconnect(disable_torque=False)
            except Exception as exc:
                print(f"WARNING: disconnect after fault failed: {exc}", file=sys.stderr, flush=True)
        elif getattr(self.robot, "is_connected", True):
            self.robot.disconnect()
        elif bus is not None:
            bus.disconnect(disable_torque=True)

    def run_session(self, run_fn: Callable[[Runner], None], *, settle_ticks: int = 0) -> None:
        """Execute full CONNECT -> RAMP_HOME -> RUN -> SETTLE -> RAMP_HOME -> DISCONNECT lifecycle."""
        fault = True
        is_main = threading.current_thread() is threading.main_thread()
        prev_handler = signal.getsignal(signal.SIGINT) if is_main else None

        def _on_sigint(_signum: int, _frame: Any) -> None:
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
                    self.hold_ticks(self.last_target, settle_ticks, enforce_sigint=True)
            except SafeExitRequested:
                self.interrupted = True
                print("SIGINT received — executing safe exit...", flush=True)
                if self._motion_started:
                    self.ramp_to(self.home6, enforce_sigint=False)
                fault = False
            else:
                if self._motion_started:
                    self.ramp_to(self.home6, enforce_sigint=False)
                fault = False
        finally:
            try:
                self.shutdown(fault=fault)
            finally:
                if is_main and prev_handler is not None:
                    signal.signal(signal.SIGINT, prev_handler)


@dataclass(frozen=True)
class _ShadowSegment:
    joint_name: str
    delta_rad: float
    ticks: int
    label: str


def _build_shadow_schedule(max_ticks: int | None) -> list[_ShadowSegment]:
    raw: list[_ShadowSegment] = []
    for j in ACTIVE_JOINTS:
        raw.extend((
            _ShadowSegment(j, 0.0, 20, f"{j} home hold (1.0s)"),
            _ShadowSegment(j, +0.15, 30, f"{j} +0.15 rad"),
            _ShadowSegment(j, 0.0, 30, f"{j} return home"),
            _ShadowSegment(j, -0.15, 30, f"{j} -0.15 rad"),
            _ShadowSegment(j, 0.0, 30, f"{j} return home"),
        ))
    if max_ticks is None:
        return raw
    limited: list[_ShadowSegment] = []
    rem = max_ticks
    for seg in raw:
        if rem <= 0:
            break
        take = min(rem, seg.ticks)
        limited.append(_ShadowSegment(seg.joint_name, seg.delta_rad, take, seg.label))
        rem -= take
    return limited


def _report_step_metrics(
    name: str,
    target_seg: np.ndarray,
    real_seg: np.ndarray,
    sim_seg: np.ndarray,
    q_start_real: float,
    q_start_sim: float,
    dt_s: float,
) -> None:
    def _stats(arr: np.ndarray, q0: float) -> tuple[str, str, float]:
        dead_idx = next((i for i, v in enumerate(arr) if abs(v - q0) > 0.01), None)
        dead_str = f"{dead_idx}" if dead_idx is not None else "n/a"
        tail = min(10, len(arr))
        ss_err = float(np.mean(target_seg[-tail:] - arr[-tail:]))
        q_ss = float(np.mean(arr[-tail:]))
        span = q_ss - q0
        if abs(span) > 0.02:
            t90_idx = next((i for i, v in enumerate(arr) if (v - q0) / span >= 0.9), None)
            t90_str = f"{t90_idx * dt_s:.2f}s" if t90_idx is not None else "n/a"
        else:
            t90_str = "n/a"
        return dead_str, t90_str, ss_err

    r_dead, r_t90, r_ss = _stats(real_seg, q_start_real)
    s_dead, s_t90, s_ss = _stats(sim_seg, q_start_sim)
    rms = float(np.sqrt(np.mean((target_seg - real_seg) ** 2)))
    print(
        f"  {name:18s} | dead(ticks) real={r_dead} sim={s_dead} | t90 real={r_t90} sim={s_t90} "
        f"| ss_err real={r_ss:+.4f} sim={s_ss:+.4f} | rms={rms:.4f}",
        flush=True,
    )


def _print_latency_stats(log: RunLog) -> None:
    arrs = log.as_arrays()
    if len(arrs["t"]) == 0:
        return
    for key in ("send_ms", "read_ms", "loop_ms"):
        vals = arrs[key]
        p50, p95, vmax = np.percentile(vals, [50, 95, 100])
        print(f"Latency {key:8s}: p50={p50:.2f}ms  p95={p95:.2f}ms  max={vmax:.2f}ms", flush=True)


def _build_context() -> tuple[
    WorkspaceConfig, CalibrationMap, dict[str, tuple[float, float]], SO101BowlingEnv, SafetyGuard, dict[str, float]
]:
    cfg = load_config()
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    env = SO101BowlingEnv(cfg=cfg, cal=cal, dr=False)
    guard = SafetyGuard(
        env.model,
        env.ids,
        limits,
        z_floor=cfg.table.pad_thickness + 0.015,
        x_max=cfg.delivery.foul_line_x,
    )
    return cfg, cal, limits, env, guard, home_q6(cfg, limits, cal)


def _make_arm(
    args: argparse.Namespace,
    cal: CalibrationMap,
    home6: Mapping[str, float],
    signs: Mapping[str, float] | None,
    dt_s: float,
) -> Any:
    if args.live:
        return make_robot(args.port, robot_id=args.robot_id)
    return FakeArm(cal, home6, signs=signs, tau_s=args.fake_tau_s, dt_s=dt_s)


def run_shadow(args: argparse.Namespace, signs: Mapping[str, float] | None) -> int:
    """Run shadow step-response diagnostic comparing physical servos vs MuJoCo sim."""
    _cfg, cal, _limits, env, guard, home6 = _build_context()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    env.reset(seed=0)
    schedule = _build_shadow_schedule(args.max_ticks)

    # Preflight: validate every target pose in the shadow schedule before connecting.
    targets: list[dict[str, float]] = []
    for seg in schedule:
        t6 = dict(home6)
        t6[seg.joint_name] = home6[seg.joint_name] + seg.delta_rad
        guard.check_target(t6)
        targets.append(t6)

    min_z_h, _max_x_h, home_paddle = guard.fk_bounds(home6)
    print(
        f"[shadow] Home FK paddle pos: x={home_paddle[0]:.3f}m, y={home_paddle[1]:+.3f}m, z={home_paddle[2]:.3f}m "
        f"(distal_z_min={min_z_h:.3f}m) — ruler-check against physical arm "
        f"(DEGREES midpoint vs homing half-turn can shift shoulder_lift ~6.7 deg)",
        flush=True,
    )

    dt_s = env._control_dt
    robot = _make_arm(args, cal, home6, signs, dt_s)
    runner = Runner(robot, cal, guard, home6, signs=signs, dt_s=dt_s, live=args.live)

    q_sim_hist: list[np.ndarray] = []
    step_records: list[tuple[_ShadowSegment, int, int, float, float]] = []

    def _run(r: Runner) -> None:
        cursor = 0
        for seg, t6 in zip(schedule, targets):
            if seg.delta_rad != 0.0:
                _, _, p_step = guard.fk_bounds(t6)
                dp_cm = (p_step - home_paddle) * 100.0
                print(
                    f"[shadow] {seg.label} -> expected paddle move: "
                    f"dx={dp_cm[0]:+.1f}cm, dy={dp_cm[1]:+.1f}cm, dz={dp_cm[2]:+.1f}cm",
                    flush=True,
                )
            j_idx = ACTIVE_JOINTS.index(seg.joint_name)
            q0_r = float(r.q_meas[seg.joint_name]) if r.q_meas is not None else home6[seg.joint_name]
            q0_s = float(env.data.qpos[env.ids.active_qpos_addrs[j_idx]])
            start_idx = cursor
            for _ in range(seg.ticks):
                r.tick(t6, enforce_sigint=True, record=True)
                env.data.ctrl[env.ids.active_actuator_ids] = active_from_q6(t6)
                mujoco.mj_step(env.model, env.data, nstep=env.substeps)
                q_sim_hist.append(env.data.qpos[env.ids.active_qpos_addrs].copy())
                cursor += 1
            if seg.delta_rad != 0.0:
                step_records.append((seg, start_idx, cursor, q0_r, q0_s))

    faulted = False
    try:
        runner.run_session(_run)
    except BaseException:
        faulted = True
        raise
    finally:
        arrs = runner.log.as_arrays()
        q_sim_arr = np.asarray(q_sim_hist, dtype=np.float64) if q_sim_hist else np.zeros((0, 4), dtype=np.float64)
        print(
            f"[shadow] Real P/I/D = ({robot.config.position_p_coefficient}, "
            f"{robot.config.position_i_coefficient}, {robot.config.position_d_coefficient}) | "
            f"Sim kp = {np.round(env.model.actuator_gainprm[env.ids.active_actuator_ids, 0], 2).tolist()}",
            flush=True,
        )
        for seg, s_i, e_i, q0_r, q0_s in step_records:
            j_idx = ACTIVE_JOINTS.index(seg.joint_name)
            _report_step_metrics(
                seg.label,
                arrs["target"][s_i:e_i, j_idx],
                arrs["q_real"][s_i:e_i, j_idx],
                q_sim_arr[s_i:e_i, j_idx],
                q0_r,
                q0_s,
                dt_s,
            )
        _print_latency_stats(runner.log)

        _save_telemetry(
            args.out_dir,
            "shadow",
            **arrs,
            q_sim=q_sim_arr,
            fault=np.bool_(faulted),
            interrupted=np.bool_(runner.interrupted),
        )

    return 130 if runner.interrupted else 0


def _save_telemetry(out_dir: str | Path, prefix: str, **arrays: Any) -> Path:
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = dest_dir / f"{prefix}_{ts}.npz"
    np.savez(out_path, **arrays)
    print(f"[{prefix}] Saved telemetry to {out_path}", flush=True)
    return out_path


def load_validated_actor(
    ckpt_path: str | Path,
    env: SO101BowlingEnv,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Load policy checkpoint; verify layout version, 37D/4D dims, action params (or warn if omitted)."""
    actor, obs_mean, obs_std = load_actor(ckpt_path)
    env_obs_dim = int(env.observation_space["actor"].shape[0])
    if obs_mean.shape != (env_obs_dim,):
        raise ValueError(
            f"Checkpoint expects {obs_mean.shape[0]}D actor observations, but env returns {env_obs_dim}D"
        )
    env_act_dim = int(env.action_space.shape[0])
    if actor.mean.out_features != env_act_dim:
        raise ValueError(
            f"Checkpoint expects {actor.mean.out_features}D actions, but env expects {env_act_dim}D"
        )
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    missing: list[str] = []
    for key, env_val in (
        ("max_action_rad", env.cfg.robot.max_action_rad),
        ("action_ema_alpha", env.cfg.robot.action_ema_alpha),
    ):
        val = ckpt_args.get(key) if isinstance(ckpt_args, Mapping) else None
        if val is None:
            missing.append(key)
        elif not math.isclose(float(val), float(env_val), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Checkpoint args[{key!r}]={val} != workspace config {env_val}")
    if missing:
        print(
            f"WARNING: checkpoint args omit {missing}; verify workspace "
            f"max_action_rad={env.cfg.robot.max_action_rad} and "
            f"action_ema_alpha={env.cfg.robot.action_ema_alpha} match training.",
            file=sys.stderr,
            flush=True,
        )
    return actor, obs_mean, obs_std


def _policy_action(
    actor: Any,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    actor_obs: np.ndarray,
) -> np.ndarray:
    """Compute deterministic mean action matching scripts/eval.py:78-82."""
    norm_obs = np.clip((actor_obs - obs_mean) / obs_std, -10.0, 10.0).astype(np.float32)
    with torch.no_grad():
        raw = actor.dist(torch.from_numpy(norm_obs).unsqueeze(0)).mean
    return np.clip(raw.squeeze(0).numpy(), -1.0, 1.0)


class TwinEnv(SO101BowlingEnv):
    """Sim twin: arm kinematically slaved to physical arm; ball/pins remain physical."""

    def __init__(self, exchange: Callable[[np.ndarray], np.ndarray], **kw: Any) -> None:
        kw["dr"] = False
        super().__init__(**kw)
        self._exchange = exchange
        self._sub = 0
        self._q0: np.ndarray | None = None
        self._q1: np.ndarray | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._sub = 0
        self._q0 = None
        self._q1 = None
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
                self._q0 = self.data.qpos[qa].copy()
                self._q1 = np.asarray(self._exchange(self._cmd_target.copy()), dtype=np.float64)
            assert self._q0 is not None and self._q1 is not None
            s0 = self._sub / self.substeps
            s1 = (self._sub + 1) / self.substeps
            q_cur = self._q0 + s0 * (self._q1 - self._q0)
            q_next = self._q0 + s1 * (self._q1 - self._q0)
            self.data.qpos[qa] = q_cur
            self.data.qvel[va] = (self._q1 - self._q0) / self._control_dt
            # Keep _cmd_target untouched while preventing implicitfast actuators from fighting real lag.
            self.data.ctrl[self.ids.active_actuator_ids] = q_next
        self._sub += 1
        snap = super()._advance()
        if (
            self._sub <= self.substeps
            and (self._sub == self.substeps or self.scorer.phase == DeliveryPhase.INVALID)
            and self._q1 is not None
        ):
            self.data.qpos[self.ids.active_qpos_addrs] = self._q1
        return snap


def _rollout_nominal(
    env: SO101BowlingEnv,
    guard: SafetyGuard,
    home6: Mapping[str, float],
    actor: Any,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Run deterministic dr=False rollout, guard all nominal targets, and warm up PyTorch policy."""
    obs, _ = env.reset(seed=seed)
    done = False
    info: dict[str, Any] = {}
    sim_targets: list[np.ndarray] = []
    sim_qpos: list[np.ndarray] = []
    sim_paddles: list[np.ndarray] = []
    while not done:
        act = _policy_action(actor, obs_mean, obs_std, obs["actor"])
        obs, _rew, term, trunc, info = env.step(act)
        sim_targets.append(env._cmd_target.copy())
        sim_qpos.append(env.data.qpos[env.ids.active_qpos_addrs].copy())
        sim_paddles.append(env.data.site_xpos[env.ids.gripper_site_id].copy())
        done = bool(term or trunc)
    for t4 in sim_targets:
        guard.check_target(q6_from_active(t4, home6))
    return sim_targets, sim_qpos, sim_paddles, info


def run_replay(args: argparse.Namespace, signs: Mapping[str, float] | None) -> int:
    """Roll out deterministic dr=False trajectory in sim, guard it, and replay open-loop at 20 Hz."""
    _cfg, cal, _limits, env, guard, home6 = _build_context()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    actor, obs_mean, obs_std = load_validated_actor(args.checkpoint, env)

    sim_targets, sim_qpos, sim_paddles, info = _rollout_nominal(
        env, guard, home6, actor, obs_mean, obs_std, args.seed
    )
    legal_delivery = bool(info.get("legal_delivery", False))
    credited_pins = int(info.get("credited_pins", 0))
    legal_strike = bool(info.get("legal_strike", False))
    end_reason = str(info.get("end_reason", "unknown"))
    if not legal_strike and not args.allow_non_strike:
        print(
            f"Error: Replay rollout did not score a legal strike "
            f"(legal={int(legal_delivery)} pins={credited_pins} reason={end_reason}); "
            "pass --allow-non-strike to run anyway",
            file=sys.stderr,
        )
        raise SystemExit(2)

    truncated = False
    if args.max_ticks is not None:
        limit_n = max(0, int(args.max_ticks))
        truncated = limit_n < len(sim_targets)
        sim_targets = sim_targets[:limit_n]
        sim_qpos = sim_qpos[:limit_n]
        sim_paddles = sim_paddles[:limit_n]

    target_seq = [q6_from_active(t4, home6) for t4 in sim_targets]

    if args.live:
        print(
            "[replay] Confirm signs and home ruler-check via shadow before live replay.",
            flush=True,
        )

    robot = _make_arm(args, cal, home6, signs, env._control_dt)
    runner = Runner(robot, cal, guard, home6, signs=signs, dt_s=env._control_dt, live=args.live)

    def _run(r: Runner) -> None:
        for q6 in target_seq:
            r.tick(q6, enforce_sigint=True, record=True)

    faulted = False
    try:
        runner.run_session(_run, settle_ticks=20)
    except BaseException:
        faulted = True
        raise
    finally:
        arrs = runner.log.as_arrays()
        n_exec = len(arrs["t"])
        q_sim_arr = np.asarray(sim_qpos, dtype=np.float64) if sim_qpos else np.zeros((0, 4), dtype=np.float64)
        p_sim_arr = np.asarray(sim_paddles, dtype=np.float64) if sim_paddles else np.zeros((0, 3), dtype=np.float64)
        print(
            f"[replay] Sim rollout: steps={len(target_seq)} legal={int(legal_delivery)} "
            f"pins={credited_pins} strike={int(legal_strike)} reason={end_reason}",
            flush=True,
        )
        if n_exec > 0 and len(q_sim_arr) >= n_exec:
            rms_4 = np.sqrt(np.mean((arrs["q_real"][:n_exec, :4] - q_sim_arr[:n_exec]) ** 2, axis=0))
            max_gap_m = 0.0
            for k in range(n_exec):
                qk = {j: float(arrs["q_real"][k, i]) for i, j in enumerate(ALL_JOINTS)}
                _, _, p_real = guard.fk_bounds(qk)
                max_gap_m = max(max_gap_m, float(np.linalg.norm(p_real - p_sim_arr[k])))
            print(
                f"[replay] Real vs sim RMS (rad): {np.round(rms_4, 4).tolist()} | "
                f"max FK paddle gap: {max_gap_m * 100.0:.2f} cm",
                flush=True,
            )
        _print_latency_stats(runner.log)
        _save_telemetry(
            args.out_dir,
            "replay",
            **arrs,
            q_sim=q_sim_arr,
            paddle_sim=p_sim_arr,
            legal_strike=np.bool_(legal_strike),
            credited_pins=np.int64(credited_pins),
            truncated=np.bool_(truncated),
            fault=np.bool_(faulted),
            interrupted=np.bool_(runner.interrupted),
        )

    return 130 if runner.interrupted else 0


def run_tandem(args: argparse.Namespace, signs: Mapping[str, float] | None) -> int:
    """Run closed-loop policy with physical arm slaved into MuJoCo ball/pin twin."""
    cfg, cal, _limits, env, guard, home6 = _build_context()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    actor, obs_mean, obs_std = load_validated_actor(args.checkpoint, env)
    # Preflight nominal rollout + PyTorch warm-up before connecting to hardware.
    _rollout_nominal(env, guard, home6, actor, obs_mean, obs_std, args.seed)

    exchange_slot: list[Callable[[np.ndarray], np.ndarray] | None] = [None]

    def _dispatch_exchange(target4: np.ndarray) -> np.ndarray:
        fn = exchange_slot[0]
        if fn is None:
            raise RuntimeError("TwinEnv exchange called before hardware session started")
        return fn(target4)

    twin = TwinEnv(exchange=_dispatch_exchange, cfg=cfg, cal=cal)
    obs, _ = twin.reset(seed=args.seed)

    if args.live:
        print(
            "[tandem] Confirm signs and home ruler-check via shadow before live tandem.",
            flush=True,
        )

    robot = _make_arm(args, cal, home6, signs, env._control_dt)
    runner = Runner(robot, cal, guard, home6, signs=signs, dt_s=env._control_dt, live=args.live)

    obs_actor_hist: list[np.ndarray] = []
    qd_hist: list[np.ndarray] = []
    ep_info: dict[str, Any] = {}
    ep_steps = 0

    def _run(r: Runner) -> None:
        nonlocal ep_info, ep_steps
        obs_cur = obs

        def _exchange(target4: np.ndarray) -> np.ndarray:
            q_real6 = r.tick(q6_from_active(target4, home6), enforce_sigint=True, record=True)
            return active_from_q6(q_real6)

        exchange_slot[0] = _exchange
        done = False
        while not done and (args.max_ticks is None or ep_steps < int(args.max_ticks)):
            act = _policy_action(actor, obs_mean, obs_std, obs_cur["actor"])
            obs_cur, _rew, term, trunc, info = twin.step(act)
            obs_actor_hist.append(obs_cur["actor"].copy())
            qd_hist.append(obs_cur["actor"][4:8].copy())
            ep_steps += 1
            done = bool(term or trunc)
            ep_info = info

    faulted = False
    try:
        runner.run_session(_run, settle_ticks=20)
    except BaseException:
        faulted = True
        raise
    finally:
        arrs = runner.log.as_arrays()
        obs_dim = int(env.observation_space["actor"].shape[0])
        obs_arr = np.asarray(obs_actor_hist, dtype=np.float32) if obs_actor_hist else np.zeros((0, obs_dim), dtype=np.float32)
        qd_arr = np.asarray(qd_hist, dtype=np.float32) if qd_hist else np.zeros((0, 4), dtype=np.float32)
        legal_delivery = bool(ep_info.get("legal_delivery", False))
        credited_pins = int(ep_info.get("credited_pins", 0))
        legal_strike = bool(ep_info.get("legal_strike", False))
        end_reason = str(ep_info.get("end_reason", "unknown" if ep_info else "incomplete"))
        print(
            f"[tandem] Episode: steps={ep_steps} legal={int(legal_delivery)} "
            f"pins={credited_pins} strike={int(legal_strike)} reason={end_reason}",
            flush=True,
        )
        if len(arrs["t"]) > 0:
            rms_4 = np.sqrt(np.mean((arrs["target"][:, :4] - arrs["q_real"][:, :4]) ** 2, axis=0))
            print(f"[tandem] Command vs real RMS (rad): {np.round(rms_4, 4).tolist()}", flush=True)
        _print_latency_stats(runner.log)
        _save_telemetry(
            args.out_dir,
            "tandem",
            **arrs,
            obs_actor=obs_arr,
            qd=qd_arr,
            legal_strike=np.bool_(legal_strike),
            credited_pins=np.int64(credited_pins),
            fault=np.bool_(faulted),
            interrupted=np.bool_(runner.interrupted),
        )

    return 130 if runner.interrupted else 0


def _add_common_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--live", action="store_true", help="Connect to real SO-101 servos (default: FakeArm dry-run).")
    subparser.add_argument("--port", type=str, default=None, help="Serial port for live SO-101 servos.")
    subparser.add_argument("--robot-id", type=str, default=DEFAULT_ROBOT_ID, help="lerobot calibration id.")
    subparser.add_argument(
        "--joint-signs",
        type=str,
        default=None,
        help="5 comma-separated +-1 signs (shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll).",
    )
    subparser.add_argument(
        "--fake-tau-s",
        type=float,
        default=0.05,
        help="First-order lag tau (s) for FakeArm dry-runs; match shadow t90/2.3 before --live.",
    )
    subparser.add_argument("--max-ticks", type=int, default=None, help="Limit number of run ticks.")
    subparser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for saved telemetry .npz.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101 bowling real-hardware safety bridge.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    shadow_p = subparsers.add_parser("shadow", help="Run +-0.15 rad step diagnostics vs simulation.")
    _add_common_args(shadow_p)

    replay_p = subparsers.add_parser("replay", help="Roll out dr=False policy and replay open-loop at 20 Hz.")
    _add_common_args(replay_p)
    replay_p.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint from scripts/train.py.")
    replay_p.add_argument("--seed", type=int, default=0, help="Reset seed (dr=False makes rollouts seed-invariant).")
    replay_p.add_argument("--allow-non-strike", action="store_true", help="Allow replaying a rollout that did not strike.")

    tandem_p = subparsers.add_parser("tandem", help="Run closed-loop TwinEnv policy synced with real/fake arm.")
    _add_common_args(tandem_p)
    tandem_p.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint from scripts/train.py.")
    tandem_p.add_argument("--seed", type=int, default=0, help="Reset seed (dr=False makes rollouts seed-invariant).")
    return parser.parse_args(argv)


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
    try:
        signs = parse_joint_signs(args.joint_signs)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if args.mode == "shadow":
        return run_shadow(args, signs)
    if args.mode == "replay":
        return run_replay(args, signs)
    if args.mode == "tandem":
        return run_tandem(args, signs)
    print(f"Error: unsupported mode {args.mode!r}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit and mocked integration tests for the SO-101 hardware bridge."""

from __future__ import annotations

import builtins
import importlib.util
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from so101_bowling import SO101BowlingEnv
from so101_bowling.config import (
    ALL_JOINTS, hw_to_mjcf, intersect_joint_limits, load_calibration, load_config, mjcf_to_hw,
)
from so101_bowling.policy import ActorCritic, RunningObsNorm, save_checkpoint

_RUN_REAL_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_real.py"


def _load_run_real():
    spec = importlib.util.spec_from_file_location("run_real", _RUN_REAL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_real"] = mod
    spec.loader.exec_module(mod)
    return mod


run_real = _load_run_real()


class MockBus:
    """In-memory Feetech bus modeling torque state, stale initial goals, and disconnect calls."""

    def __init__(self, initial_raw: dict[str, int]) -> None:
        self.is_connected = False
        self.torque_enabled = False
        self.present_pos = dict(initial_raw)
        self.goal_pos = {j: 0 for j in ALL_JOINTS}  # Deliberately stale until P4 sync.
        self.goal_at_enable: dict[str, int] | None = None
        self.disconnect_calls: list[bool] = []

    def disable_torque(self, _motors=None, _num_retry=0) -> None:
        self.torque_enabled = False

    def enable_torque(self, _motors=None, _num_retry=0) -> None:
        self.goal_at_enable = dict(self.goal_pos)
        self.torque_enabled = True

    def sync_read(self, data_name: str, motors=None, *, normalize: bool = True, num_retry: int = 0) -> dict[str, int]:
        del num_retry
        assert data_name == "Present_Position" and not normalize
        names = ALL_JOINTS if motors is None else ([motors] if isinstance(motors, str) else motors)
        return {m: int(self.present_pos[m]) for m in names}

    def sync_write(self, data_name: str, values: dict[str, int], *, normalize: bool = True, num_retry: int = 0) -> None:
        del num_retry
        assert data_name == "Goal_Position" and not normalize
        for m, v in values.items():
            self.goal_pos[m] = int(v)

    def disconnect(self, disable_torque: bool = True) -> None:
        if not self.is_connected:
            return
        if disable_torque:
            self.disable_torque()
        self.is_connected = False
        self.disconnect_calls.append(bool(disable_torque))


class MockArm:
    """Lagging mock SO-101 arm matching lerobot v0.7.0 encoder quantization when quantize=True."""

    def __init__(
        self,
        cal,
        home6,
        *,
        init_offset_rad=(0.02, -0.02, 0.02, -0.02, 0.0, 0.0),
        quantize: bool = False,
    ) -> None:
        self._cal, self._quantize = cal, bool(quantize)
        self.is_calibrated = True
        self.calibration_fpath = Path("fake_aligned_follower.json")
        self.config = SimpleNamespace(
            position_p_coefficient=16, position_i_coefficient=0, position_d_coefficient=32,
            max_relative_target=dict(run_real.MAX_RELATIVE_TARGET), disable_torque_on_disconnect=True,
        )
        self.calibration = {
            j: SimpleNamespace(drive_mode=jc.drive_mode, homing_offset=jc.homing_offset,
                               range_min=jc.range_min, range_max=jc.range_max)
            for j, jc in cal.joints.items()
        }
        q0 = {j: float(home6[j]) + float(off) for j, off in zip(ALL_JOINTS, init_offset_rad)}
        hw0 = mjcf_to_hw(q0, cal)
        self._hw_pos = {j: float(hw0[f"{j}.pos"]) for j in ALL_JOINTS}
        raw0 = {j: self._to_raw(j, self._hw_pos[j]) for j in ALL_JOINTS}
        if self._quantize:
            for j in ALL_JOINTS:
                self._hw_pos[j] = self._from_raw(j, raw0[j])
        self._raw_float = {j: float(raw0[j]) for j in ALL_JOINTS}
        self.bus = MockBus(raw0)

    def _to_raw(self, j: str, hw_val: float) -> int:
        jc = self._cal.joints[j]
        if jc.norm_mode == "range_0_100":
            b = min(100.0, max(0.0, float(hw_val)))
            return int((b / 100.0) * (jc.range_max - jc.range_min) + jc.range_min)
        mid = 0.5 * (jc.range_min + jc.range_max)
        return int((float(hw_val) * (self._cal.counts_per_rev - 1) / 360.0) + mid)

    def _from_raw(self, j: str, raw_val: int) -> float:
        jc = self._cal.joints[j]
        if jc.norm_mode == "range_0_100":
            b = min(jc.range_max, max(jc.range_min, int(raw_val)))
            return ((b - jc.range_min) / (jc.range_max - jc.range_min)) * 100.0
        mid = 0.5 * (jc.range_min + jc.range_max)
        return (int(raw_val) - mid) * 360.0 / (self._cal.counts_per_rev - 1)

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    def _configure(self) -> None:
        pass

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

    def send_action(self, action) -> dict[str, float]:
        caps = self.config.max_relative_target
        alpha = 1.0 - np.exp(-1.0)  # dt = tau = 0.05 s
        obs_now = self._current_obs()
        sent: dict[str, float] = {}
        for j in ALL_JOINTS:
            cur, cap = obs_now[f"{j}.pos"], float(caps[j])
            clipped = cur + max(-cap, min(cap, float(action[f"{j}.pos"]) - cur))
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


def _make_guard():
    cfg, cal = load_config(), load_calibration()
    limits = intersect_joint_limits(cal)
    env = SO101BowlingEnv(cfg=cfg, cal=cal, dr=False)
    guard = run_real.SafetyGuard(
        env.model, env.ids, limits,
        z_floor=cfg.table.pad_thickness + 0.015, x_max=cfg.delivery.foul_line_x,
    )
    return cfg, cal, limits, env, guard, run_real.home_q6(cfg, limits, cal)


def _make_synthetic_ckpt(tmp_path: Path, *, max_action_rad=None, action_ema_alpha=None, name="ckpt.pt") -> Path:
    ckpt_path = tmp_path / name
    model = ActorCritic(37, 4, hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    cfg_dict: dict[str, object] = {"hidden": 32}
    if max_action_rad is not None:
        cfg_dict["max_action_rad"] = max_action_rad
    if action_ema_alpha is not None:
        cfg_dict["action_ema_alpha"] = action_ema_alpha
    save_checkpoint(ckpt_path, model, opt, RunningObsNorm(37), RunningObsNorm(69), 37, 69, 4, cfg_dict, 1, (-1.0, 0.0, 0.0))
    return ckpt_path


def test_hw_roundtrip_and_gripper():
    cfg, cal = load_config(), load_calibration()
    limits = intersect_joint_limits(cal)
    rng = np.random.default_rng(42)

    for _ in range(10):
        q = {j: float(rng.uniform(*limits[j])) for j in ALL_JOINTS}
        signs = {j: float(rng.choice([-1.0, 1.0])) for j in ALL_JOINTS[:5]}
        rec = hw_to_mjcf(mjcf_to_hw(q, cal, signs), cal, signs)
        for j in ALL_JOINTS:
            assert rec[j] == pytest.approx(q[j], abs=1e-12)

    grp = cal.joints["gripper"]
    zeros = {j: 0.0 for j in ALL_JOINTS}
    assert mjcf_to_hw({**zeros, "gripper": grp.mjcf_min}, cal)["gripper.pos"] == pytest.approx(0.0, abs=1e-9)
    assert mjcf_to_hw({**zeros, "gripper": grp.mjcf_max}, cal)["gripper.pos"] == pytest.approx(100.0, abs=1e-9)
    assert mjcf_to_hw(run_real.home_q6(cfg, limits, cal), cal)["gripper.pos"] == pytest.approx(1.177, abs=0.02)
    assert mjcf_to_hw({**zeros, "gripper": grp.mjcf_min - 0.5}, cal)["gripper.pos"] == 0.0
    assert mjcf_to_hw({**zeros, "gripper": grp.mjcf_max + 0.5}, cal)["gripper.pos"] == 100.0
    with pytest.raises(ValueError, match="Gripper"):
        mjcf_to_hw(zeros, cal, {"gripper": -1.0})


def test_hw_limits_inside_calibration():
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    zeros = {j: 0.0 for j in ALL_JOINTS}
    for j in ALL_JOINTS[:5]:
        jc = cal.joints[j]
        max_deg = 0.5 * (jc.range_max - jc.range_min) * 360.0 / (cal.counts_per_rev - 1)
        for bound in limits[j]:
            assert abs(mjcf_to_hw({**zeros, j: bound}, cal)[f"{j}.pos"]) <= max_deg + 1e-12


def test_guard():
    cfg, _cal, limits, env, guard, home6 = _make_guard()
    guard.check_target(home6, home6)
    with pytest.raises(run_real.SafetyFault, match="Non-finite"):
        guard.check_target({**home6, "shoulder_pan": float("nan")}, home6)
    with pytest.raises(run_real.SafetyFault, match="outside limits"):
        guard.check_target({**home6, "shoulder_pan": limits["shoulder_pan"][1] + 0.01}, home6)
    with pytest.raises(run_real.SafetyFault, match="Tracking divergence"):
        guard.check_target({**home6, "shoulder_pan": home6["shoulder_pan"] + guard.max_tracking_err + 0.01}, home6)
    tight_guard = run_real.SafetyGuard(
        env.model, env.ids, limits,
        z_floor=cfg.table.pad_thickness + 0.015, x_max=cfg.delivery.foul_line_x, max_tracking_err=0.35,
    )
    with pytest.raises(run_real.SafetyFault, match="Tracking divergence"):
        tight_guard.check_target({**home6, "shoulder_pan": home6["shoulder_pan"] + 0.36}, home6)
    with pytest.raises(run_real.SafetyFault, match="foul line"):
        run_real.SafetyGuard(env.model, env.ids, limits, z_floor=cfg.table.pad_thickness + 0.015, x_max=0.2).check_target(home6, home6)
    with pytest.raises(run_real.SafetyFault, match="floor limit"):
        run_real.SafetyGuard(env.model, env.ids, limits, z_floor=0.5, x_max=cfg.delivery.foul_line_x).check_target(home6, home6)


def test_ramp_and_quantized_closed_gripper():
    _cfg, cal, limits, _env, guard, home6 = _make_guard()

    class RecordingArm(MockArm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sent_rad: list[dict[str, float]] = []

        def send_action(self, action):
            out = super().send_action(action)
            self.sent_rad.append(hw_to_mjcf(action, cal))
            return out

    arm = RecordingArm(cal, {**home6, "gripper": cal.joints["gripper"].mjcf_min},
                       init_offset_rad=(0.1, -0.1, 0.1, -0.1, 0.0, 0.0), quantize=True)
    runner = run_real.Runner(arm, cal, guard, home6, live=False)
    runner.run_session(lambda r: r.hold_ticks(home6, 5))

    assert arm.bus.disconnect_calls == [True]
    for prev, cur in zip(arm.sent_rad, arm.sent_rad[1:]):
        for j in ALL_JOINTS:
            assert abs(cur[j] - prev[j]) <= 0.025 + 1e-9
    for cmd in arm.sent_rad[1:]:
        assert cmd["wrist_roll"] == pytest.approx(home6["wrist_roll"], abs=0.03)
    assert arm.sent_rad[-1]["gripper"] == pytest.approx(home6["gripper"], abs=1e-12)
    assert runner.q_meas is not None and runner.q_meas["gripper"] >= limits["gripper"][0]


def test_p4_sync_calibration_and_connect_failures():
    _cfg, cal, _limits, _env, guard, home6 = _make_guard()

    arm = MockArm(cal, home6)
    assert arm.bus.goal_pos != arm.bus.present_pos
    r = run_real.Runner(arm, cal, guard, home6, live=False)
    r.connect_and_verify()
    r.shutdown(fault=False)
    assert arm.bus.goal_at_enable == arm.bus.present_pos

    arm_uncal = MockArm(cal, home6)
    arm_uncal.is_calibrated = False
    with pytest.raises(run_real.SafetyFault, match="calibration != file"):
        run_real.Runner(arm_uncal, cal, guard, home6, live=False).run_session(lambda _: None)
    assert arm_uncal.bus.torque_enabled is False and arm_uncal.bus.goal_at_enable is None
    assert arm_uncal.bus.disconnect_calls == [True]

    arm_mis = MockArm(cal, home6)
    arm_mis.calibration["shoulder_pan"].range_min += 5
    with pytest.raises(run_real.SafetyFault, match="fake_aligned_follower.json"):
        run_real.Runner(arm_mis, cal, guard, home6, live=False).run_session(lambda _: None)
    assert arm_mis.bus.disconnect_calls == []

    arm_empty = MockArm(cal, home6)
    arm_empty.calibration = {}
    with pytest.raises(run_real.SafetyFault, match="missing from robot.calibration"):
        run_real.Runner(arm_empty, cal, guard, home6, live=False).run_session(lambda _: None)

    class PartialArm(MockArm):
        def _configure(self):
            raise RuntimeError("write P_Coefficient failed")

    arm_part = PartialArm(cal, home6)
    with pytest.raises(RuntimeError, match="write P_Coefficient failed"):
        run_real.Runner(arm_part, cal, guard, home6, live=False).run_session(lambda _: None)
    assert arm_part.bus.disconnect_calls == [True] and not arm_part.bus.is_connected


def test_premotion_vs_inmotion_faults_and_sigint(tmp_path: Path, monkeypatch):
    cfg, cal, limits, env, guard, home6 = _make_guard()
    orig_sigint = signal.getsignal(signal.SIGINT)

    # Pre-motion mechanical stop slack works; pre-motion FK fault keeps torque OFF.
    stop_off = (0.0, (limits["shoulder_lift"][0] - 0.12) - home6["shoulder_lift"], 0.0, 0.0, 0.0, 0.0)
    arm_stop = MockArm(cal, home6, init_offset_rad=stop_off, quantize=True)
    run_real.Runner(arm_stop, cal, guard, home6, live=False).run_session(lambda r: r.hold_ticks(home6, 3))
    assert arm_stop.bus.disconnect_calls == [True]

    arm_bad_fk = MockArm(cal, home6)
    bad_g = run_real.SafetyGuard(env.model, env.ids, limits, z_floor=0.5, x_max=cfg.delivery.foul_line_x)
    with pytest.raises(run_real.SafetyFault, match="move the arm closer to home by hand"):
        run_real.Runner(arm_bad_fk, cal, bad_g, home6, live=False).run_session(lambda _: None)
    assert arm_bad_fk.bus.disconnect_calls == [True]

    # In-motion read fault refreshes hold, disconnects torque ON, and preserves shadow .npz.
    class FailReadArm(MockArm):
        def __init__(self, fail_on_read: int):
            super().__init__(cal, home6)
            self.fail_on_read, self.reads, self.sent = fail_on_read, 0, []

        def get_observation(self):
            self.reads += 1
            if self.reads == self.fail_on_read:
                raise RuntimeError("serial timeout")
            return super().get_observation()

        def send_action(self, action):
            out = super().send_action(action)
            self.sent.append(dict(action))
            return out

    arm_f = FailReadArm(fail_on_read=25)
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: arm_f)
    f_dir = tmp_path / "shadow_fault"
    with pytest.raises(run_real.SafetyFault, match="get_observation failed"):
        run_real.main(["shadow", "--max-ticks", "40", "--out-dir", str(f_dir)])
    assert arm_f.bus.disconnect_calls == [False]
    assert arm_f.sent[-1] == arm_f.get_observation()
    with np.load(next(f_dir.glob("shadow_*.npz"))) as data:
        assert bool(data["fault"]) is True

    # 3 consecutive overruns inside run_fn trigger torque-ON FAULT.
    t_now = [0.0]

    class SlowArm(MockArm):
        in_run = False

        def send_action(self, action):
            out = super().send_action(action)
            if self.in_run:
                t_now[0] += 0.25
            return out

    arm_late = SlowArm(cal, home6)
    r_late = run_real.Runner(arm_late, cal, guard, home6, live=False, clock=lambda: t_now[0])

    def _run_late(r):
        if r._t_next is not None:
            t_now[0] = r._t_next
        arm_late.in_run = True
        r.hold_ticks(home6, 10)

    with pytest.raises(run_real.SafetyFault, match="overran deadline 3 times"):
        r_late.run_session(_run_late)
    assert arm_late.bus.disconnect_calls == [False]

    # Single real SIGINT exits safely (torque OFF, exit 130); double SIGINT exits torque ON.
    class SigintArm(MockArm):
        def __init__(self, double: bool = False):
            super().__init__(cal, home6, quantize=True)
            self.ticks, self.double, self.runner_ref, self.sent_2nd = 0, double, None, False

        def send_action(self, action):
            self.ticks += 1
            if self.ticks == 18:
                os.kill(os.getpid(), signal.SIGINT)
            elif self.double and self.runner_ref is not None and self.runner_ref.interrupted and not self.sent_2nd:
                self.sent_2nd = True
                os.kill(os.getpid(), signal.SIGINT)
            return super().send_action(action)

    arm_s1 = SigintArm(double=False)
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: arm_s1)
    s_dir = tmp_path / "shadow_sigint"
    assert run_real.main(["shadow", "--max-ticks", "40", "--out-dir", str(s_dir)]) == 130
    assert arm_s1.bus.disconnect_calls == [True] and signal.getsignal(signal.SIGINT) is orig_sigint
    with np.load(next(s_dir.glob("shadow_*.npz"))) as data:
        assert bool(data["fault"]) is False and bool(data["interrupted"]) is True

    arm_s2 = SigintArm(double=True)
    r_s2 = run_real.Runner(arm_s2, cal, guard, home6, live=False)
    arm_s2.runner_ref = r_s2
    with pytest.raises(KeyboardInterrupt):
        r_s2.run_session(lambda r: [r.tick({**home6, "shoulder_pan": 0.1}) for _ in range(10)])
    assert arm_s2.bus.disconnect_calls == [False] and signal.getsignal(signal.SIGINT) is orig_sigint


def test_twin_env_parity_slaving_coast_and_invalid():
    actions = [np.array([0.8, -0.4, 0.6, 0.2], dtype=np.float32),
               np.array([-0.3, 0.7, -0.5, 0.9], dtype=np.float32),
               np.array([0.5, 0.5, -0.2, -0.6], dtype=np.float32)]
    plain = SO101BowlingEnv(dr=False)
    plain.reset(seed=0)
    pt, pq, po, pr, ppd = [], [], [], [], []
    for a in actions:
        o, r, *_ = plain.step(a)
        pt.append(plain._cmd_target.copy()); pq.append(plain.data.qpos[plain.ids.active_qpos_addrs].copy())
        po.append(o["actor"].copy()); pr.append(float(r)); ppd.append(plain._prev_delta.copy())

    idx = [0]
    twin = run_real.TwinEnv(exchange=lambda t: pq[idx[0]] if np.allclose(t, pt[idx[0]], atol=1e-12) else None)
    twin.reset(seed=0)
    for i, a in enumerate(actions):
        idx[0] = i
        o, r, *_ = twin.step(a)
        assert np.allclose(o["actor"], po[i], atol=2e-3)
        assert r == pytest.approx(pr[i], abs=1e-2)
        assert np.allclose(twin._prev_delta, ppd[i], atol=1e-12)

    _cfg, _cal, _lim, _env, guard, home6 = _make_guard()
    q_fixed = plain._active_home + 0.05
    twin_s = run_real.TwinEnv(exchange=lambda _t: q_fixed)
    twin_s.reset(seed=0)
    obs, *_ = twin_s.step(np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32))
    assert np.allclose(twin_s.data.qpos[twin_s.ids.active_qpos_addrs], q_fixed, atol=2e-3)
    assert np.allclose(obs["actor"][:4], q_fixed, atol=2e-3)
    assert np.allclose(obs["actor"][12:15], guard.fk_bounds(run_real.q6_from_active(q_fixed, home6))[2], atol=2e-3)

    # 80 zero steps -> timeout + coast without polling exchange during reset or coast.
    calls = [0]
    twin_to = run_real.TwinEnv(exchange=lambda _t: (calls.__setitem__(0, calls[0] + 1), plain._active_home)[1])
    twin_to.reset(seed=0)
    assert calls[0] == 0
    zero_act = np.zeros(4, dtype=np.float32)
    for _ in range(80):
        _o, _r, term, _tr, info = twin_to.step(zero_act)
    assert term is True and info["end_reason"] == "delivery_timeout" and calls[0] == 80

    # Early INVALID break mid-step still snaps final qpos/obs to q1.
    q_foul = np.array([0.0, 0.6, -0.6, 0.0], dtype=np.float64)
    twin_f = run_real.TwinEnv(exchange=lambda _t: q_foul)
    twin_f.reset(seed=0)
    obs_f, _r, term_f, _tr, _i = twin_f.step(zero_act)
    assert term_f and twin_f.scorer.phase == run_real.DeliveryPhase.INVALID and twin_f._sub < twin_f.substeps
    assert np.allclose(obs_f["actor"][:4], q_foul, atol=1e-5)


def test_tandem_fault_and_sigint_cleanup(tmp_path: Path, monkeypatch):
    _cfg, cal, _lim, _env, _g, home6 = _make_guard()
    ckpt = _make_synthetic_ckpt(tmp_path)
    orig_handler = signal.getsignal(signal.SIGINT)

    class TandemHookArm(MockArm):
        def __init__(self, mode: str):
            super().__init__(cal, home6)
            self.mode, self.ticks = mode, 0

        def send_action(self, action):
            self.ticks += 1
            if self.mode == "sigint" and self.ticks == 18:
                os.kill(os.getpid(), signal.SIGINT)
            return super().send_action(action)

        def get_observation(self):
            if self.mode == "fault" and self.ticks == 18:
                raise RuntimeError("tandem read failure")
            return super().get_observation()

    arm_f = TandemHookArm("fault")
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: arm_f)
    f_dir = tmp_path / "t_fault"
    with pytest.raises(run_real.SafetyFault, match="get_observation failed"):
        run_real.main(["tandem", "--checkpoint", str(ckpt), "--max-ticks", "40", "--out-dir", str(f_dir)])
    assert arm_f.bus.disconnect_calls == [False]
    with np.load(next(f_dir.glob("tandem_*.npz"))) as d:
        assert bool(d["fault"]) is True

    arm_s = TandemHookArm("sigint")
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: arm_s)
    s_dir = tmp_path / "t_sigint"
    assert run_real.main(["tandem", "--checkpoint", str(ckpt), "--max-ticks", "40", "--out-dir", str(s_dir)]) == 130
    assert arm_s.bus.disconnect_calls == [True] and signal.getsignal(signal.SIGINT) is orig_handler
    with np.load(next(s_dir.glob("tandem_*.npz"))) as d:
        assert bool(d["fault"]) is False and bool(d["interrupted"]) is True


def test_checkpoint_validation_and_replay_gate(tmp_path: Path, capsys):
    env = SO101BowlingEnv(dr=False)
    legacy = _make_synthetic_ckpt(tmp_path, name="legacy.pt")
    capsys.readouterr()
    run_real.load_validated_actor(legacy, env)
    assert "omit" in capsys.readouterr().err

    with pytest.raises(ValueError, match="max_action_rad"):
        run_real.load_validated_actor(_make_synthetic_ckpt(tmp_path, max_action_rad=0.25, name="b1.pt"), env)
    with pytest.raises(ValueError, match="action_ema_alpha"):
        run_real.load_validated_actor(_make_synthetic_ckpt(tmp_path, action_ema_alpha=0.8, name="b2.pt"), env)

    good = _make_synthetic_ckpt(tmp_path, max_action_rad=0.15, action_ema_alpha=0.5, name="good.pt")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        run_real.main(["replay", "--checkpoint", str(good), "--out-dir", str(tmp_path / "gate")])
    assert exc.value.code == 2 and "did not score a legal strike" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["shadow", "replay", "tandem"])
def test_dry_run_modes(tmp_path: Path, mode: str):
    out_dir = tmp_path / mode
    argv = [mode, "--max-ticks", "40", "--fake-tau-s", "0.06", "--out-dir", str(out_dir)]
    if mode in ("replay", "tandem"):
        argv.extend(["--checkpoint", str(_make_synthetic_ckpt(tmp_path))])
    if mode == "replay":
        argv.append("--allow-non-strike")
    assert run_real.main(argv) == 0 and "lerobot" not in sys.modules
    files = list(out_dir.glob(f"{mode}_*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as d:
        for k in ("t", "target", "q_real", "send_ms", "read_ms", "loop_ms"):
            assert (len(d[k]) == 40) if mode == "shadow" else (0 < len(d[k]) <= 40)
        extra = {"shadow": ("q_sim",), "replay": ("q_sim", "paddle_sim", "legal_strike", "credited_pins", "truncated"),
                 "tandem": ("obs_actor", "qd", "legal_strike", "credited_pins")}[mode]
        for k in (*extra, "fault", "interrupted"):
            assert k in d
        assert bool(d["fault"]) is False and bool(d["interrupted"]) is False


def test_live_flag_errors(tmp_path: Path, monkeypatch, capsys):
    ckpt = _make_synthetic_ckpt(tmp_path)
    for argv in (
        ["shadow", "--live"], ["replay", "--live", "--checkpoint", str(ckpt)], ["tandem", "--live", "--checkpoint", str(ckpt)],
        ["replay", "--live", "--port", "/dev/null", "--checkpoint", str(ckpt)],
        ["tandem", "--live", "--port", "/dev/null", "--checkpoint", str(ckpt)],
    ):
        with pytest.raises(SystemExit) as exc:
            run_real.main(argv)
        assert exc.value.code == 2

    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **kw: (_ for _ in ()).throw(ImportError("mocked"))
                        if (n == "lerobot" or n.startswith("lerobot.")) else real_import(n, *a, **kw))
    with pytest.raises(SystemExit) as exc:
        run_real.main(["shadow", "--live", "--port", "/dev/null"])
    assert exc.value.code == 2 and "lerobot" in capsys.readouterr().err


def test_real_arm_lag_and_all_algos_tandem(tmp_path: Path, monkeypatch):
    from so101_bowling.algos import DeterministicActor, SquashedActor, TwinQCritic, save_offpolicy_checkpoint

    _cfg, cal, _limits, env, _guard, home6 = _make_guard()

    # Build synthetic checkpoints for ppo, ppo_history (history_len=4), sac, and td3.
    ckpts: dict[str, tuple[Path, int]] = {}
    ckpts["ppo"] = (_make_synthetic_ckpt(tmp_path, max_action_rad=0.15, action_ema_alpha=0.5, name="ppo.pt"), 1)

    hist_len = 4
    hist_path = tmp_path / "ppo_hist.pt"
    m_hist = ActorCritic(37 * hist_len, 4, hidden=32, critic_obs_dim=69)
    opt_hist = torch.optim.Adam(m_hist.parameters(), lr=1e-3)
    save_checkpoint(
        hist_path, m_hist, opt_hist, RunningObsNorm(37 * hist_len), RunningObsNorm(69),
        37 * hist_len, 69, 4,
        {"hidden": 32, "history_len": hist_len, "max_action_rad": 0.15, "action_ema_alpha": 0.5},
        1, (-1.0, 0.0, 0.0),
    )
    payload_h = torch.load(hist_path, map_location="cpu", weights_only=True)
    payload_h["algo"] = "ppo_history"
    payload_h["history_len"] = hist_len
    torch.save(payload_h, hist_path)
    ckpts["ppo_history"] = (hist_path, hist_len)

    critic = TwinQCritic(69, 4, hidden=32)
    c_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    for algo, actor_cls in (("sac", SquashedActor), ("td3", DeterministicActor)):
        ap = tmp_path / f"{algo}.pt"
        act_net = actor_cls(37, 4, hidden=32)
        with torch.no_grad():
            out_layer = act_net.mean if hasattr(act_net, "mean") else act_net.net[-2]
            out_layer.weight.zero_()
            out_layer.bias.zero_()
        a_opt = torch.optim.Adam(act_net.parameters(), lr=1e-3)
        save_offpolicy_checkpoint(
            ap, algo=algo, actor=act_net, critic=critic, actor_opt=a_opt, critic_opt=c_opt,
            actor_norm=RunningObsNorm(37), critic_norm=RunningObsNorm(69),
            actor_obs_dim=37, critic_obs_dim=69, act_dim=4,
            cfg_dict={"hidden": 32, "max_action_rad": 0.15, "action_ema_alpha": 0.5},
            global_step=1, best_score=(-1.0, 0.0, 0.0),
        )
        ckpts[algo] = (ap, 1)

    for algo, (ckpt_path, exp_hist) in ckpts.items():
        _a, mean, _std, meta = run_real.load_validated_actor(ckpt_path, env)
        assert meta["algo"] == algo and int(meta["history_len"]) == exp_hist
        assert mean.shape == (37 * exp_hist,)
        out_dir = tmp_path / f"tandem_{algo}"
        rc = run_real.main(["tandem", "--checkpoint", str(ckpt_path), "--max-ticks", "25", "--out-dir", str(out_dir)])
        assert rc == 0 and "lerobot" not in sys.modules
        with np.load(next(out_dir.glob("tandem_*.npz"))) as d:
            assert bool(d["fault"]) is False
            assert d["obs_actor"].shape[1] == 37 * exp_hist
            assert d["qd"].shape[1] == 4

    class RealLagArm(MockArm):
        """Models measured STS3215 lag: 1-tick deadtime + tau=0.085s + MAX_RELATIVE_TARGET."""

        def __init__(self):
            super().__init__(cal, home6, init_offset_rad=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), quantize=True)
            self._delayed = {j: float(self._hw_pos[j]) for j in ALL_JOINTS}

        def send_action(self, action):
            caps = self.config.max_relative_target
            alpha = 1.0 - np.exp(-0.05 / 0.085)
            obs_now = self._current_obs()
            sent: dict[str, float] = {}
            for j in ALL_JOINTS:
                cur, cap = obs_now[f"{j}.pos"], float(caps[j])
                clipped = cur + max(-cap, min(cap, float(action[f"{j}.pos"]) - cur))
                prev_goal = self._delayed[j]
                self._delayed[j] = clipped
                raw_goal = self._to_raw(j, prev_goal)
                self.bus.goal_pos[j] = raw_goal
                self._raw_float[j] += alpha * (raw_goal - self._raw_float[j])
                raw_now = int(round(self._raw_float[j]))
                self.bus.present_pos[j] = raw_now
                self._hw_pos[j] = self._from_raw(j, raw_now)
                sent[f"{j}.pos"] = clipped
            return sent

    root_ckpts = Path(__file__).resolve().parents[1] / "checkpoints"
    safe_trained = [
        ("ppo", root_ckpts / "colab_v3" / "ppo_2m_v3_fresh_h256_best.pt"),
        ("ppo_history", root_ckpts / "colab_wave2" / "ppo_hist_1m5_hard3_best.pt"),
        ("sac", root_ckpts / "local_wave2" / "sac_tuned_300k_hard3_best.pt"),
        ("td3", root_ckpts / "local_wave2" / "td3_300k_hard3_best.pt"),
    ]
    for label, trained in safe_trained:
        if trained.exists():
            arm_lag = RealLagArm()
            monkeypatch.setattr(run_real, "_make_arm", lambda *a, _arm=arm_lag, **kw: _arm)
            t_dir = tmp_path / f"trained_lag_{label}"
            assert run_real.main(["tandem", "--checkpoint", str(trained), "--out-dir", str(t_dir)]) == 0
            with np.load(next(t_dir.glob("tandem_*.npz"))) as d:
                assert bool(d["fault"]) is False
                assert bool(d["legal_strike"]) is True
                assert int(d["credited_pins"]) == 3

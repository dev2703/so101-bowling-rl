"""Unit and mocked integration tests for the SO-101 real-hardware bridge."""

from __future__ import annotations

import builtins
import importlib.util
import os
from pathlib import Path
import signal
import sys

import numpy as np
import pytest

from so101_bowling import SO101BowlingEnv
from so101_bowling.config import (
    ALL_JOINTS,
    hw_to_mjcf,
    intersect_joint_limits,
    load_calibration,
    load_config,
    mjcf_to_hw,
)

_RUN_REAL_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_real.py"


def _load_run_real():
    spec = importlib.util.spec_from_file_location("run_real", _RUN_REAL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_real"] = mod
    spec.loader.exec_module(mod)
    return mod


run_real = _load_run_real()


def _make_guard():
    cfg = load_config()
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    env = SO101BowlingEnv(cfg=cfg, cal=cal, dr=False)
    guard = run_real.SafetyGuard(
        env.model,
        env.ids,
        limits,
        z_floor=cfg.table.pad_thickness + 0.015,
        x_max=cfg.delivery.foul_line_x,
    )
    return cfg, cal, limits, env, guard, run_real.home_q6(cfg, limits, cal)


def test_hw_roundtrip_and_gripper():
    cfg = load_config()
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    rng = np.random.default_rng(42)

    for _ in range(10):
        q = {j: float(rng.uniform(*limits[j])) for j in ALL_JOINTS}
        signs = {j: float(rng.choice([-1.0, 1.0])) for j in ALL_JOINTS[:5]}
        hw = mjcf_to_hw(q, cal, signs)
        recovered = hw_to_mjcf(hw, cal, signs)
        for j in ALL_JOINTS:
            assert recovered[j] == pytest.approx(q[j], abs=1e-12)

    grp = cal.joints["gripper"]
    base_q = {j: 0.0 for j in ALL_JOINTS}
    assert mjcf_to_hw({**base_q, "gripper": grp.mjcf_min}, cal)["gripper.pos"] == pytest.approx(0.0, abs=1e-9)
    assert mjcf_to_hw({**base_q, "gripper": grp.mjcf_max}, cal)["gripper.pos"] == pytest.approx(100.0, abs=1e-9)

    held_raw_clip = float(np.clip(cfg.robot.home_qpos["gripper"], *limits["gripper"]))
    assert mjcf_to_hw({**base_q, "gripper": held_raw_clip}, cal)["gripper.pos"] == pytest.approx(1.0417, abs=0.02)

    home6 = run_real.home_q6(cfg, limits, cal)
    assert mjcf_to_hw(home6, cal)["gripper.pos"] == pytest.approx(1.177, abs=0.02)

    assert mjcf_to_hw({**base_q, "gripper": grp.mjcf_min - 0.5}, cal)["gripper.pos"] == 0.0
    assert mjcf_to_hw({**base_q, "gripper": grp.mjcf_max + 0.5}, cal)["gripper.pos"] == 100.0

    with pytest.raises(ValueError, match="Gripper"):
        mjcf_to_hw(base_q, cal, {"gripper": -1.0})


def test_hw_limits_inside_calibration():
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    denom = float(cal.counts_per_rev - 1)
    zeros = {j: 0.0 for j in ALL_JOINTS}

    for j in ALL_JOINTS[:5]:
        jc = cal.joints[j]
        assert jc.norm_mode == "degrees"
        max_hw_deg = 0.5 * (jc.range_max - jc.range_min) * 360.0 / denom
        for bound in limits[j]:
            hw = mjcf_to_hw({**zeros, j: bound}, cal)
            assert abs(hw[f"{j}.pos"]) <= max_hw_deg + 1e-12


def test_guard():
    cfg, _cal, limits, env, guard, home6 = _make_guard()
    guard.check_target(home6, home6)

    with pytest.raises(run_real.SafetyFault, match="Non-finite"):
        guard.check_target({**home6, "shoulder_pan": float("nan")}, home6)

    with pytest.raises(run_real.SafetyFault, match="outside limits"):
        guard.check_target({**home6, "shoulder_pan": limits["shoulder_pan"][1] + 0.01}, home6)

    diverged = {**home6, "shoulder_pan": home6["shoulder_pan"] + 0.36}
    with pytest.raises(run_real.SafetyFault, match="Tracking divergence"):
        guard.check_target(diverged, home6)

    bad_x_guard = run_real.SafetyGuard(env.model, env.ids, limits, z_floor=cfg.table.pad_thickness + 0.015, x_max=0.2)
    with pytest.raises(run_real.SafetyFault, match="foul line"):
        bad_x_guard.check_target(home6, home6)

    bad_z_guard = run_real.SafetyGuard(env.model, env.ids, limits, z_floor=0.5, x_max=cfg.delivery.foul_line_x)
    with pytest.raises(run_real.SafetyFault, match="floor limit"):
        bad_z_guard.check_target(home6, home6)


def test_ramp():
    _cfg, cal, _limits, _env, guard, home6 = _make_guard()

    class RecordingFakeArm(run_real.FakeArm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sent_rad: list[dict[str, float]] = []

        def send_action(self, action):
            out = super().send_action(action)
            self.sent_rad.append(hw_to_mjcf(action, cal))
            return out

    arm = RecordingFakeArm(
        cal,
        home6,
        init_offset_rad=(0.1, -0.1, 0.1, -0.1, 0.0, 0.0),
    )
    runner = run_real.Runner(arm, cal, guard, home6, live=False)
    runner.connect_and_verify()
    try:
        runner.ramp_to(home6)
    finally:
        runner.shutdown(fault=False)

    assert len(arm.sent_rad) >= 15
    for prev, cur in zip(arm.sent_rad, arm.sent_rad[1:]):
        for j in ALL_JOINTS:
            assert abs(cur[j] - prev[j]) <= 0.025 + 1e-9
    for j in ALL_JOINTS:
        assert arm.sent_rad[-1][j] == pytest.approx(home6[j], abs=1e-12)
        assert runner.q_meas is not None
        assert runner.q_meas[j] == pytest.approx(home6[j], abs=0.06)
    for cmd in arm.sent_rad:
        assert cmd["wrist_roll"] == pytest.approx(home6["wrist_roll"], abs=1e-12)
        assert cmd["gripper"] == pytest.approx(home6["gripper"], abs=1e-12)


def test_ramp_quantized_from_closed_gripper():
    _cfg, cal, limits, _env, guard, home6 = _make_guard()
    closed_start = {**home6, "gripper": cal.joints["gripper"].mjcf_min}

    class RecordingQuantizedArm(run_real.FakeArm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sent_rad: list[dict[str, float]] = []

        def send_action(self, action):
            out = super().send_action(action)
            self.sent_rad.append(hw_to_mjcf(action, cal))
            return out

    arm = RecordingQuantizedArm(
        cal,
        closed_start,
        init_offset_rad=(0.1, -0.1, 0.1, -0.1, 0.0, 0.0),
        quantize=True,
    )
    runner = run_real.Runner(arm, cal, guard, home6, live=False)
    runner.run_session(lambda r: r.hold_ticks(home6, 5))

    assert arm.bus.disconnect_calls == [True]
    for prev, cur in zip(arm.sent_rad, arm.sent_rad[1:]):
        for j in ALL_JOINTS:
            assert abs(cur[j] - prev[j]) <= 0.025 + 1e-9
    assert runner.q_meas is not None
    assert runner.q_meas["gripper"] >= limits["gripper"][0]


def test_p4_sync_before_torque_enable():
    _cfg, cal, _limits, _env, guard, home6 = _make_guard()
    arm = run_real.FakeArm(cal, home6)
    assert arm.bus.goal_pos != arm.bus.present_pos

    runner = run_real.Runner(arm, cal, guard, home6, live=False)
    runner.connect_and_verify()
    runner.shutdown(fault=False)
    assert arm.bus.goal_at_enable == arm.bus.present_pos

    arm_uncal = run_real.FakeArm(cal, home6)
    arm_uncal.is_calibrated = False
    r_uncal = run_real.Runner(arm_uncal, cal, guard, home6, live=False)
    with pytest.raises(run_real.SafetyFault, match="calibration != file"):
        r_uncal.run_session(lambda r: r.hold_ticks(home6, 1))
    assert arm_uncal.bus.torque_enabled is False
    assert arm_uncal.bus.goal_at_enable is None
    assert arm_uncal.bus.disconnect_calls == [True]


def test_calibration_and_partial_connect():
    _cfg, cal, _limits, _env, guard, home6 = _make_guard()

    arm_mismatch = run_real.FakeArm(cal, home6)
    arm_mismatch.calibration["shoulder_pan"].range_min += 5
    r_mis = run_real.Runner(arm_mismatch, cal, guard, home6, live=False)
    with pytest.raises(run_real.SafetyFault, match="fake_aligned_follower.json"):
        r_mis.run_session(lambda r: None)
    assert arm_mismatch.bus.disconnect_calls == []
    assert arm_mismatch.bus.is_connected is False

    arm_empty = run_real.FakeArm(cal, home6)
    arm_empty.calibration = {}
    r_emp = run_real.Runner(arm_empty, cal, guard, home6, live=False)
    with pytest.raises(run_real.SafetyFault, match="missing from robot.calibration"):
        r_emp.run_session(lambda r: None)
    assert arm_empty.bus.disconnect_calls == []

    class PartialConnectArm(run_real.FakeArm):
        def _configure(self):
            raise RuntimeError("write P_Coefficient failed")

    arm_partial = PartialConnectArm(cal, home6)
    r_part = run_real.Runner(arm_partial, cal, guard, home6, live=False)
    with pytest.raises(RuntimeError, match="write P_Coefficient failed"):
        r_part.run_session(lambda r: None)
    assert arm_partial.bus.disconnect_calls == [True]
    assert arm_partial.bus.is_connected is False


def test_premotion_initial_limits_and_fault():
    cfg, cal, limits, env, guard, home6 = _make_guard()

    # shoulder_lift near mechanical stop (-1.843 rad = 0.118 rad past strict lo) is allowed on connect and ramps home.
    stop_offset = (0.0, (limits["shoulder_lift"][0] - 0.12) - home6["shoulder_lift"], 0.0, 0.0, 0.0, 0.0)
    arm_stop = run_real.FakeArm(cal, home6, init_offset_rad=stop_offset, quantize=True)
    r_stop = run_real.Runner(arm_stop, cal, guard, home6, live=False)
    r_stop.run_session(lambda r: r.hold_ticks(home6, 3))
    assert arm_stop.bus.disconnect_calls == [True]

    # FK violation on connect is pre-motion -> disconnects torque OFF and instructs operator.
    arm_bad_fk = run_real.FakeArm(cal, home6)
    high_floor_guard = run_real.SafetyGuard(env.model, env.ids, limits, z_floor=0.5, x_max=cfg.delivery.foul_line_x)
    r_bad = run_real.Runner(arm_bad_fk, cal, high_floor_guard, home6, live=False)
    with pytest.raises(run_real.SafetyFault, match="move the arm closer to home by hand"):
        r_bad.run_session(lambda r: None)
    assert arm_bad_fk.bus.disconnect_calls == [True]


def test_dry_run_shadow(tmp_path: Path, monkeypatch):
    code = run_real.main(["shadow", "--max-ticks", "40", "--out-dir", str(tmp_path)])
    assert code == 0
    assert "lerobot" not in sys.modules
    files = list(tmp_path.glob("shadow_*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as data:
        for key in ("t", "target", "q_real", "send_ms", "read_ms"):
            assert key in data
            assert len(data[key]) == 40
        assert bool(data["fault"]) is False
        assert bool(data["interrupted"]) is False

    # Quantized shadow interrupted cleanly saves telemetry with fault=False, interrupted=True and torque OFF.
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    home6 = run_real.home_q6(load_config(), limits, cal)
    q_dir = tmp_path / "quant_sigint"

    class SigintQuantArm(run_real.FakeArm):
        def __init__(self):
            super().__init__(cal, home6, quantize=True)
            self.ticks = 0

        def send_action(self, action):
            self.ticks += 1
            if self.ticks == 20:
                os.kill(os.getpid(), signal.SIGINT)
            return super().send_action(action)

    sig_arm = SigintQuantArm()
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: sig_arm)
    code_int = run_real.main(["shadow", "--max-ticks", "40", "--out-dir", str(q_dir)])
    assert code_int == 130
    assert sig_arm.bus.disconnect_calls == [True]
    q_files = list(q_dir.glob("shadow_*.npz"))
    assert len(q_files) == 1
    with np.load(q_files[0]) as data:
        assert bool(data["fault"]) is False
        assert bool(data["interrupted"]) is True


def test_live_flag_errors(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_real.main(["shadow", "--live"])
    assert exc_info.value.code == 2

    real_import = builtins.__import__

    def _no_lerobot(name, *args, **kwargs):
        if name == "lerobot" or name.startswith("lerobot."):
            raise ImportError("mocked missing lerobot")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_lerobot)
    with pytest.raises(SystemExit) as exc_info:
        run_real.main(["shadow", "--live", "--port", "/dev/null"])
    assert exc_info.value.code == 2
    assert "lerobot" in capsys.readouterr().err


def test_fault_paths(tmp_path: Path, monkeypatch):
    _cfg, cal, _limits, _env, guard, home6 = _make_guard()

    # 1. In-motion read exception refreshes hold before torque-ON disconnect.
    class FailInRunArm(run_real.FakeArm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.in_run = False
            self.read_calls_in_run = 0
            self.sent_actions: list[dict[str, float]] = []

        def get_observation(self):
            if self.in_run:
                self.read_calls_in_run += 1
                if self.read_calls_in_run == 5:
                    raise RuntimeError("serial timeout")
            return super().get_observation()

        def send_action(self, action):
            out = super().send_action(action)
            self.sent_actions.append(dict(action))
            return out

    arm_fault = FailInRunArm(cal, home6)
    r_fault = run_real.Runner(arm_fault, cal, guard, home6, live=False)

    def _run_fail(r):
        arm_fault.in_run = True
        r.hold_ticks(home6, 10)

    with pytest.raises(run_real.SafetyFault, match="get_observation failed"):
        r_fault.run_session(_run_fail)
    assert arm_fault.bus.disconnect_calls == [False]
    assert arm_fault.sent_actions[-1] == arm_fault.get_observation()

    # 2. Shadow run telemetry is preserved even on SafetyFault.
    f_dir = tmp_path / "shadow_fault"

    class FailOnRead25Arm(run_real.FakeArm):
        def __init__(self):
            super().__init__(cal, home6)
            self.obs_count = 0

        def get_observation(self):
            self.obs_count += 1
            if self.obs_count == 25:
                raise RuntimeError("boom")
            return super().get_observation()

    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: FailOnRead25Arm())
    with pytest.raises(run_real.SafetyFault):
        run_real.main(["shadow", "--max-ticks", "40", "--out-dir", str(f_dir)])
    f_files = list(f_dir.glob("shadow_*.npz"))
    assert len(f_files) == 1
    with np.load(f_files[0]) as data:
        assert bool(data["fault"]) is True

    # 3. Three consecutive loop overruns inside run_fn trigger torque-ON FAULT.
    t_now = [0.0]

    class SlowSendArm(run_real.FakeArm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.in_run = False

        def send_action(self, action):
            out = super().send_action(action)
            if self.in_run:
                t_now[0] += 0.25
            return out

    arm_late = SlowSendArm(cal, home6)
    r_late = run_real.Runner(arm_late, cal, guard, home6, live=False, clock=lambda: t_now[0])

    def _run_late(r):
        if r._t_next is not None:
            t_now[0] = r._t_next
        arm_late.in_run = True
        r.hold_ticks(home6, 10)

    with pytest.raises(run_real.SafetyFault, match="overran deadline 3 times"):
        r_late.run_session(_run_late)
    assert arm_late.bus.disconnect_calls == [False]


def test_real_sigint():
    _cfg, cal, _limits, _env, guard, home6 = _make_guard()
    orig_handler = signal.getsignal(signal.SIGINT)

    # 1. Real single SIGINT mid-run triggers safe ramp home, torque OFF, and restores handler.
    arm_sig = run_real.FakeArm(cal, home6)
    r_sig = run_real.Runner(arm_sig, cal, guard, home6, live=False)

    def _run_single_sigint(r):
        step_target = {**home6, "shoulder_pan": 0.12}
        for i in range(10):
            if i == 5:
                os.kill(os.getpid(), signal.SIGINT)
            r.tick(step_target)

    r_sig.run_session(_run_single_sigint)
    assert r_sig.interrupted is True
    assert arm_sig.bus.disconnect_calls == [True]
    assert signal.getsignal(signal.SIGINT) is orig_handler
    assert r_sig.q_meas is not None
    for j in ALL_JOINTS:
        assert r_sig.q_meas[j] == pytest.approx(home6[j], abs=0.06)

    # 2. Second SIGINT during safe exit raises KeyboardInterrupt, disconnects torque ON, and restores handler.
    class DoubleSigintArm(run_real.FakeArm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.runner_ref = None
            self.sends_after_sigint = 0

        def send_action(self, action):
            if self.runner_ref is not None and self.runner_ref.interrupted:
                self.sends_after_sigint += 1
                if self.sends_after_sigint == 2:
                    os.kill(os.getpid(), signal.SIGINT)
            return super().send_action(action)

    arm_dbl = DoubleSigintArm(cal, home6)
    r_dbl = run_real.Runner(arm_dbl, cal, guard, home6, live=False)
    arm_dbl.runner_ref = r_dbl

    def _run_double_sigint(r):
        step_target = {**home6, "shoulder_pan": 0.12}
        for i in range(10):
            if i == 5:
                os.kill(os.getpid(), signal.SIGINT)
            r.tick(step_target)

    with pytest.raises(KeyboardInterrupt):
        r_dbl.run_session(_run_double_sigint)
    assert arm_dbl.bus.disconnect_calls == [False]
    assert signal.getsignal(signal.SIGINT) is orig_handler

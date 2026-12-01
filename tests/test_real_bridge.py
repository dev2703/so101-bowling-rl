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
import torch

from so101_bowling import SO101BowlingEnv
from so101_bowling.config import (
    ALL_JOINTS,
    hw_to_mjcf,
    intersect_joint_limits,
    load_calibration,
    load_config,
    mjcf_to_hw,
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


def _make_synthetic_ckpt(
    tmp_path: Path,
    *,
    max_action_rad: float | None = None,
    action_ema_alpha: float | None = None,
    name: str = "ckpt.pt",
) -> Path:
    ckpt_path = tmp_path / name
    model = ActorCritic(37, 4, hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    actor_norm = RunningObsNorm(37)
    critic_norm = RunningObsNorm(69)
    cfg_dict: dict[str, object] = {"hidden": 32}
    if max_action_rad is not None:
        cfg_dict["max_action_rad"] = max_action_rad
    if action_ema_alpha is not None:
        cfg_dict["action_ema_alpha"] = action_ema_alpha
    save_checkpoint(ckpt_path, model, opt, actor_norm, critic_norm, 37, 69, 4, cfg_dict, 1, (-1.0, 0.0, 0.0))
    return ckpt_path


@pytest.mark.parametrize("mode", ["shadow", "replay", "tandem"])
def test_dry_run_modes(tmp_path: Path, mode: str):
    out_dir = tmp_path / mode
    argv = [mode, "--max-ticks", "40", "--fake-tau-s", "0.06", "--out-dir", str(out_dir)]
    if mode in ("replay", "tandem"):
        ckpt = _make_synthetic_ckpt(tmp_path)
        argv.extend(["--checkpoint", str(ckpt)])
    if mode == "replay":
        argv.append("--allow-non-strike")
    code = run_real.main(argv)
    assert code == 0
    assert "lerobot" not in sys.modules
    files = list(out_dir.glob(f"{mode}_*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as data:
        for key in ("t", "target", "q_real", "send_ms", "read_ms", "loop_ms"):
            assert key in data
            if mode == "shadow":
                assert len(data[key]) == 40
            else:
                assert 0 < len(data[key]) <= 40
        if mode == "shadow":
            assert "q_sim" in data and len(data["q_sim"]) == 40
        elif mode == "replay":
            for k in ("q_sim", "paddle_sim", "legal_strike", "credited_pins", "truncated"):
                assert k in data
        else:
            for k in ("obs_actor", "qd", "legal_strike", "credited_pins"):
                assert k in data
        assert bool(data["fault"]) is False
        assert bool(data["interrupted"]) is False


def test_dry_run_shadow_quantized_sigint(tmp_path: Path, monkeypatch):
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


def test_live_flag_errors(tmp_path: Path, monkeypatch, capsys):
    ckpt = _make_synthetic_ckpt(tmp_path)
    for argv in (
        ["shadow", "--live"],
        ["replay", "--live", "--checkpoint", str(ckpt)],
        ["tandem", "--live", "--checkpoint", str(ckpt)],
        ["replay", "--live", "--port", "/dev/null", "--checkpoint", str(ckpt)],
        ["tandem", "--live", "--port", "/dev/null", "--checkpoint", str(ckpt)],
    ):
        with pytest.raises(SystemExit) as exc_info:
            run_real.main(argv)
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


def test_twin_env_parity():
    actions = [
        np.array([0.8, -0.4, 0.6, 0.2], dtype=np.float32),
        np.array([-0.3, 0.7, -0.5, 0.9], dtype=np.float32),
        np.array([0.5, 0.5, -0.2, -0.6], dtype=np.float32),
    ]
    plain = SO101BowlingEnv(dr=False)
    plain.reset(seed=0)
    plain_targets, plain_qpos, plain_obs, plain_rews, plain_prev_deltas = [], [], [], [], []
    for act in actions:
        obs, rew, _term, _trunc, _info = plain.step(act)
        plain_targets.append(plain._cmd_target.copy())
        plain_qpos.append(plain.data.qpos[plain.ids.active_qpos_addrs].copy())
        plain_obs.append(obs["actor"].copy())
        plain_rews.append(float(rew))
        plain_prev_deltas.append(plain._prev_delta.copy())

    step_idx = 0

    def _exchange(target4: np.ndarray) -> np.ndarray:
        assert np.allclose(target4, plain_targets[step_idx], atol=1e-12)
        return plain_qpos[step_idx]

    twin = run_real.TwinEnv(exchange=_exchange)
    twin.reset(seed=0)
    for i, act in enumerate(actions):
        step_idx = i
        obs, rew, _term, _trunc, _info = twin.step(act)
        assert obs["actor"].shape == (37,)
        assert np.allclose(obs["actor"], plain_obs[i], atol=2e-3)
        # Pre-step snapshot paddle sits at linear lerp vs exponential PD (~5.6e-3 shaping diff).
        assert rew == pytest.approx(plain_rews[i], abs=1e-2)
        assert np.allclose(twin._prev_delta, plain_prev_deltas[i], atol=1e-12)


def test_twin_env_slaves_arm():
    _cfg, _cal, _limits, plain, guard, home6 = _make_guard()
    q_fixed = plain._active_home + 0.05
    twin = run_real.TwinEnv(exchange=lambda _t: q_fixed)
    twin.reset(seed=0)
    obs, _rew, _term, _trunc, _info = twin.step(np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32))
    assert np.allclose(twin.data.qpos[twin.ids.active_qpos_addrs], q_fixed, atol=2e-3)
    assert np.allclose(obs["actor"][:4], q_fixed, atol=2e-3)
    _, _, expected_paddle = guard.fk_bounds(run_real.q6_from_active(q_fixed, home6))
    assert np.allclose(obs["actor"][12:15], expected_paddle, atol=2e-3)


def test_twin_env_timeout_coast_and_invalid_break():
    plain = SO101BowlingEnv(dr=False)
    plain.reset(seed=0)
    home4 = plain._active_home.copy()

    # 1. Timeout + full coast: 80 zero-action steps invoke exchange exactly 80 times (never during reset or coast).
    calls = [0]

    def _hold_exchange(_target4: np.ndarray) -> np.ndarray:
        calls[0] += 1
        return home4

    twin_to = run_real.TwinEnv(exchange=_hold_exchange)
    twin_to.reset(seed=0)
    assert calls[0] == 0
    zero_act = np.zeros(4, dtype=np.float32)
    done = False
    info = {}
    for _ in range(80):
        _obs, _rew, term, trunc, info = twin_to.step(zero_act)
        done = bool(term or trunc)
    assert done is True
    assert info["end_reason"] == "delivery_timeout"
    assert calls[0] == 80

    # 2. Early INVALID break mid-step still snaps final qpos/obs to q1.
    q_foul = np.array([0.0, 0.6, -0.6, 0.0], dtype=np.float64)
    foul_calls = [0]

    def _foul_exchange(_target4: np.ndarray) -> np.ndarray:
        foul_calls[0] += 1
        return q_foul

    twin_foul = run_real.TwinEnv(exchange=_foul_exchange)
    twin_foul.reset(seed=0)
    obs, _rew, term, _trunc, _info = twin_foul.step(zero_act)
    assert term is True
    assert twin_foul.scorer.phase == run_real.DeliveryPhase.INVALID
    assert twin_foul._sub < twin_foul.substeps
    assert foul_calls[0] == 1
    assert np.allclose(obs["actor"][:4], q_foul, atol=1e-5)


def test_checkpoint_args_mismatch_and_replay_gate(tmp_path: Path, capsys):
    env = SO101BowlingEnv(dr=False)

    # Legacy train.py checkpoint without max_action_rad / action_ema_alpha warns cleanly instead of failing.
    legacy_ckpt = _make_synthetic_ckpt(tmp_path, name="legacy.pt")
    capsys.readouterr()
    run_real.load_validated_actor(legacy_ckpt, env)
    assert "omit" in capsys.readouterr().err

    bad_action = _make_synthetic_ckpt(tmp_path, max_action_rad=0.25, name="bad_act.pt")
    with pytest.raises(ValueError, match="max_action_rad"):
        run_real.load_validated_actor(bad_action, env)

    bad_alpha = _make_synthetic_ckpt(tmp_path, action_ema_alpha=0.8, name="bad_alpha.pt")
    with pytest.raises(ValueError, match="action_ema_alpha"):
        run_real.load_validated_actor(bad_alpha, env)

    good_ckpt = _make_synthetic_ckpt(tmp_path, max_action_rad=0.15, action_ema_alpha=0.5, name="good.pt")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        run_real.main(["replay", "--checkpoint", str(good_ckpt), "--out-dir", str(tmp_path / "gate")])
    assert exc_info.value.code == 2
    assert "did not score a legal strike" in capsys.readouterr().err


def test_tandem_fault_and_sigint_cleanup(tmp_path: Path, monkeypatch):
    cal = load_calibration()
    limits = intersect_joint_limits(cal)
    home6 = run_real.home_q6(load_config(), limits, cal)
    ckpt = _make_synthetic_ckpt(tmp_path)

    # 1. Read failure inside TwinEnv step leaves torque ON and saves fault=True telemetry.
    class TandemFailArm(run_real.FakeArm):
        def __init__(self):
            super().__init__(cal, home6)
            self.ticks = 0

        def send_action(self, action):
            self.ticks += 1
            return super().send_action(action)

        def get_observation(self):
            if self.ticks == 18:
                raise RuntimeError("tandem read failure")
            return super().get_observation()

    arm_fail = TandemFailArm()
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: arm_fail)
    f_dir = tmp_path / "tandem_fault"
    with pytest.raises(run_real.SafetyFault, match="get_observation failed"):
        run_real.main(["tandem", "--checkpoint", str(ckpt), "--max-ticks", "40", "--out-dir", str(f_dir)])
    assert arm_fail.bus.disconnect_calls == [False]
    f_files = list(f_dir.glob("tandem_*.npz"))
    assert len(f_files) == 1
    with np.load(f_files[0]) as data:
        assert bool(data["fault"]) is True

    # 2. Real SIGINT inside TwinEnv step unwinds, ramps home, disconnects torque OFF, and saves interrupted=True.
    orig_handler = signal.getsignal(signal.SIGINT)

    class TandemSigintArm(run_real.FakeArm):
        def __init__(self):
            super().__init__(cal, home6)
            self.ticks = 0

        def send_action(self, action):
            self.ticks += 1
            if self.ticks == 18:
                os.kill(os.getpid(), signal.SIGINT)
            return super().send_action(action)

    arm_sig = TandemSigintArm()
    monkeypatch.setattr(run_real, "_make_arm", lambda *a, **kw: arm_sig)
    s_dir = tmp_path / "tandem_sigint"
    code = run_real.main(["tandem", "--checkpoint", str(ckpt), "--max-ticks", "40", "--out-dir", str(s_dir)])
    assert code == 130
    assert arm_sig.bus.disconnect_calls == [True]
    assert signal.getsignal(signal.SIGINT) is orig_handler
    s_files = list(s_dir.glob("tandem_*.npz"))
    assert len(s_files) == 1
    with np.load(s_files[0]) as data:
        assert bool(data["fault"]) is False
        assert bool(data["interrupted"]) is True


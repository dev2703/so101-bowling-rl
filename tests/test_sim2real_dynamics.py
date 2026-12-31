"""Sim2real hardware DR, multi-start poses, explicit scene presets, hw_metrics and reward options."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import so101_bowling.env as env_module
from so101_bowling import (
    SCENE_PRESETS,
    START_POSE_PRESETS,
    DeliveryPhase,
    DeliveryScorer,
    SO101BowlingEnv,
    ScorerConfig,
    load_config,
)
from so101_bowling.config import DRConfig, RewardConfig
from so101_bowling.scorer import SubstepSnapshot

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT = REPO_ROOT / "configs" / "workspace.yaml"
HARD_3PIN = REPO_ROOT / "configs" / "workspace_hard_3pin.yaml"
HARD_6PIN = REPO_ROOT / "configs" / "workspace_hard_6pin.yaml"
SIM2REAL_3PIN = REPO_ROOT / "configs" / "workspace_sim2real_3pin.yaml"
SIM2REAL_6PIN = REPO_ROOT / "configs" / "workspace_sim2real_6pin.yaml"

ELBOW = 2
HW_KEYS = {
    "peak_tracking_err_rad", "rms_tracking_err_rad", "backlash_deadband_ticks", "backlash_lost_motion_rad",
    "stiction_stall_ticks", "max_elbow_sag_rad", "action_saturation_rate", "start_pose", "preset", "active_pins",
    "servo_tau_s", "action_delay_steps", "mean_frictionloss", "mean_backlash_rad",
}


def _with_dr(cfg, **kw):
    return replace(cfg, dr=replace(cfg.dr, **kw))


def _with_reward(cfg, **kw):
    return replace(cfg, reward=replace(cfg.reward, **kw))


def _hw_env(path: Path = DEFAULT, **kw) -> SO101BowlingEnv:
    """DR env with only the requested hardware knobs: no action delay, no joint read noise."""
    base = dict(action_delay_steps_range=(0, 0), joint_qpos_noise_std=0.0)
    return SO101BowlingEnv(_with_dr(load_config(path), **{**base, **kw}), dr=True)


def _act(*a: float) -> np.ndarray:
    return np.array(a, dtype=np.float32)


def _q(env: SO101BowlingEnv) -> np.ndarray:
    return env.data.qpos[env.ids.active_qpos_addrs].copy()


def _ctrl(env: SO101BowlingEnv) -> np.ndarray:
    return env.data.ctrl[env.ids.active_actuator_ids].copy()


def _run_to_end(env: SO101BowlingEnv, action: np.ndarray) -> tuple[list[float], dict]:
    rewards = []
    while True:
        _, r, done, trunc, info = env.step(action)
        rewards.append(float(r))
        if done or trunc:
            return rewards, info


def _arm_clearances(env: SO101BowlingEnv) -> tuple[float, float, float]:
    """(lowest swing-link AABB z, swing-link to table distance, arm to ball distance) at the current qpos."""
    m, d = env.model, env.data
    mujoco.mj_kinematics(m, d)
    g = env._swing_geoms
    zrow = d.geom_xmat[g, 6:9]
    low = d.geom_xpos[g, 2] + (zrow * env._swing_aabb_c).sum(1) - (np.abs(zrow) * env._swing_aabb_h).sum(1)
    table = min(
        mujoco.mj_geomDistance(m, d, int(a), int(b), 1.0, None) for a in g for b in env.ids.table_geom_ids
    )
    ball = min(mujoco.mj_geomDistance(m, d, int(a), env.ids.ball_geom_id, 1.0, None) for a in env._arm_geoms)
    return float(low.min()), float(table), float(ball)


# ---------------------------------------------------------------- 1. backwards compatibility


@pytest.mark.parametrize(
    ("path", "version", "actor", "critic"),
    [(DEFAULT, 3, 37, 69), (HARD_3PIN, 3, 37, 69), (HARD_6PIN, 4, 53, 132)],
)
def test_legacy_configs_keep_obs_dims_and_inert_new_knobs(path: Path, version: int, actor: int, critic: int) -> None:
    cfg = load_config(path)
    for dr in (True, False):
        env = SO101BowlingEnv(cfg, dr=dr)
        assert env.obs_layout_version == version
        assert env.observation_space["actor"].shape == (actor,)
        assert env.observation_space["critic"].shape == (critic,)
        for seed in range(3):
            obs, _ = env.reset(seed=seed)
            assert obs["actor"].shape == (actor,) and obs["critic"].shape == (critic,)
            # No start-pose presets/noise: the arm starts exactly at home.
            assert env._start_pose_name == "nominal"
            assert np.array_equal(env._cmd_target, env._active_home)
            # No range/sag knobs: lash is the legacy scalar (only under DR) and the elbow never droops.
            expect_b = cfg.dr.joint_backlash_rad if dr else 0.0
            assert np.array_equal(env._backlash_b, np.full(4, expect_b))
            assert env._elbow_sag == 0.0
            # Scorer keeps the single centroid aim ray.
            assert len(env.scorer._aim_dirs) == 1 and env.scorer._aim_dirs[0] is env.scorer.u_aim
    legacy_stage = cfg.dr.max_relative_target_rad > 0.0 or cfg.dr.joint_backlash_rad > 0.0
    assert SO101BowlingEnv(cfg)._has_servo_stage == legacy_stage


def test_new_config_defaults_are_noops() -> None:
    dr, rew = DRConfig(), RewardConfig()
    assert dr.joint_backlash_range_rad == (0.0, 0.0) and dr.elbow_sag_range_rad == (0.0, 0.0)
    assert dr.start_pose_presets == () and dr.init_qpos_noise_std == 0.0
    assert rew.use_nearest_pin_approach is False and rew.normalize_pin_reward is False
    assert rew.w_tracking_err == 0.0
    sc = ScorerConfig()
    assert sc.use_nearest_pin_approach is False and sc.normalize_pin_reward is False
    for path in (DEFAULT, HARD_3PIN, HARD_6PIN):
        cfg = load_config(path)
        assert cfg.dr.joint_backlash_range_rad == (0.0, 0.0) and cfg.dr.elbow_sag_range_rad == (0.0, 0.0)
        assert cfg.dr.start_pose_presets == () and cfg.dr.init_qpos_noise_std == 0.0
        assert cfg.reward == RewardConfig() or (
            not cfg.reward.use_nearest_pin_approach
            and not cfg.reward.normalize_pin_reward
            and cfg.reward.w_tracking_err == 0.0
        )


@pytest.mark.parametrize("path", [DEFAULT, HARD_3PIN, HARD_6PIN])
def test_legacy_configs_reset_and_step_deterministically(path: Path) -> None:
    cfg = load_config(path)
    a, b = SO101BowlingEnv(cfg), SO101BowlingEnv(cfg)
    rng = np.random.default_rng(0)
    actions = rng.uniform(-0.5, 0.5, size=(12, 4)).astype(np.float32)
    for seed in (0, 9):
        oa, ob = a.reset(seed=seed)[0], b.reset(seed=seed)[0]
        for act in actions:
            assert all(np.array_equal(oa[k], ob[k]) for k in ("actor", "critic"))
            oa, ra, da, ta, ia = a.step(act)
            ob, rb, db, tb, ib = b.step(act)
            assert ra == rb and da == db and ta == tb
            if da:
                assert ia["hw_metrics"] == ib["hw_metrics"]
                break


# ---------------------------------------------------------------- 2. explicit scene presets


@pytest.mark.parametrize("path", [HARD_6PIN, SIM2REAL_6PIN])
@pytest.mark.parametrize("dr", [True, False])
def test_reset_preset_option_is_honored_with_and_without_dr(path: Path, dr: bool) -> None:
    env = SO101BowlingEnv(load_config(path), dr=dr)
    for seed in range(10):
        env.reset(seed=seed, options={"preset": "split_2"})
        assert env._scene_preset == "split_2", seed
        assert int(env._pin_active.sum()) == 2 and env.scorer.n_active == 2, seed
        y = env.data.xpos[env.ids.pin_body_ids][env._pin_active, 1]
        assert y.min() < 0.0 < y.max(), seed  # one pin on each side of the gap
        _, info = _run_to_end(env, _act(0, 0, 0, 0))
        assert info["hw_metrics"]["preset"] == "split_2" and info["hw_metrics"]["active_pins"] == 2
    env.reset(seed=0, options={"preset": "triangle_6"})
    assert env._scene_preset == "triangle_6" and env.scorer.n_active == 6


@pytest.mark.parametrize("path", [DEFAULT, HARD_3PIN, SIM2REAL_3PIN])
def test_v3_configs_accept_full_presets_and_reject_pin_dropping_ones(path: Path) -> None:
    for dr in (True, False):
        env = SO101BowlingEnv(load_config(path), dr=dr)
        env.reset(seed=3, options={"preset": "triangle_3"})
        assert env._scene_preset == "triangle_3" and env.scorer.n_active == 3
        with pytest.raises(ValueError, match="v4"):
            env.reset(seed=3, options={"preset": "split_2"})
        with pytest.raises(ValueError, match="Unknown scene preset"):
            env.reset(seed=3, options={"preset": "zigzag"})


@pytest.mark.parametrize("dr", [True, False])
def test_unknown_preset_raises_on_v4(dr: bool) -> None:
    env = SO101BowlingEnv(load_config(HARD_6PIN), dr=dr)
    with pytest.raises(ValueError, match="Unknown scene preset"):
        env.reset(seed=0, options={"preset": "zigzag"})
    # The failed reset leaves the env usable.
    env.reset(seed=0, options={"preset": "diamond_4"})
    assert env.scorer.n_active == 4


# ---------------------------------------------------------------- 3. start poses


def _assert_start_pose_safe(env: SO101BowlingEnv, tag: object) -> None:
    pad = float(env.cfg.table.pad_thickness)
    q = _q(env)
    # Targets clip exactly at the limits; the settled joint may press ~1e-5 rad into the soft limit.
    assert np.all(q >= env.q_min - 1e-3) and np.all(q <= env.q_max + 1e-3), tag
    assert np.all(env._cmd_target >= env.q_min) and np.all(env._cmd_target <= env.q_max), tag
    low, table, ball = _arm_clearances(env)
    # 20 settling substeps may sag the arm a fraction of a mm below the kinematic check.
    assert low >= pad + 0.02 - 1e-3, (tag, low)
    assert table >= 0.02 - 1e-3, (tag, table)
    assert ball >= 0.01 - 1e-3, (tag, ball)
    snap = env._last_snapshot
    assert not (snap.arm_pin_contact or snap.table_slam or snap.other_arm_ball_contact or snap.pusher_ball_contact)


@pytest.mark.parametrize("path", [SIM2REAL_3PIN, SIM2REAL_6PIN])
def test_every_start_pose_preset_is_distinct_and_clear_without_dr(path: Path) -> None:
    env = SO101BowlingEnv(load_config(path), dr=False)
    starts = {}
    for name, offset in START_POSE_PRESETS.items():
        env.reset(seed=1, options={"start_pose": name})
        assert env._start_pose_name == name
        # No noise without DR: the exact preset offset from home.
        np.testing.assert_allclose(env._cmd_target, env._active_home + np.asarray(offset), atol=1e-12)
        _assert_start_pose_safe(env, name)
        starts[name] = env._cmd_target.copy()
    assert len({tuple(v) for v in starts.values()}) == len(START_POSE_PRESETS)
    # dr=False ignores the configured random presets and noise.
    for seed in range(3):
        env.reset(seed=seed)
        assert env._start_pose_name == "nominal" and np.array_equal(env._cmd_target, env._active_home)


@pytest.mark.parametrize("path", [SIM2REAL_3PIN, SIM2REAL_6PIN])
def test_random_start_poses_under_dr_are_seeded_safe_and_varied(path: Path) -> None:
    cfg = load_config(path)
    assert set(cfg.dr.start_pose_presets) == set(START_POSE_PRESETS) and cfg.dr.init_qpos_noise_std > 0.0
    a, b = SO101BowlingEnv(cfg), SO101BowlingEnv(cfg)
    names, starts = set(), []
    home = a._active_home
    for seed in range(24):
        oa, ob = a.reset(seed=seed)[0], b.reset(seed=seed)[0]
        assert a._start_pose_name == b._start_pose_name
        assert np.array_equal(a._cmd_target, b._cmd_target)
        assert all(np.array_equal(oa[k], ob[k]) for k in ("actor", "critic"))
        _assert_start_pose_safe(a, seed)
        names.add(a._start_pose_name)
        starts.append(a._cmd_target.copy())
        # The pose is the preset plus noise, possibly shrunk halfway to home, or home itself.
        if a._start_pose_name == "nominal" and np.array_equal(a._cmd_target, home):
            continue
        off = a._cmd_target - home
        base = np.asarray(START_POSE_PRESETS[a._start_pose_name])
        noise = np.minimum(np.abs(off - base), np.abs(2.0 * off - base))
        assert np.all(noise <= 5.0 * cfg.dr.init_qpos_noise_std), (seed, off)
    assert len(names) >= 4
    assert len({tuple(s) for s in starts}) == len(starts)  # noise makes every start unique
    a.reset(seed=5)
    first = a._cmd_target.copy()
    a.reset(seed=6)
    a.reset(seed=5)
    assert np.array_equal(a._cmd_target, first)


@pytest.mark.parametrize("dr", [True, False])
def test_start_pose_option_overrides_random_pick(dr: bool) -> None:
    env = SO101BowlingEnv(load_config(SIM2REAL_3PIN), dr=dr)
    for seed in range(4):
        env.reset(seed=seed, options={"start_pose": "pan_left"})
        assert env._start_pose_name == "pan_left"
        pan = env._cmd_target[0] - env._active_home[0]
        if dr:
            assert pan == pytest.approx(0.20, abs=5.0 * env.cfg.dr.init_qpos_noise_std)
        else:
            assert pan == pytest.approx(0.20)


@pytest.mark.parametrize("dr", [True, False])
def test_unknown_start_pose_raises(dr: bool) -> None:
    env = SO101BowlingEnv(load_config(SIM2REAL_3PIN), dr=dr)
    with pytest.raises(ValueError, match="Unknown start pose"):
        env.reset(seed=0, options={"start_pose": "handstand"})
    with pytest.raises(ValueError, match="start_pose_presets"):
        SO101BowlingEnv(_with_dr(load_config(SIM2REAL_3PIN), start_pose_presets=("nominal", "handstand")))
    with pytest.raises(ValueError, match="init_qpos_noise_std"):
        SO101BowlingEnv(_with_dr(load_config(SIM2REAL_3PIN), init_qpos_noise_std=-0.1))


def test_start_pose_clearance_fallback_shrinks_toward_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(env_module.START_POSE_PRESETS, "elbow_dive", (0.0, 0.0, 0.4, 0.0))
    monkeypatch.setitem(env_module.START_POSE_PRESETS, "face_plant", (0.0, 0.5, 0.5, 0.0))
    env = SO101BowlingEnv(load_config(SIM2REAL_3PIN), dr=False)
    home = env._active_home

    # The full elbow dive hits the pad; half of it is clear, so the pose shrinks halfway and keeps its name.
    env.reset(seed=0)
    assert not env._start_pose_clear(home + np.array((0.0, 0.0, 0.4, 0.0)))
    env.reset(seed=0, options={"start_pose": "elbow_dive"})
    assert env._start_pose_name == "elbow_dive"
    np.testing.assert_allclose(env._cmd_target, home + np.array((0.0, 0.0, 0.2, 0.0)), atol=1e-12)
    _assert_start_pose_safe(env, "elbow_dive")

    # Neither the full nor the half face plant is clear: the arm falls back to home.
    env.reset(seed=0, options={"start_pose": "face_plant"})
    assert env._start_pose_name == "nominal"
    assert np.array_equal(env._cmd_target, home)
    _assert_start_pose_safe(env, "face_plant")


# ---------------------------------------------------------------- 4. backlash


def test_backlash_range_overrides_scalar_and_is_seeded_per_joint() -> None:
    lo, hi = 0.005, 0.03
    env = _hw_env(joint_backlash_rad=0.004, joint_backlash_range_rad=(lo, hi))
    twin = _hw_env(joint_backlash_rad=0.004, joint_backlash_range_rad=(lo, hi))
    seen = []
    for seed in range(4):
        env.reset(seed=seed)
        twin.reset(seed=seed)
        b = env._backlash_b.copy()
        assert np.array_equal(b, twin._backlash_b)
        assert b.shape == (4,) and np.all((b >= lo) & (b <= hi)) and not np.any(b == 0.004)
        assert len(set(b)) == 4
        seen.append(b)
        _, info = _run_to_end(env, _act(0, 0, 0, 0))
        assert info["hw_metrics"]["mean_backlash_rad"] == pytest.approx(b.mean())
    assert len({tuple(b) for b in seen}) == 4

    scalar = _hw_env(joint_backlash_rad=0.004)
    scalar.reset(seed=0)
    assert np.array_equal(scalar._backlash_b, np.full(4, 0.004))
    assert scalar._has_servo_stage


def test_backlash_deadband_holds_output_through_reversals() -> None:
    lash = 0.02
    # The tiny scalar lash would let the output follow these moves; the range override must hold it.
    env = _hw_env(joint_backlash_rad=0.001, joint_backlash_range_rad=(lash, lash))
    env.reset(seed=0)
    assert np.array_equal(env._backlash_b, np.full(4, lash))
    home = env._cmd_target.copy()

    # Alternating small commands around home stay inside the lash: the servo goal never moves.
    cmds = []
    for a in (0.2, -0.4, 0.4, -0.4, 0.4):
        env.step(_act(a, 0, 0, 0))
        cmds.append(env._cmd_target[0])
        assert abs(env._cmd_target[0] - home[0]) < lash
        np.testing.assert_array_equal(_ctrl(env), home)
    assert max(cmds) > home[0] and min(cmds) < home[0]

    # Drag the output forward, let the command settle, then reverse by less than the full lash.
    for _ in range(3):
        env.step(_act(1, 0, 0, 0))
    for _ in range(10):
        env.step(_act(0, 0, 0, 0))
    held = _ctrl(env)
    assert held[0] == pytest.approx(env._cmd_target[0] - lash)
    peak = env._cmd_target[0]
    for _ in range(8):
        env.step(_act(-0.2, 0, 0, 0) if _ == 0 else _act(0, 0, 0, 0))
        np.testing.assert_array_equal(_ctrl(env), held)
    assert peak - env._cmd_target[0] > lash  # a real reversal, swallowed by the deadband

    _, info = _run_to_end(env, _act(0, 0, 0, 0))
    hw = info["hw_metrics"]
    assert hw["backlash_deadband_ticks"] > 0
    assert hw["backlash_lost_motion_rad"] > 0.0
    assert hw["mean_backlash_rad"] == pytest.approx(lash)

    # The scalar lash alone (0.001) follows the same small moves.
    small = _hw_env(joint_backlash_rad=0.001)
    small.reset(seed=0)
    small.step(_act(0.2, 0, 0, 0))
    assert _ctrl(small)[0] != home[0]


def test_backlash_metrics_are_zero_without_lash() -> None:
    env = _hw_env()
    env.reset(seed=0)
    for a in (0.5, -0.5, 0.5, -0.5):
        env.step(_act(a, a, -a, a))
    hw = env._hw_metrics()
    assert hw["backlash_deadband_ticks"] == 0 and hw["backlash_lost_motion_rad"] == 0.0
    assert hw["mean_backlash_rad"] == 0.0 and hw["max_elbow_sag_rad"] == 0.0


# ---------------------------------------------------------------- 5. stiction


def _count_stalls(env: SO101BowlingEnv, actions) -> int:
    ticks = 0
    for a in actions:
        q_prev = _q(env)
        _, _, done, _, _ = env.step(a)
        assert not done
        q = _q(env)
        ctrl_err = _ctrl(env) - q  # no delay, lag or servo stage: ctrl is the commanded target
        ticks += bool(np.any((np.abs(ctrl_err) > 0.02) & (np.abs(q - q_prev) < 0.002)))
    return ticks


def test_stiction_stall_ticks_track_frictionloss_resisting_small_offsets() -> None:
    actions = [_act(0.3, 0, 0, 0)] * 2 + [_act(0, 0, 0, 0)] * 10
    weak = dict(joint_forcerange_scale=(0.3, 0.3))
    free = _hw_env(joint_frictionloss_scale=(1.0, 1.0), **weak)
    stuck = _hw_env(joint_frictionloss_scale=(50.0, 50.0), **weak)
    free.reset(seed=0)
    stuck.reset(seed=0)
    assert stuck._hw_metrics()["mean_frictionloss"] == pytest.approx(50.0 * free._hw_metrics()["mean_frictionloss"])

    free_ticks = _count_stalls(free, actions)
    stuck_ticks = _count_stalls(stuck, actions)
    assert free_ticks == free._hw_metrics()["stiction_stall_ticks"] == 0
    assert stuck_ticks == stuck._hw_metrics()["stiction_stall_ticks"] > 0
    # The pan joint stays short of a small (~0.05 rad) command instead of tracking it.
    err = stuck._cmd_target - _q(stuck)
    assert 0.02 < err[0] < 0.1
    assert abs((free._cmd_target - _q(free))[0]) < 0.005

    _, info = _run_to_end(stuck, _act(0, 0, 0, 0))
    assert info["hw_metrics"]["stiction_stall_ticks"] >= stuck_ticks
    assert info["hw_metrics"]["mean_frictionloss"] == pytest.approx(
        float(stuck.model.dof_frictionloss[stuck.ids.active_qvel_addrs].mean())
    )


def test_stiction_stall_is_detected_per_joint_while_another_joint_moves() -> None:
    env = _hw_env(joint_forcerange_scale=(0.3, 0.3))
    env.reset(seed=0)
    # Only the pan joint sticks; the elbow stays free to move.
    env.model.dof_frictionloss[env.ids.active_qvel_addrs[0]] *= 50.0
    new_ticks = old_ticks = masked = 0
    for a in [_act(0.3, 0, -0.5, 0)] * 2 + [_act(0, 0, -0.5, 0)] * 6:
        q_prev = _q(env)
        _, _, done, _, _ = env.step(a)
        assert not done
        q = _q(env)
        ctrl_err, moved = _ctrl(env) - q, np.abs(q - q_prev)
        new_ticks += bool(np.any((np.abs(ctrl_err) > 0.02) & (moved < 0.002)))
        old_ticks += bool(np.abs(ctrl_err).max() > 0.02 and moved.max() < 0.002)
        masked += bool(abs(ctrl_err[0]) > 0.02 and moved[0] < 0.002 and moved[ELBOW] > 0.002)
    # A stalled pan is counted even on ticks where the elbow is visibly moving.
    assert masked > 0
    assert old_ticks < new_ticks == env._hw_metrics()["stiction_stall_ticks"]


# ---------------------------------------------------------------- 6. elbow sag


def test_elbow_sag_stalls_lifting_targets_but_tracks_lowering() -> None:
    sag = 0.05
    env, twin = _hw_env(elbow_sag_range_rad=(sag, sag)), _hw_env()
    env.reset(seed=0)
    twin.reset(seed=0)
    assert env._elbow_sag == sag and env._has_servo_stage and twin._elbow_sag == 0.0

    # Lifting the elbow (target below the current angle): the applied goal stops short by the droop.
    for a in [-1.0] * 3 + [0.0] * 8:
        q_pre = _q(env)
        env.step(_act(0, 0, a, 0))
        twin.step(_act(0, 0, a, 0))
        cmd = env._cmd_target
        assert cmd[ELBOW] < q_pre[ELBOW]
        assert _ctrl(env)[ELBOW] == pytest.approx(min(env.q_max[ELBOW], cmd[ELBOW] + sag), abs=1e-12)
        np.testing.assert_array_equal(np.delete(_ctrl(env), ELBOW), np.delete(cmd, ELBOW))
        np.testing.assert_array_equal(_ctrl(twin), twin._cmd_target)
    assert (env._cmd_target - _q(env))[ELBOW] == pytest.approx(-sag, abs=0.01)
    assert abs((twin._cmd_target - _q(twin))[ELBOW]) < 0.005
    assert env._hw_metrics()["max_elbow_sag_rad"] == pytest.approx(sag)

    # Overshoot past the droop line (cmd < q < cmd + sag): the goal pulls back to cmd + sag, not latched at q.
    _nudge_elbow(env, env._cmd_target[ELBOW] + 0.5 * sag)
    q_nudged = _q(env)[ELBOW]
    env.step(_act(0, 0, 0, 0))
    cmd = env._cmd_target
    assert cmd[ELBOW] < q_nudged < cmd[ELBOW] + sag < env.q_max[ELBOW]
    assert _ctrl(env)[ELBOW] == pytest.approx(cmd[ELBOW] + sag, abs=1e-12)
    assert _ctrl(env)[ELBOW] - q_nudged > 0.4 * sag

    # Lowering the elbow (target above the current angle) tracks the command exactly.
    env.reset(seed=0)
    for _ in range(4):
        q_pre = _q(env)
        env.step(_act(0, 0, 0.5, 0))
        assert env._cmd_target[ELBOW] > q_pre[ELBOW]
        np.testing.assert_array_equal(_ctrl(env), env._cmd_target)
    assert env._hw_metrics()["max_elbow_sag_rad"] == 0.0

    env.reset(seed=0)
    for _ in range(3):
        env.step(_act(0, 0, -1, 0))
    _, info = _run_to_end(env, _act(0, 0, 0, 0))
    assert 0.0 < info["hw_metrics"]["max_elbow_sag_rad"] <= sag + 1e-12


def _nudge_elbow(env: SO101BowlingEnv, angle: float) -> None:
    """Teleport the elbow to ``angle`` at rest (simulates an overshoot past the droop line)."""
    env.data.qpos[env.ids.active_qpos_addrs[ELBOW]] = angle
    env.data.qvel[env.ids.active_qvel_addrs[ELBOW]] = 0.0
    mujoco.mj_forward(env.model, env.data)


def test_elbow_sag_applies_after_backlash_without_corrupting_lash_state() -> None:
    lash, sag = 0.02, 0.05
    env = _hw_env(joint_backlash_range_rad=(lash, lash), elbow_sag_range_rad=(sag, sag))
    env.reset(seed=0)
    assert np.array_equal(env._backlash_b, np.full(4, lash)) and env._elbow_sag == sag

    def step_and_check(a: np.ndarray) -> bool:
        prev_out, q_pre = env._backlash_out.copy(), _q(env)
        env.step(a)
        cmd = env._cmd_target
        gap = cmd - prev_out
        out = np.where(np.abs(gap) > lash, cmd - lash * np.sign(gap), prev_out)
        # The lash output is the pre-sag value: sag never leaks into the deadband state.
        np.testing.assert_allclose(env._backlash_out, out, atol=1e-12)
        ctrl = _ctrl(env)
        np.testing.assert_array_equal(np.delete(ctrl, ELBOW), np.delete(env._backlash_out, ELBOW))
        if out[ELBOW] < q_pre[ELBOW]:
            assert ctrl[ELBOW] == pytest.approx(min(env.q_max[ELBOW], out[ELBOW] + sag), abs=1e-12)
            assert ctrl[ELBOW] != env._backlash_out[ELBOW]
            return True
        assert ctrl[ELBOW] == env._backlash_out[ELBOW]
        return False

    sagged = sum(step_and_check(_act(0, 0, a, 0)) for a in [-1.0] * 3 + [0.0] * 8)
    assert sagged > 0
    assert env._backlash_out[ELBOW] == pytest.approx(env._cmd_target[ELBOW] + lash, abs=1e-12)

    # Overshoot past the droop line of the lash output: the goal pulls back to out + sag.
    out = env._backlash_out[ELBOW]
    _nudge_elbow(env, out + 0.5 * sag)
    q_nudged = _q(env)[ELBOW]
    assert step_and_check(_act(0, 0, 0, 0))
    out = env._backlash_out[ELBOW]
    assert out < q_nudged < out + sag < env.q_max[ELBOW]
    assert _ctrl(env)[ELBOW] == pytest.approx(out + sag, abs=1e-12)
    assert _ctrl(env)[ELBOW] - q_nudged > 0.4 * sag


def test_elbow_sag_range_is_sampled_per_episode() -> None:
    env = _hw_env(elbow_sag_range_rad=(0.01, 0.06))
    sags = []
    for seed in range(6):
        env.reset(seed=seed)
        assert 0.01 <= env._elbow_sag <= 0.06
        sags.append(env._elbow_sag)
    assert len(set(sags)) == 6
    env.reset(seed=2)
    assert env._elbow_sag == sags[2]


# ---------------------------------------------------------------- 7. hw_metrics


def test_hw_metrics_tracking_error_is_measured_against_cmd_target() -> None:
    env = _hw_env(action_delay_steps_range=(2, 2))
    env.reset(seed=0)
    assert env._action_delay == 2
    sq_cmd = sq_ctrl = peak = 0.0
    n = 10
    for _ in range(n):
        _, _, done, _, _ = env.step(_act(0.6, 0.3, -0.3, 0.4))
        assert not done
        q = _q(env)
        e_cmd, e_ctrl = env._cmd_target - q, _ctrl(env) - q
        sq_cmd += float(e_cmd @ e_cmd)
        sq_ctrl += float(e_ctrl @ e_ctrl)
        peak = max(peak, float(np.abs(e_cmd).max()))
    hw = env._hw_metrics()
    rms_cmd, rms_ctrl = math.sqrt(sq_cmd / (4 * n)), math.sqrt(sq_ctrl / (4 * n))
    assert hw["rms_tracking_err_rad"] == pytest.approx(rms_cmd, rel=1e-9)
    assert hw["peak_tracking_err_rad"] == pytest.approx(peak, rel=1e-9)
    assert abs(rms_cmd - rms_ctrl) > 0.01 * rms_cmd  # the delay makes the two references differ
    assert hw["action_delay_steps"] == 2


def test_hw_metrics_saturation_rate_and_completeness() -> None:
    env = SO101BowlingEnv(load_config(SIM2REAL_6PIN))
    env.reset(seed=4)
    rewards, info = _run_to_end(env, _act(1, -1, 0, 0.5))
    hw = info["hw_metrics"]
    assert set(hw) == HW_KEYS
    assert hw["action_saturation_rate"] == pytest.approx(0.5)
    assert all(np.isfinite(rewards))
    for key, value in hw.items():
        if key not in ("start_pose", "preset"):
            assert np.isfinite(value), key
    assert hw["start_pose"] in START_POSE_PRESETS and hw["start_pose"] == env._start_pose_name
    assert hw["preset"] in SCENE_PRESETS and hw["preset"] == env._scene_preset
    assert hw["active_pins"] == env.scorer.n_active == info["active_pins"]
    lo, hi = env.cfg.dr.servo_tau_range_s
    assert lo <= hw["servo_tau_s"] <= hi and hw["servo_tau_s"] == float(env._dr_extra[16])
    lo, hi = env.cfg.dr.action_delay_steps_range
    assert lo <= hw["action_delay_steps"] <= hi and hw["action_delay_steps"] == env._action_delay
    assert hw["mean_frictionloss"] == pytest.approx(
        float(env.model.dof_frictionloss[env.ids.active_qvel_addrs].mean())
    )
    assert hw["mean_backlash_rad"] == pytest.approx(float(env._backlash_b.mean()))
    lo, hi = env.cfg.dr.joint_backlash_range_rad
    assert lo <= hw["mean_backlash_rad"] <= hi
    assert hw["peak_tracking_err_rad"] >= hw["rms_tracking_err_rad"] > 0.0
    assert isinstance(hw["backlash_deadband_ticks"], int) and isinstance(hw["stiction_stall_ticks"], int)

    # Metrics reset every episode.
    env.reset(seed=4)
    _, info = _run_to_end(env, _act(0, 0, 0, 0))
    assert info["hw_metrics"]["action_saturation_rate"] == 0.0


def test_hw_metrics_without_dr_report_nominal_values() -> None:
    env = SO101BowlingEnv(load_config(SIM2REAL_3PIN), dr=False)
    env.reset(seed=0, options={"start_pose": "retracted"})
    _, info = _run_to_end(env, _act(0, 0, 0, 0))
    hw = info["hw_metrics"]
    assert set(hw) == HW_KEYS
    assert hw["start_pose"] == "retracted" and hw["preset"] is None and hw["active_pins"] == 3
    assert hw["servo_tau_s"] == 0.0 and hw["action_delay_steps"] == 0 and hw["mean_backlash_rad"] == 0.0
    assert hw["backlash_deadband_ticks"] == 0 and hw["max_elbow_sag_rad"] == 0.0


# ---------------------------------------------------------------- 8. scorer and reward options

BALL0 = np.array((0.28, 0.0, 0.052))
SPLIT_2 = np.array([(*xy, 0.0) for xy in SCENE_PRESETS["split_2"]])
TRIANGLE_6 = np.array([(*xy, 0.0) for xy in SCENE_PRESETS["triangle_6"]])


def _snap(pins: np.ndarray, t: float, ball_xy, *, vel=(0.0, 0.0), pusher=False, dist=0.10,
          hit: np.ndarray | None = None, tilt_deg: float = 0.0) -> SubstepSnapshot:
    n = len(pins)
    up = np.array((np.sin(np.radians(tilt_deg)), 0.0, np.cos(np.radians(tilt_deg))))
    return SubstepSnapshot(
        t=t,
        paddle_pos=np.array((0.15, 0.0, 0.06)),
        ball_pos=np.array((ball_xy[0], ball_xy[1], 0.052)),
        ball_vel=np.array((vel[0], vel[1], 0.0)),
        pin_positions=pins.astype(float),
        pin_up_vectors=np.tile(up, (n, 1)),
        pin_speeds=np.zeros(n),
        max_arm_x=0.2,
        pusher_ball_contact=pusher,
        other_arm_ball_contact=False,
        arm_pin_contact=False,
        table_slam=False,
        ball_pin_contacts=tuple(bool(h) for h in (hit if hit is not None else np.zeros(n))),
        pin_pin_contacts=np.zeros((n, n), dtype=bool),
        paddle_ball_surface_dist=dist,
    )


def _release(scorer: DeliveryScorer, pins: np.ndarray, u, *, active=None, speed: float = 0.8) -> float:
    """Push the ball 7 cm along ``u`` and separate; returns the current time."""
    u = np.asarray(u, dtype=float) / np.linalg.norm(u)
    scorer.reset(BALL0, pins, np.tile((0.0, 0.0, 1.0), (len(pins), 1)),
                 paddle_init_pos=np.array((0.15, 0.0, 0.06)), pin_active_mask=active)
    scorer.update_substep(_snap(pins, 0.010, BALL0[:2], pusher=True, dist=0.0))
    p = BALL0[:2] + 0.07 * u
    scorer.update_substep(_snap(pins, 0.012, p, vel=speed * u, pusher=True, dist=0.0))
    t = 0.014
    for _ in range(15):
        scorer.update_substep(_snap(pins, t, p, vel=speed * u))
        t += 0.002
    assert scorer.phase == DeliveryPhase.RELEASED
    return t


def _roll_at(scorer: DeliveryScorer, pins: np.ndarray, u, stop_xy) -> object:
    """Release along ``u``, roll the ball to ``stop_xy`` and finalize."""
    t = _release(scorer, pins, u)
    start = BALL0[:2] + 0.07 * np.asarray(u) / np.linalg.norm(u)
    for s in np.linspace(0.0, 1.0, 20):
        t += 0.002
        scorer.update_substep(_snap(pins, t, start + s * (np.asarray(stop_xy) - start)))
    return scorer.finalize_episode(_snap(pins, t + 0.002, stop_xy), unresolved_motion=False)


@pytest.mark.parametrize("nearest", [False, True])
def test_split_2_nearest_pin_approach_aims_at_pins_not_the_gap(nearest: bool) -> None:
    cfg = ScorerConfig(use_nearest_pin_approach=nearest)
    contact = cfg.ball_radius + cfg.pin_belly_radius
    outcomes = {}
    for side, pin in (("right", SPLIT_2[0]), ("left", SPLIT_2[1])):
        scorer = DeliveryScorer(cfg)
        rel = pin[:2] - BALL0[:2]
        u = rel / np.linalg.norm(rel)
        outcomes[side] = _roll_at(scorer, SPLIT_2, u, pin[:2] - (contact + 0.005) * u)
        assert outcomes[side].legal_delivery
    gap = _roll_at(DeliveryScorer(cfg), SPLIT_2, (1.0, 0.0), (0.66, 0.0))
    right, left = outcomes["right"], outcomes["left"]
    edge = math.atan2(0.12, 0.42)
    near = cfg.w_ball_approach * math.exp(-0.5 * (0.005 / cfg.ball_approach_sigma_m) ** 2)
    if nearest:
        scorer = DeliveryScorer(cfg)
        _release(scorer, SPLIT_2, (1.0, 0.0))
        assert len(scorer._aim_dirs) == 2
        # Launching at either pin is a perfect aim with a full approach reward: symmetric across the split.
        for o in (right, left):
            assert o.launch_angle_err_rad == pytest.approx(0.0, abs=1e-9)
            assert o.approach_reward == pytest.approx(near)
        assert left.launch_reward == pytest.approx(right.launch_reward)
        assert left.total_terminal_reward == pytest.approx(right.total_terminal_reward)
        # Threading the empty gap is now an aim error and a near miss.
        assert gap.launch_angle_err_rad == pytest.approx(edge, rel=1e-6)
        assert gap.launch_reward < right.launch_reward and gap.approach_reward < right.approach_reward
    else:
        # The centroid ray points into the gap and only the head (index 0) pin counts for approach.
        assert gap.launch_angle_err_rad == pytest.approx(0.0, abs=1e-9)
        assert gap.launch_reward > right.launch_reward
        assert right.launch_angle_err_rad == pytest.approx(edge, rel=1e-6)
        assert right.approach_reward == pytest.approx(near)
        assert left.approach_reward < 0.5 * right.approach_reward


def test_nearest_pin_approach_keeps_centroid_aim_when_ray_hits_a_pin() -> None:
    scorer = DeliveryScorer(ScorerConfig(use_nearest_pin_approach=True))
    _release(scorer, TRIANGLE_6, (1.0, 0.0))
    assert len(scorer._aim_dirs) == 1 and scorer._aim_dirs[0] is scorer.u_aim


def _strike(cfg: ScorerConfig, active: np.ndarray):
    scorer = DeliveryScorer(cfg)
    t = _release(scorer, TRIANGLE_6, (1.0, 0.0), active=active)
    for k in range(25):
        t += 0.002
        scorer.update_substep(_snap(TRIANGLE_6, t, (0.53, 0.0), vel=(0.5, 0.0), hit=np.ones(6), tilt_deg=90.0))
    out = scorer.finalize_episode(_snap(TRIANGLE_6, t + 0.002, (0.53, 0.0), tilt_deg=90.0), unresolved_motion=False)
    assert out.legal_strike and out.credited_pins == int(active.sum()) and out.partial_pin_reward == 0.0
    return out


@pytest.mark.parametrize("normalize", [False, True])
def test_normalize_pin_reward_equalizes_strikes_across_rack_sizes(normalize: bool) -> None:
    cfg = ScorerConfig(normalize_pin_reward=normalize)
    rewards = {}
    for n in (1, 3, 6):
        active = np.zeros(6, dtype=bool)
        active[:n] = True
        rewards[n] = _strike(cfg, active).pin_reward
    if normalize:
        expected = 3.0 * cfg.r_pin_credit + cfg.r_strike_bonus
        assert all(r == pytest.approx(expected) for r in rewards.values()), rewards
    else:
        assert rewards == {n: pytest.approx(cfg.r_pin_credit * n + cfg.r_strike_bonus) for n in (1, 3, 6)}


@pytest.mark.parametrize("normalize", [False, True])
def test_normalize_pin_reward_equalizes_partial_wobble_across_rack_sizes(normalize: bool) -> None:
    cfg = ScorerConfig(normalize_pin_reward=normalize)
    tilt = 22.0  # wobble only: >= wobble_tilt_deg, < full_fall_tilt_deg, peak-tilt bin 4 (away from an edge)
    assert cfg.wobble_tilt_deg <= tilt < cfg.full_fall_tilt_deg
    per_pin = cfg.w_partial_tilt * 4.0 / 9.0
    partial, pin = {}, {}
    for n in (1, 3, 6):
        active = np.zeros(6, dtype=bool)
        active[:n] = True
        scorer = DeliveryScorer(cfg)
        t = _release(scorer, TRIANGLE_6, (1.0, 0.0), active=active)
        for _ in range(25):
            t += 0.002
            scorer.update_substep(_snap(TRIANGLE_6, t, (0.53, 0.0), vel=(0.5, 0.0), hit=np.ones(6), tilt_deg=tilt))
        out = scorer.finalize_episode(_snap(TRIANGLE_6, t + 0.002, (0.53, 0.0), tilt_deg=tilt), unresolved_motion=False)
        assert out.legal_delivery and out.credited_pins == 0 and out.wobble_only_pins == n
        assert out.pin_reward == pytest.approx(out.partial_pin_reward)
        partial[n], pin[n] = out.partial_pin_reward, out.pin_reward
    if normalize:
        expected = 3.0 * per_pin
        assert all(r == pytest.approx(expected) for r in partial.values()), partial
        assert all(r == pytest.approx(expected) for r in pin.values()), pin
    else:
        assert partial == {n: pytest.approx(per_pin * n) for n in (1, 3, 6)}
        assert pin == {n: pytest.approx(per_pin * n) for n in (1, 3, 6)}


def test_w_tracking_err_penalizes_command_lag() -> None:
    w = 0.5
    cfg = _with_dr(load_config(), action_delay_steps_range=(1, 1))
    base, pen = SO101BowlingEnv(cfg), SO101BowlingEnv(_with_reward(cfg, w_tracking_err=w))
    base.reset(seed=2)
    pen.reset(seed=2)
    base_rewards, pen_rewards = [], []
    for a in ([_act(0.8, 0.4, -0.4, 0.4)] * 6 + [_act(0, 0, 0, 0)] * 4):
        _, r0, d0, _, _ = base.step(a)
        _, r1, d1, _, _ = pen.step(a)
        assert not d0 and not d1
        np.testing.assert_array_equal(_q(base), _q(pen))  # the penalty never touches physics
        lag = float(np.linalg.norm(pen._cmd_target - _q(pen)))
        assert r0 - r1 == pytest.approx(w * lag, rel=1e-9, abs=1e-12)
        base_rewards.append(float(r0))
        pen_rewards.append(float(r1))
    assert sum(base_rewards) - sum(pen_rewards) > 0.0

    # Run both to completion: the tracking penalty is recorded in the episode's cost_reward breakdown.
    rest0, base_info = _run_to_end(base, _act(0, 0, 0, 0))
    rest1, pen_info = _run_to_end(pen, _act(0, 0, 0, 0))
    base_rewards += rest0
    pen_rewards += rest1
    assert len(base_rewards) == len(pen_rewards) and base_info["end_reason"] == pen_info["end_reason"]
    base_out, pen_out = base_info["outcome"], pen_info["outcome"]
    assert pen_out["total_terminal_reward"] == base_out["total_terminal_reward"]
    for out, rewards in ((base_out, base_rewards), (pen_out, pen_rewards)):
        parts = out["shaping_reward"] + out["contact_reward"] + out["cost_reward"] + out["total_terminal_reward"]
        assert sum(rewards) == pytest.approx(parts, abs=1e-9)
    # Coast physics runs inside the final step, so take the penalty from the reward difference.
    total_track_penalty = sum(base_rewards) - sum(pen_rewards)
    assert total_track_penalty > 0.0
    assert pen_out["cost_reward"] == pytest.approx(base_out["cost_reward"] - total_track_penalty, abs=1e-9)
    assert pen_out["shaping_reward"] == base_out["shaping_reward"]
    assert pen_out["contact_reward"] == base_out["contact_reward"]


def test_reward_options_flow_from_workspace_config_to_scorer() -> None:
    env = SO101BowlingEnv(load_config(SIM2REAL_6PIN))
    assert env.scorer.config.use_nearest_pin_approach and env.scorer.config.normalize_pin_reward
    assert env.cfg.reward.w_tracking_err > 0.0
    with pytest.raises(ValueError, match="w_tracking_err"):
        SO101BowlingEnv(_with_reward(load_config(), w_tracking_err=-1.0))
    with pytest.raises(ValueError, match="normalize_pin_reward"):
        SO101BowlingEnv(_with_reward(load_config(), normalize_pin_reward=1))
    with pytest.raises(ValueError, match="joint_backlash_range_rad"):
        SO101BowlingEnv(_with_dr(load_config(), joint_backlash_range_rad=(0.02, 0.01)))
    with pytest.raises(ValueError, match="elbow_sag_range_rad"):
        SO101BowlingEnv(_with_dr(load_config(), elbow_sag_range_rad=(-0.01, 0.01)))


# ---------------------------------------------------------------- 9. sim2real config smoke tests


@pytest.mark.parametrize(("path", "version", "actor"), [(SIM2REAL_3PIN, 3, 37), (SIM2REAL_6PIN, 4, 53)])
def test_sim2real_configs_pass_checker_and_reset_cleanly(path: Path, version: int, actor: int) -> None:
    cfg = load_config(path)
    env = SO101BowlingEnv(cfg, seed=0)
    assert env.obs_layout_version == version and env.observation_space["actor"].shape == (actor,)
    check_env(env, skip_render_check=True)
    foul = cfg.delivery.foul_line_x
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        assert all(np.isfinite(obs[k]).all() for k in ("actor", "critic")), seed
        # Reset fault: anything that would invalidate the delivery before the first action.
        assert env.scorer.phase == DeliveryPhase.APPROACH, seed
        snap = env._last_snapshot
        assert not (
            snap.arm_pin_contact or snap.arm_obstacle_contact or snap.table_slam
            or snap.other_arm_ball_contact or snap.pusher_ball_contact
        ), seed
        assert snap.max_arm_x <= foul, seed
        _assert_start_pose_safe(env, seed)
        rewards, info = _run_to_end(env, _act(0, 0, 0, 0))
        assert np.isfinite(rewards).all(), seed
        assert info["end_reason"] == "delivery_timeout", (seed, info["end_reason"])
        hw = info["hw_metrics"]
        assert set(hw) == HW_KEYS
        assert all(np.isfinite(v) for k, v in hw.items() if k not in ("start_pose", "preset")), seed


# ---------------------------------------------------------------------- config inheritance


def test_extends_merges_sections_key_by_key_and_later_layers_win(tmp_path: Path):
    (tmp_path / "a.yaml").write_text("ball: {mass: 0.05, radius: 0.04}\ndr: {table_tilt_deg: 1.0}\n")
    (tmp_path / "b.yaml").write_text("ball: {mass: 0.06}\ndr:\n")
    (tmp_path / "c.yaml").write_text("extends: [a.yaml, b.yaml]\nball: {spawn_pos: [0.3, 0.0]}\n")
    cfg = load_config(tmp_path / "c.yaml")
    assert (cfg.ball.mass, cfg.ball.radius, cfg.ball.spawn_pos) == (0.06, 0.04, (0.3, 0.0))
    assert cfg.dr.table_tilt_deg == 1.0  # an empty section header overrides nothing


def test_extends_rejects_cycles_missing_files_and_unknown_keys(tmp_path: Path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="Circular extends: a.yaml -> b.yaml -> a.yaml"):
        load_config(tmp_path / "a.yaml")
    (tmp_path / "c.yaml").write_text("extends: nope.yaml\n")
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        load_config(tmp_path / "c.yaml")
    (tmp_path / "d.yaml").write_text("ball: {bounciness: 1}\n")
    (tmp_path / "e.yaml").write_text("extends: d.yaml\n")
    with pytest.raises(ValueError, match="bounciness"):
        load_config(tmp_path / "e.yaml")


def test_sim2real_configs_share_one_calibration():
    three, six = load_config(SIM2REAL_3PIN), load_config(SIM2REAL_6PIN)
    assert three.reward == six.reward
    assert replace(
        six.dr, use_pin_mask=False, scene_presets=(), obstacle_enabled=False, obstacle_prob=0.0
    ) == three.dr

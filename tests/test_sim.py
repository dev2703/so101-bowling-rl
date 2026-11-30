"""Focused tests for SO101BowlingEnv, DeliveryScorer, train.py, and eval.py."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from so101_bowling import (
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    OBS_LAYOUT_VERSION,
    DeliveryPhase,
    DeliveryScorer,
    SO101BowlingEnv,
    ScorerConfig,
    load_config,
)
from so101_bowling.policy import (
    ActorCritic,
    RunningObsNorm,
    load_actor,
    load_resume_checkpoint,
    save_checkpoint,
)
from so101_bowling.scorer import SubstepSnapshot

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_asymmetric_payload(payload: dict) -> None:
    assert payload["obs_layout_version"] == OBS_LAYOUT_VERSION == 3
    assert payload["obs_dim"] == ACTOR_OBS_DIM == 37
    assert payload["critic_obs_dim"] == CRITIC_OBS_DIM == 69
    assert payload["act_dim"] == 4
    for prefix, dim in (("", 37), ("critic_", 69)):
        for name in ("mean", "std", "var"):
            stat = payload[f"{prefix}obs_{name}"]
            assert stat.shape == (dim,) and stat.dtype == torch.float32
        assert payload[f"{prefix}obs_count"] > 0
    assert len(payload["best_score"]) == 3
    assert payload["actor_state_dict"]["net.0.weight"].shape[1] == 37
    assert payload["critic_state_dict"]["0.weight"].shape[1] == 69


def _make_snap(
    t: float,
    *,
    paddle_pos=(0.15, 0.0, 0.06),
    ball_pos=(0.28, 0.0, 0.052),
    ball_vel=(0.0, 0.0, 0.0),
    pin_tilts_deg=(0.0, 0.0, 0.0),
    pusher_ball_contact=False,
    other_arm_ball_contact=False,
    table_slam=False,
    ball_pin_contacts=(False, False, False),
    paddle_ball_surface_dist=0.10,
) -> SubstepSnapshot:
    pins = np.array([[0.62, 0.0, 0.0], [0.695, -0.044, 0.0], [0.695, 0.044, 0.0]], dtype=float)
    ups = np.array(
        [[np.sin(np.radians(deg)), 0.0, np.cos(np.radians(deg))] for deg in pin_tilts_deg],
        dtype=float,
    )
    return SubstepSnapshot(
        t=t,
        paddle_pos=np.array(paddle_pos, dtype=float),
        ball_pos=np.array(ball_pos, dtype=float),
        ball_vel=np.array(ball_vel, dtype=float),
        pin_positions=pins,
        pin_up_vectors=ups,
        pin_speeds=np.zeros(3, dtype=float),
        max_arm_x=float(paddle_pos[0]),
        pusher_ball_contact=pusher_ball_contact,
        other_arm_ball_contact=other_arm_ball_contact,
        arm_pin_contact=False,
        table_slam=table_slam,
        ball_pin_contacts=ball_pin_contacts,
        pin_pin_contacts=np.zeros((3, 3), dtype=bool),
        paddle_ball_surface_dist=paddle_ball_surface_dist,
    )


def _advance_to_released(scorer: DeliveryScorer) -> None:
    ball0 = np.array([0.28, 0.0, 0.052])
    pins0 = np.array([[0.62, 0.0, 0.0], [0.695, -0.044, 0.0], [0.695, 0.044, 0.0]])
    ups0 = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
    scorer.reset(ball0, pins0, ups0, paddle_init_pos=np.array([0.15, 0.0, 0.06]))
    scorer.update_substep(_make_snap(0.01, pusher_ball_contact=True, paddle_ball_surface_dist=0.0))
    scorer.update_substep(
        _make_snap(0.02, ball_pos=(0.35, 0.0, 0.052), ball_vel=(0.8, 0.0, 0.0), pusher_ball_contact=True, paddle_ball_surface_dist=0.0)
    )
    t = 0.022
    for _ in range(15):
        scorer.update_substep(
            _make_snap(t, ball_pos=(0.45, 0.0, 0.052), ball_vel=(0.8, 0.0, 0.0), paddle_ball_surface_dist=0.05)
        )
        t += 0.002
    assert scorer.phase == DeliveryPhase.RELEASED


def test_env_reset_step_and_determinism() -> None:
    env1 = SO101BowlingEnv(seed=7)
    env2 = SO101BowlingEnv(seed=7)

    obs1, info1 = env1.reset(seed=7)
    obs2, info2 = env2.reset(seed=7)
    assert info1 == {} and info2 == {}
    shapes = {"actor": (37,), "critic": (69,)}
    assert {k: space.shape for k, space in env1.observation_space.items()} == shapes
    for key, shape in shapes.items():
        assert obs1[key].shape == shape and obs1[key].dtype == np.float32
        assert np.all(np.isfinite(obs1[key]))
        assert np.array_equal(obs1[key], obs2[key])

    assert env1.action_space.shape == (4,)
    assert env1.action_space.dtype == np.float32

    rng = np.random.default_rng(123)
    for _ in range(10):
        act = rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32)
        o1, r1, t1, tr1, _ = env1.step(act)
        o2, r2, t2, tr2, _ = env2.step(act)
        for key, shape in shapes.items():
            assert o1[key].shape == shape and o1[key].dtype == np.float32
            assert np.all(np.isfinite(o1[key]))
            assert np.array_equal(o1[key], o2[key])
        assert r1 == r2 and t1 == t2 and tr1 == tr2
        if t1 or tr1:
            break


def test_env_termination_and_scorer_info_keys() -> None:
    env = SO101BowlingEnv(seed=0)
    env.reset(seed=0)
    zero = np.zeros(4, dtype=np.float32)

    info: dict = {}
    terminated = False
    for _ in range(env.cfg.delivery.max_steps + 5):
        _, _, terminated, truncated, info = env.step(zero)
        assert truncated is False
        if terminated:
            break

    assert terminated is True
    for key in ("outcome", "end_reason", "credited_pins", "legal_strike", "legal_delivery"):
        assert key in info
    assert info["end_reason"] == "delivery_timeout"
    assert info["legal_delivery"] is False
    assert info["credited_pins"] == 0
    assert info["legal_strike"] is False
    assert isinstance(info["outcome"], dict)

    with pytest.raises(Exception):
        env.step(zero)


def test_scorer_phase_and_critic_state() -> None:
    scorer = DeliveryScorer(ScorerConfig())
    ball = np.array([0.28, 0.0, 0.052])
    pins = np.array([[0.62, 0.0, 0.0], [0.695, -0.044, 0.0], [0.695, 0.044, 0.0]])
    ups = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
    scorer.reset(ball, pins, ups, paddle_init_pos=np.array([0.15, 0.0, 0.06]))
    assert scorer.phase == DeliveryPhase.APPROACH
    cs = scorer.critic_state(0.75)
    assert cs.shape == (12,) and cs.dtype == np.float32
    assert cs[DeliveryPhase.APPROACH] == 1.0
    assert np.isclose(cs[4], 0.75)


def test_train_and_eval_cli_smoke(tmp_path: Path) -> None:
    ckpt = tmp_path / "ppo_smoke.pt"
    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train.py"),
        "--total-steps",
        "128",
        "--rollout-steps",
        "64",
        "--epochs",
        "2",
        "--batch-size",
        "32",
        "--seed",
        "0",
        "--out",
        str(ckpt),
    ]
    res_train = subprocess.run(train_cmd, capture_output=True, text=True, check=True)
    assert ckpt.exists(), res_train.stderr

    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    for key in ("actor_state_dict", "obs_dim", "act_dim", "obs_mean", "obs_std", "args"):
        assert key in payload
    _assert_asymmetric_payload(payload)

    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval.py"),
        "--checkpoint",
        str(ckpt),
        "--episodes",
        "2",
        "--seed",
        "10",
    ]
    res_eval = subprocess.run(eval_cmd, capture_output=True, text=True, check=True)
    assert "SUMMARY" in res_eval.stdout

    rand_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval.py"),
        "--random",
        "--episodes",
        "2",
        "--seed",
        "10",
    ]
    res_rand = subprocess.run(rand_cmd, capture_output=True, text=True, check=True)
    assert "SUMMARY (random)" in res_rand.stdout


def test_policy_yaml_and_cli_override(tmp_path: Path) -> None:
    from dataclasses import dataclass
    from so101_bowling import load_policy_config, parse_policy_cli

    @dataclass(frozen=True)
    class DummyCfg:
        lr: float = 3e-4
        epochs: int = 4
        anneal_lr: bool = True
        device: str = "auto"

    yaml_file = tmp_path / "dummy.yaml"
    yaml_file.write_text("lr: 1e-4\nepochs: 8\nanneal_lr: false\n")

    # YAML overrides defaults; CLI overrides YAML
    cfg = parse_policy_cli(DummyCfg, ["--config", str(yaml_file), "--epochs", "2", "--anneal-lr"])
    assert cfg.lr == pytest.approx(1e-4)
    assert cfg.epochs == 2
    assert cfg.anneal_lr is True
    assert cfg.device == "auto"

    # Unknown YAML keys fail fast
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("lr: 1e-4\nunknown_knob: 123\n")
    with pytest.raises(ValueError, match="Unknown DummyCfg keys"):
        load_policy_config(DummyCfg, bad_yaml)

    # End-to-end smoke with configs/ppo.yaml + CLI overrides including custom hidden size
    ckpt = tmp_path / "ppo_yaml.pt"
    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train.py"),
        "--config",
        str(REPO_ROOT / "configs" / "ppo.yaml"),
        "--total-steps",
        "64",
        "--rollout-steps",
        "64",
        "--epochs",
        "1",
        "--batch-size",
        "32",
        "--hidden",
        "64",
        "--no-anneal-lr",
        "--out",
        str(ckpt),
    ]
    subprocess.run(train_cmd, capture_output=True, text=True, check=True)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert payload["args"]["hidden"] == 64
    assert payload["args"]["anneal_lr"] is False

    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval.py"),
        "--checkpoint",
        str(ckpt),
        "--episodes",
        "1",
    ]
    res_eval = subprocess.run(eval_cmd, capture_output=True, text=True, check=True)
    assert "SUMMARY" in res_eval.stdout


def test_scorer_strict_knock_threshold_and_partial_tilt_bins() -> None:
    scorer = DeliveryScorer(ScorerConfig())
    _advance_to_released(scorer)
    final_snap = _make_snap(
        0.10,
        ball_pos=(0.62, 0.0, 0.052),
        ball_pin_contacts=(True, True, False),
        pin_tilts_deg=(45.0, 46.5, 0.0),
    )
    out = scorer.finalize_episode(final_snap, unresolved_motion=False)
    assert out.legal_delivery is True
    assert out.credited_pins == 1
    assert out.full_knock_pins == 1
    assert out.partial_pin_reward == pytest.approx(1.0)
    assert out.pin_reward == pytest.approx(6.0)

    scorer2 = DeliveryScorer(ScorerConfig())
    _advance_to_released(scorer2)
    out2 = scorer2.finalize_episode(
        _make_snap(0.10, ball_pos=(0.62, 0.0, 0.052), ball_pin_contacts=(True, True, False), pin_tilts_deg=(4.9, 5.1, 0.0)),
        unresolved_motion=False,
    )
    assert out2.credited_pins == 0
    assert out2.partial_pin_reward == pytest.approx(1.0 / 9.0)


def test_scorer_first_contact_bonus_and_step_penalty() -> None:
    cfg = ScorerConfig(gamma=1.0)
    scorer = DeliveryScorer(cfg)
    ball0 = np.array([0.28, 0.0, 0.052])
    pins0 = np.array([[0.62, 0.0, 0.0], [0.695, -0.044, 0.0], [0.695, 0.044, 0.0]])
    ups0 = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
    paddle = np.array([0.15, 0.0, 0.06])
    scorer.reset(ball0, pins0, ups0, paddle_init_pos=paddle)

    zero = np.zeros(4)
    # Stationary approach step -> only -w_step_penalty
    r_idle = scorer.step_control_reward(paddle, zero, zero, terminated=False)
    assert r_idle == pytest.approx(-cfg.w_step_penalty)

    # First legal pusher-ball contact awards r_first_contact (+1.0) once
    scorer.update_substep(_make_snap(0.01, paddle_pos=paddle, pusher_ball_contact=True, paddle_ball_surface_dist=0.0))
    r_contact = scorer.step_control_reward(paddle, zero, zero, terminated=False)
    assert r_contact > cfg.r_first_contact - cfg.w_step_penalty

    # Second pushing step with zero displacement does not award r_first_contact again
    scorer.update_substep(_make_snap(0.02, paddle_pos=paddle, pusher_ball_contact=True, paddle_ball_surface_dist=0.0))
    r_push_again = scorer.step_control_reward(paddle, zero, zero, terminated=False)
    assert r_push_again == pytest.approx(-cfg.w_step_penalty)


def test_scorer_tiered_penalties_and_timeout() -> None:
    ball0 = np.array([0.28, 0.0, 0.052])
    pins0 = np.array([[0.62, 0.0, 0.0], [0.695, -0.044, 0.0], [0.695, 0.044, 0.0]])
    ups0 = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))

    s_hard = DeliveryScorer(ScorerConfig())
    s_hard.reset(ball0, pins0, ups0)
    s_hard.update_substep(_make_snap(0.01, table_slam=True))
    assert s_hard.finalize_episode(_make_snap(0.01, table_slam=True), False).penalty_reward == pytest.approx(-2.0)

    s_soft = DeliveryScorer(ScorerConfig())
    s_soft.reset(ball0, pins0, ups0)
    s_soft.update_substep(_make_snap(0.01, other_arm_ball_contact=True))
    assert s_soft.finalize_episode(_make_snap(0.01, other_arm_ball_contact=True), False).penalty_reward == pytest.approx(-0.5)

    s_timeout = DeliveryScorer(ScorerConfig())
    s_timeout.reset(ball0, pins0, ups0)
    out_to = s_timeout.finalize_episode(_make_snap(1.0), False)
    assert out_to.invalid_reason == "no_legal_release"
    assert out_to.penalty_reward == pytest.approx(-0.5)


def test_scorer_ball_closest_approach_reward() -> None:
    s_hit = DeliveryScorer(ScorerConfig())
    _advance_to_released(s_hit)
    out_hit = s_hit.finalize_episode(_make_snap(0.10, ball_pos=(0.62, 0.0, 0.052)), False)

    s_miss = DeliveryScorer(ScorerConfig())
    _advance_to_released(s_miss)
    out_miss = s_miss.finalize_episode(_make_snap(0.10, ball_pos=(0.62, 0.25, 0.052)), False)

    assert out_hit.approach_reward == pytest.approx(1.5)
    assert out_hit.approach_reward > out_miss.approach_reward


def test_train_checkpointing_and_resume(tmp_path: Path) -> None:
    ckpt = tmp_path / "ppo.pt"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--total-steps",
            "128",
            "--rollout-steps",
            "64",
            "--save-every",
            "64",
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--seed",
            "0",
            "--out",
            str(ckpt),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    step64 = tmp_path / "ppo_step_64.pt"
    step128 = tmp_path / "ppo_step_128.pt"
    latest = tmp_path / "ppo_latest.pt"
    assert step64.exists() and step128.exists() and latest.exists() and ckpt.exists()

    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    for k in ("critic_state_dict", "optimizer_state_dict", "obs_var", "obs_count", "global_step"):
        assert k in payload
    assert payload["global_step"] == 128
    _assert_asymmetric_payload(payload)

    ckpt_resumed = tmp_path / "ppo_resumed.pt"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--resume",
            str(step64),
            "--total-steps",
            "192",
            "--rollout-steps",
            "64",
            "--save-every",
            "64",
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--seed",
            "0",
            "--out",
            str(ckpt_resumed),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    resumed_payload = torch.load(ckpt_resumed, map_location="cpu", weights_only=True)
    assert resumed_payload["global_step"] == 192
    _assert_asymmetric_payload(resumed_payload)
    # Both normalizers continue from the step-64 statistics instead of restarting.
    step64_payload = torch.load(step64, map_location="cpu", weights_only=True)
    for key in ("obs_count", "critic_obs_count"):
        assert resumed_payload[key] > step64_payload[key] + 128


def test_workspace_config_rejects_unknown_keys(tmp_path: Path) -> None:
    from so101_bowling import load_config

    bad_section = tmp_path / "bad_section.yaml"
    bad_section.write_text("vision:\n  width: 64\n")
    with pytest.raises(ValueError, match="Unknown WorkspaceConfig keys.*vision"):
        load_config(bad_section)

    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text("dr:\n  num_distractors: 6\n")
    with pytest.raises(ValueError, match="Unknown DRConfig keys: num_distractors"):
        load_config(bad_key)


def _dr_state(env: SO101BowlingEnv, seed: int) -> dict[str, np.ndarray]:
    obs, _ = env.reset(seed=seed)
    ids = env.ids
    ball = ids.ball_joint_qpos_addr
    return {
        "actor_obs": obs["actor"],
        "critic_obs": obs["critic"],
        "ball_mass": env.model.body_mass[[ids.ball_body_id]],
        "pin_mass": env.model.body_mass[ids.pin_body_ids],
        "pair_friction": env.model.pair_friction.copy(),
        "ball_spawn": env.data.qpos[ball : ball + 2].copy(),
        "pin_pos": env.data.xpos[ids.pin_body_ids].copy(),
        "pin_up": env.data.xmat[ids.pin_body_ids, 2::3].copy(),
    }


def test_dr_varies_across_seeds_and_is_deterministic() -> None:
    env = SO101BowlingEnv(dr=True)
    first = _dr_state(env, 1)
    other = _dr_state(env, 999)
    # Same env after another seed, and a fresh env, both reproduce seed 1 exactly.
    for again in (_dr_state(env, 1), _dr_state(SO101BowlingEnv(dr=True), 1)):
        for key, value in first.items():
            assert np.array_equal(value, again[key]), key
    for key, value in first.items():
        assert not np.allclose(value, other[key]), key
    for state in (first, other):
        tilt = np.degrees(np.arccos(np.clip(state["pin_up"][:, 2], -1.0, 1.0)))
        assert np.all((tilt > 0.0) & (tilt <= env.cfg.dr.pin_init_tilt_deg + 0.2))

    nominal = SO101BowlingEnv(dr=False)
    obs, other_obs = nominal.reset(seed=1)[0], nominal.reset(seed=999)[0]
    assert all(np.array_equal(obs[k], other_obs[k]) for k in ("actor", "critic"))


def test_dr_pins_stay_upright_without_impact() -> None:
    env = SO101BowlingEnv(dr=True)
    zero = np.zeros(4, dtype=np.float32)
    for seed in range(100):
        env.reset(seed=seed)
        assert not env._last_snapshot.pin_pin_contacts.any(), seed
        assert env.data.xpos[env.ids.pin_body_ids, 0].max() < env.cfg.table.desk_x_range[1] - env.cfg.pin.foot_radius, seed
    for seed in (*range(20), 74):
        env.reset(seed=seed)
        for _ in range(env.cfg.delivery.max_steps):
            _, _, terminated, _, info = env.step(zero)
            tilt = np.degrees(np.arccos(np.clip(env.data.xmat[env.ids.pin_body_ids, 8], -1.0, 1.0)))
            assert tilt.max() < 15.0, (seed, tilt)
            if terminated:
                break
        assert terminated and info["end_reason"] == "delivery_timeout", (seed, info)
        assert info["credited_pins"] == 0, seed


def test_scorer_late_release_tracks_shifted_head_pin() -> None:
    ups0 = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
    ball0 = np.array([0.28, 0.0, 0.052])

    # Head pin shifted back to x=0.66: separating at ball_x=0.58 (> nominal 0.57, < 0.61) is legal
    s_back = DeliveryScorer(ScorerConfig())
    pins_back = np.array([[0.66, 0.0, 0.0], [0.735, -0.044, 0.0], [0.735, 0.044, 0.0]])
    s_back.reset(ball0, pins_back, ups0, paddle_init_pos=np.array([0.15, 0.0, 0.06]))
    s_back.update_substep(_make_snap(0.01, pusher_ball_contact=True, paddle_ball_surface_dist=0.0))
    s_back.update_substep(
        _make_snap(0.02, ball_pos=(0.58, 0.0, 0.052), ball_vel=(0.8, 0.0, 0.0), pusher_ball_contact=True, paddle_ball_surface_dist=0.0)
    )
    t = 0.022
    for _ in range(15):
        s_back.update_substep(_make_snap(t, ball_pos=(0.58, 0.0, 0.052), ball_vel=(0.8, 0.0, 0.0), paddle_ball_surface_dist=0.05))
        t += 0.002
    assert s_back.phase == DeliveryPhase.RELEASED

    # Head pin shifted forward to x=0.58: pushing at ball_x=0.54 (> 0.53) triggers late_release_past_rack
    s_fwd = DeliveryScorer(ScorerConfig())
    pins_fwd = np.array([[0.58, 0.0, 0.0], [0.655, -0.044, 0.0], [0.655, 0.044, 0.0]])
    s_fwd.reset(ball0, pins_fwd, ups0, paddle_init_pos=np.array([0.15, 0.0, 0.06]))
    s_fwd.update_substep(_make_snap(0.01, pusher_ball_contact=True, paddle_ball_surface_dist=0.0))
    s_fwd.update_substep(
        _make_snap(0.02, ball_pos=(0.54, 0.0, 0.052), ball_vel=(0.8, 0.0, 0.0), pusher_ball_contact=True, paddle_ball_surface_dist=0.0)
    )
    assert s_fwd.phase == DeliveryPhase.INVALID
    assert s_fwd.invalid_reason == "late_release_past_rack"


def test_env_passes_gymnasium_checker() -> None:
    check_env(SO101BowlingEnv(seed=0), skip_render_check=True)


REWARD_PARTS = (
    "shaping_reward",
    "contact_reward",
    "cost_reward",
    "launch_reward",
    "approach_reward",
    "pin_reward",
    "penalty_reward",
)


def test_reward_components_sum_to_episode_return() -> None:
    env = SO101BowlingEnv(dr=False)
    # Same env twice (timeout, then touch-and-fault) so per-episode totals must also reset.
    outcomes = []
    for action in ((0.0, 0.0, 0.0, 0.0), (0.1, 0.2, 0.7, -0.7)):
        env.reset(seed=0)
        ep_ret, terminated = 0.0, False
        while not terminated:
            _, reward, terminated, _, info = env.step(np.array(action, dtype=np.float32))
            ep_ret += reward
        out = info["outcome"]
        assert sum(out[k] for k in REWARD_PARTS) == pytest.approx(ep_ret), info["end_reason"]
        outcomes.append((info["end_reason"], out))
    (timeout_reason, timeout), (_, fault) = outcomes
    assert timeout_reason == "delivery_timeout"
    assert timeout["contact_reward"] == 0.0 and timeout["cost_reward"] < 0.0
    assert fault["contact_reward"] > 0.0 and fault["penalty_reward"] < 0.0

    scorer = DeliveryScorer(ScorerConfig())
    _advance_to_released(scorer)
    ep_ret = scorer.step_control_reward((0.3, 0.0, 0.06), np.full(4, 0.5), np.zeros(4), terminated=False)
    ep_ret += scorer.step_control_reward((0.35, 0.0, 0.06), np.zeros(4), np.full(4, 0.5), terminated=True)
    legal = scorer.finalize_episode(
        _make_snap(0.10, ball_pos=(0.62, 0.0, 0.052), ball_pin_contacts=(True, True, False), pin_tilts_deg=(60.0, 20.0, 0.0)),
        unresolved_motion=False,
    )
    ep_ret += legal.total_terminal_reward
    assert legal.legal_delivery is True
    assert all(getattr(legal, k) != 0.0 for k in REWARD_PARTS if k != "penalty_reward")
    assert sum(getattr(legal, k) for k in REWARD_PARTS) == pytest.approx(ep_ret)


def test_vectorized_train_saves_deterministic_best(tmp_path: Path) -> None:
    ckpt = tmp_path / "ppo_vec.pt"
    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train.py"),
        "--num-envs",
        "2",
        "--eval-every",
        "64",
        "--eval-episodes",
        "2",
        "--total-steps",
        "128",
        "--rollout-steps",
        "64",
        "--epochs",
        "1",
        "--batch-size",
        "32",
        "--out",
        str(ckpt),
    ]
    res_train = subprocess.run(train_cmd, capture_output=True, text=True, check=True)
    best = tmp_path / "ppo_vec_best.pt"
    assert best.exists(), res_train.stderr
    assert "R[" in res_train.stdout
    assert "EVAL" in res_train.stdout
    best_payload = torch.load(best, map_location="cpu", weights_only=True)
    _assert_asymmetric_payload(best_payload)
    strike, pins, det_ret = best_payload["best_score"]
    assert 0.0 <= pins <= 3.0 and 0.0 <= strike <= 1.0 and np.isfinite(det_ret)

    # A malformed best_score resets on resume, so deterministic eval replaces _best.pt.
    malformed = tmp_path / "malformed.pt"
    torch.save({**best_payload, "best_score": 1e6, "global_step": 64}, malformed)
    resumed_out = tmp_path / "malformed_resumed.pt"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--resume",
            str(malformed),
            "--num-envs",
            "2",
            "--eval-every",
            "64",
            "--eval-episodes",
            "2",
            "--total-steps",
            "128",
            "--rollout-steps",
            "64",
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--out",
            str(resumed_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    resumed_best = tmp_path / "malformed_resumed_best.pt"
    assert resumed_best.exists()
    resumed_best_payload = torch.load(resumed_best, map_location="cpu", weights_only=True)
    assert resumed_best_payload["global_step"] == 128
    assert np.all(np.isfinite(resumed_best_payload["best_score"]))

    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval.py"),
        "--checkpoint",
        str(best),
        "--episodes",
        "2",
        "--no-dr",
    ]
    res_eval = subprocess.run(eval_cmd, capture_output=True, text=True, check=True)
    assert "SUMMARY" in res_eval.stdout


def test_eval_import_is_headless() -> None:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import eval; "
        "assert 'mujoco.viewer' not in sys.modules and 'train' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT / "scripts")], capture_output=True, text=True, check=True
    )


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_action_ema_integrates_previous_target_and_clamps_to_limits(alpha: float) -> None:
    cfg = load_config()
    env = SO101BowlingEnv(replace(cfg, robot=replace(cfg.robot, action_ema_alpha=alpha)), dr=False)
    env.reset(seed=0)
    scale = env.max_action_rad
    target = np.clip(env._home[:4], env.q_min, env.q_max)
    assert np.array_equal(env._cmd_target, target)
    smooth = np.zeros(4)
    hit_limit = np.zeros(4, dtype=bool)
    # Out-of-range commands drive pan and wrist into their limits, then reverse off them.
    actions = [(3.0, 0.0, 0.0, 1.0)] * 30 + [(-1.0, 0.1, -0.1, -2.0)] * 5
    for step, action in enumerate(actions):
        smooth = alpha * np.clip(action, -1.0, 1.0) + (1.0 - alpha) * smooth
        expected = np.clip(target + smooth * scale, env.q_min, env.q_max)
        _, _, terminated, _, _ = env.step(np.array(action, dtype=np.float32))
        assert not terminated
        np.testing.assert_allclose(env._cmd_target, expected, rtol=0, atol=1e-7, err_msg=f"step {step}")
        np.testing.assert_allclose(env._prev_delta, expected - target, rtol=0, atol=1e-7)
        assert np.all((env._cmd_target >= env.q_min) & (env._cmd_target <= env.q_max))
        assert np.all(np.abs(env._prev_delta / scale) <= 1.0 + 1e-9)
        assert np.array_equal(env.data.ctrl[env.ids.active_actuator_ids], env._cmd_target)
        hit_limit |= env._cmd_target == env.q_max
        target = expected
    assert hit_limit[0] and hit_limit[3]
    assert np.all(target[[0, 3]] < env.q_max[[0, 3]])


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_action_delay_queue_is_exact(delay: int) -> None:
    cfg = load_config()
    env = SO101BowlingEnv(replace(cfg, dr=replace(cfg.dr, action_delay_steps_range=(delay, delay))), dr=True)
    env.reset(seed=0)
    actuators = env.ids.active_actuator_ids
    home = np.clip(env._home[:4], env.q_min, env.q_max)
    assert np.array_equal(env.data.ctrl[actuators], home)
    targets = []
    for step in range(delay + 3):
        _, _, terminated, _, _ = env.step(np.array((0.5, 0.0, 0.0, 0.0), dtype=np.float32))
        assert not terminated
        targets.append(env._cmd_target.copy())
        expected = home if step < delay else targets[step - delay]
        assert np.array_equal(env.data.ctrl[actuators], expected), step
    assert not np.array_equal(targets[0], home)


def _servo_params(env: SO101BowlingEnv) -> tuple[np.ndarray, ...]:
    model = env.model
    return tuple(a.copy() for a in (model.actuator_gainprm, model.actuator_biasprm, model.dof_damping))


def test_dr_servo_dynamics_vary_reproduce_and_restore() -> None:
    env = SO101BowlingEnv(dr=True)
    aids, dofs = env.ids.active_actuator_ids, env.ids.active_qvel_addrs
    nominal = _servo_params(SO101BowlingEnv(dr=False))

    def sample(e: SO101BowlingEnv, seed: int) -> tuple[np.ndarray, ...]:
        e.reset(seed=seed)
        gain, bias, damping = _servo_params(e)
        assert np.array_equal(gain[aids, 0], -bias[aids, 1])
        return gain[aids, 0], bias[aids, 2], damping[dofs]

    first = sample(env, 1)
    other = sample(env, 999)
    for again in (sample(env, 1), sample(SO101BowlingEnv(dr=True), 1)):
        assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert all(not np.allclose(a, b) for a, b in zip(first, other))

    # Ratios to nominal stay in range, and bias damping shares its scale with joint damping.
    gain0, bias0, damping0 = nominal
    kp_s = first[0] / gain0[aids, 0]
    damp_s = first[1] / bias0[aids, 2]
    for scales, (lo, hi) in ((kp_s, env.cfg.dr.joint_kp_scale), (damp_s, env.cfg.dr.joint_damping_scale)):
        assert np.all((scales >= lo) & (scales <= hi))
    np.testing.assert_allclose(first[2] / damping0[dofs], damp_s)

    env.dr_enabled = False
    env.reset(seed=1)
    for restored, expected in zip(_servo_params(env), nominal):
        assert np.array_equal(restored, expected)


def test_dr_joint_reading_noise_is_seeded_and_velocity_is_finite_difference() -> None:
    cfg = load_config()
    std = cfg.dr.joint_qpos_noise_std
    env, twin = SO101BowlingEnv(dr=True), SO101BowlingEnv(dr=True)
    # Same seed without noise: identical physics shows the readings never feed back into the state.
    quiet = SO101BowlingEnv(replace(cfg, dr=replace(cfg.dr, joint_qpos_noise_std=0.0)), dr=True)
    action = np.array((0.2, 0.0, 0.0, 0.0), dtype=np.float32)

    def truth(e: SO101BowlingEnv) -> np.ndarray:
        ids = e.ids
        return np.concatenate((e.data.qpos[ids.active_qpos_addrs], e.data.qvel[ids.active_qvel_addrs]))

    obs, twin_obs, quiet_obs = (e.reset(seed=3)[0] for e in (env, twin, quiet))
    assert np.array_equal(obs["actor"][4:8], np.zeros(4))
    for step in range(4):
        if step:
            prev_q = env._prev_q_obs.copy()
            obs, twin_obs, quiet_obs = (e.step(action)[0] for e in (env, twin, quiet))
            qd = (env._prev_q_obs - prev_q) / env._control_dt
            assert np.array_equal(obs["actor"][4:8], qd.astype(np.float32))
        assert all(np.array_equal(obs[k], twin_obs[k]) for k in ("actor", "critic"))
        q_true = truth(env)[:4]
        assert np.array_equal(obs["actor"][:4], env._prev_q_obs.astype(np.float32))
        assert np.all(obs["actor"][:4] != q_true.astype(np.float32))
        assert np.all(np.abs(env._prev_q_obs - q_true) < 6.0 * std)
        assert np.array_equal(obs["critic"][:8], truth(env).astype(np.float32))
        assert np.array_equal(truth(env), truth(quiet))
        assert np.array_equal(obs["critic"], quiet_obs["critic"])
        assert np.array_equal(quiet_obs["actor"][:4], q_true.astype(np.float32))

    qpos, qvel, prev_q = env.data.qpos.copy(), env.data.qvel.copy(), env._prev_q_obs.copy()
    rng = np.random.default_rng()
    rng.bit_generator.state = env.np_random.bit_generator.state
    q = env._read_actor_qpos()
    assert np.array_equal(q, qpos[env.ids.active_qpos_addrs] + rng.normal(0.0, std, size=4))
    # Building an observation is pure: no RNG draws and no state changes.
    rng_state = env.np_random.bit_generator.state
    first, second = env._observation(q, np.zeros(4)), env._observation(q, np.zeros(4))
    assert env.np_random.bit_generator.state == rng_state
    assert all(np.array_equal(first[k], second[k]) for k in ("actor", "critic"))
    assert np.array_equal(env.data.qpos, qpos) and np.array_equal(env.data.qvel, qvel)
    assert np.array_equal(env._prev_q_obs, prev_q)

    clean = SO101BowlingEnv(dr=False)
    obs = clean.reset(seed=3)[0]
    q = truth(clean)[:4]
    assert np.array_equal(obs["actor"][:4], q.astype(np.float32))
    assert np.array_equal(obs["actor"][4:8], np.zeros(4))
    for _ in range(3):
        obs = clean.step(action)[0]
        q_prev, q = q, truth(clean)[:4]
        assert np.array_equal(obs["actor"][:4], q.astype(np.float32))
        assert np.array_equal(obs["actor"][4:8], ((q - q_prev) / clean._control_dt).astype(np.float32))
        assert np.array_equal(obs["critic"][:8], truth(clean).astype(np.float32))
    assert np.any(obs["actor"][4:8] != 0.0)
    assert np.array_equal(clean.reset(seed=3)[0]["actor"][4:8], np.zeros(4))


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [
        ("robot", "action_ema_alpha", 0.0),
        ("robot", "action_ema_alpha", -0.5),
        ("robot", "action_ema_alpha", 1.5),
        ("robot", "action_ema_alpha", True),
        ("robot", "action_ema_alpha", float("inf")),
        ("robot", "action_ema_alpha", float("nan")),
        ("dr", "action_delay_steps_range", (-1, 1)),
        ("dr", "action_delay_steps_range", (2, 1)),
        ("dr", "action_delay_steps_range", (0, 1.5)),
        ("dr", "action_delay_steps_range", (False, True)),
        ("dr", "action_delay_steps_range", (0, 1, 2)),
        ("dr", "action_delay_steps_range", [0, 2]),
        ("dr", "joint_kp_scale", (0.0, 1.0)),
        ("dr", "joint_kp_scale", (1.3, 0.7)),
        ("dr", "joint_kp_scale", ()),
        ("dr", "joint_kp_scale", [0.7, 1.3]),
        ("dr", "joint_kp_scale", (True, 1.4)),
        ("dr", "joint_kp_scale", (1.0, float("inf"))),
        ("dr", "joint_damping_scale", (-1.0, 1.0)),
        ("dr", "joint_damping_scale", (1.4, 0.7)),
        ("dr", "joint_damping_scale", (float("nan"), 1.0)),
        ("dr", "joint_qpos_noise_std", -0.001),
        ("dr", "joint_qpos_noise_std", True),
        ("dr", "joint_qpos_noise_std", False),
        ("dr", "joint_qpos_noise_std", float("inf")),
        ("dr", "joint_qpos_noise_std", float("nan")),
    ],
)
def test_env_rejects_invalid_servo_config(section: str, name: str, value: object) -> None:
    cfg = load_config()
    bad = replace(cfg, **{section: replace(getattr(cfg, section), **{name: value})})
    with pytest.raises(ValueError, match=name):
        SO101BowlingEnv(bad)


@pytest.mark.parametrize("delay", [0, 2])
def test_reset_clips_out_of_bounds_home_ctrl_to_cmd_target(delay: int) -> None:
    cfg = load_config()
    oob_home = {**cfg.robot.home_qpos, "shoulder_pan": 3.0, "wrist_flex": -3.0}
    env = SO101BowlingEnv(
        replace(
            cfg,
            robot=replace(cfg.robot, home_qpos=oob_home),
            dr=replace(cfg.dr, action_delay_steps_range=(delay, delay)),
        ),
        dr=True,
    )
    env.reset(seed=0)
    actuators = env.ids.active_actuator_ids
    np.testing.assert_array_equal(env.data.ctrl[actuators], env._cmd_target)
    zero = np.zeros(4, dtype=np.float32)
    env.step(zero)
    np.testing.assert_array_equal(env.data.ctrl[actuators], env._cmd_target)
    np.testing.assert_array_equal(env._prev_delta, np.zeros(4))


def test_obs_layouts_and_actor_isolation_from_privileged_state() -> None:
    env = SO101BowlingEnv(dr=True)
    env.reset(seed=0)
    prev_q = env._prev_q_obs.copy()
    init_ball_xy = env._init_ball_xy.copy()
    prev_ball = env._prev_ball_pos.copy()
    obs = env.step(np.array((0.3, 0.2, -0.2, 0.1), dtype=np.float32))[0]
    ids, data = env.ids, env.data
    q_actor = env._prev_q_obs.copy()
    qd_actor = (q_actor - prev_q) / env._control_dt
    prev_delta = env._prev_delta / env.max_action_rad
    paddle = data.site_xpos[ids.gripper_site_id]
    ball = data.xpos[ids.ball_body_id]
    ball_vel = data.qvel[ids.ball_joint_qvel_addr : ids.ball_joint_qvel_addr + 3]
    ball_vel_actor = (ball - prev_ball) / env._control_dt
    ball_disp_xy = ball[:2] - init_ball_xy
    ball_to_paddle = ball - paddle
    pins = data.xpos[ids.pin_body_ids]
    head_to_ball = pins[0, :2] - ball[:2]
    rack_to_ball = pins[:, :2].mean(axis=0) - ball[:2]
    remaining = 1.0 - env._control_dt / env.delivery_timeout_s

    actor = np.concatenate((
        q_actor,
        qd_actor,
        prev_delta,
        paddle,
        ball,
        ball_vel_actor,
        ball_disp_xy,
        ball_to_paddle,
        pins[:, :2].ravel(),
        head_to_ball,
        rack_to_ball,
        [remaining],
    )).astype(np.float32)
    critic = np.concatenate((
        data.qpos[ids.active_qpos_addrs],
        data.qvel[ids.active_qvel_addrs],
        prev_delta,
        paddle,
        ball,
        ball_vel,
        pins.ravel(),
        data.xmat[ids.pin_body_ids, 2::3].ravel(),
        rack_to_ball,
        env.scorer.critic_state(remaining),
        env._dr_params,
    )).astype(np.float32)
    assert actor.shape == (ACTOR_OBS_DIM,) and critic.shape == (CRITIC_OBS_DIM,)
    assert np.array_equal(obs["actor"], actor)
    assert np.array_equal(obs["critic"], critic)

    base = env._observation(q_actor, qd_actor)
    snap, scorer = env._last_snapshot, env.scorer
    data.qpos[ids.active_qpos_addrs] += 1.0
    data.qvel[ids.active_qvel_addrs] += 1.0
    snap.ball_vel[:] += 1.0
    snap.pin_up_vectors[:] += 1.0
    scorer.max_contact_fwd_disp += 1.0
    scorer.pin_peak_tilt_deg = scorer.pin_peak_tilt_deg + 30.0
    scorer.pin_impacted = ~scorer.pin_impacted
    env._dr_params += 1.0
    # One phase switch flips only two one-hot entries, so accumulate changes over every phase.
    changed = np.zeros(CRITIC_OBS_DIM, dtype=bool)
    for phase in DeliveryPhase:
        scorer.phase = phase
        mutated = env._observation(q_actor, qd_actor)
        assert mutated["actor"].tobytes() == base["actor"].tobytes()
        changed |= mutated["critic"] != base["critic"]
    # qpos/qvel, ball_vel, pin up vectors, scorer state except remaining time, and DR parameters.
    privileged = [*range(8), *range(18, 21), *range(30, 39), *range(41, 45), 46, *range(47, 69)]
    assert np.flatnonzero(changed).tolist() == privileged


def test_critic_dr_params_are_nominal_without_dr_and_match_randomized_model() -> None:
    cfg = load_config()
    env = SO101BowlingEnv(replace(cfg, dr=replace(cfg.dr, action_delay_steps_range=(2, 2))), dr=False)
    ids = env.ids
    bodies = [ids.ball_body_id, *ids.pin_body_ids]
    pad, desk = ids.pad_pair_ids[0], ids.desk_pair_ids[0]
    aids, dofs = ids.active_actuator_ids, ids.active_qvel_addrs

    obs = env.reset(seed=1)[0]
    mass = env.model.body_mass[bodies].copy()
    friction = env.model.pair_friction.copy()
    gain = env.model.actuator_gainprm[aids, 0].copy()
    damping = env.model.dof_damping[dofs].copy()
    np.testing.assert_allclose(mass, [cfg.ball.mass, *[cfg.pin.mass] * 3])
    nominal = np.concatenate((mass, np.ones(11), [0.0])).astype(np.float32)
    assert nominal.shape == (16,)
    assert np.array_equal(obs["critic"][-16:], nominal)

    env.dr_enabled = True
    obs = env.reset(seed=1)[0]
    model = env.model
    sampled = np.concatenate((
        model.body_mass[bodies],
        [
            model.pair_friction[pad, 0] / friction[pad, 0],
            model.pair_friction[pad, 3] / friction[pad, 3],
            model.pair_friction[desk, 3] / friction[desk, 3],
        ],
        model.actuator_gainprm[aids, 0] / gain,
        model.dof_damping[dofs] / damping,
        [2.0],
    ))
    np.testing.assert_allclose(obs["critic"][-16:], sampled, rtol=1e-6)
    assert not np.any(np.isclose(obs["critic"][-16:], nominal))
    stepped = env.step(np.zeros(4, dtype=np.float32))[0]
    assert np.array_equal(stepped["critic"][-16:], obs["critic"][-16:])

    env.dr_enabled = False
    assert np.array_equal(env.reset(seed=1)[0]["critic"][-16:], nominal)


def test_asymmetric_actor_critic_shapes_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from train import _sync_rollout_model

    torch.manual_seed(0)
    model = ActorCritic(ACTOR_OBS_DIM, 4, hidden=64, critic_obs_dim=CRITIC_OBS_DIM)
    assert model.actor.net[0].weight.shape == (64, 37)
    assert model.actor.mean.weight.shape == (4, 64)
    assert model.critic[0].weight.shape == (64, 69)
    assert model.critic[-1].weight.shape == (1, 64)
    assert ActorCritic(ACTOR_OBS_DIM, 4, hidden=64).critic[0].in_features == 37

    actor_x, critic_x = torch.randn(5, ACTOR_OBS_DIM), torch.randn(5, CRITIC_OBS_DIM)
    with torch.no_grad():
        action, logp, ent, val = model.get_action_and_value(actor_x, critic_x)
        assert action.shape == (5, 4)
        assert logp.shape == ent.shape == val.shape == (5,)
        assert torch.equal(model.value(critic_x), val)

        _, logp2, ent2, val2 = model.get_action_and_value(actor_x, torch.randn(5, CRITIC_OBS_DIM), action)
        assert torch.equal(logp2, logp) and torch.equal(ent2, ent)
        assert not torch.allclose(val2, val)

        mirror = ActorCritic(ACTOR_OBS_DIM, 4, hidden=64, critic_obs_dim=CRITIC_OBS_DIM)
        _sync_rollout_model(mirror, model)
        assert not mirror.training
        _, m_logp, _, m_val = mirror.get_action_and_value(actor_x, critic_x, action)
        assert torch.equal(m_logp, logp) and torch.equal(m_val, val)


def _fresh_state(actor_dim: int = ACTOR_OBS_DIM) -> tuple:
    model = ActorCritic(actor_dim, 4, hidden=16, critic_obs_dim=CRITIC_OBS_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    return model, opt, RunningObsNorm(actor_dim), RunningObsNorm(CRITIC_OBS_DIM)


def _save_ckpt(path: Path, actor_dim: int = ACTOR_OBS_DIM) -> ActorCritic:
    """Checkpoint with deliberately different actor and critic normalizer statistics."""
    model, opt, actor_norm, critic_norm = _fresh_state(actor_dim)
    actor_norm.mean[:], actor_norm.var[:], actor_norm.count = 2.5, 9.0, 1e6
    critic_norm.mean[:], critic_norm.var[:], critic_norm.count = -1.5, 4.0, 2e6
    save_checkpoint(
        path, model, opt, actor_norm, critic_norm, actor_dim, CRITIC_OBS_DIM, 4,
        {"hidden": 16}, 64, (1.0, 0.0, 2.0),
    )
    return model


def test_resume_restores_weights_and_separate_normalizers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from train import PPOConfig, train

    src, out = tmp_path / "src.pt", tmp_path / "resumed.pt"
    saved = _save_ckpt(src)
    stats = (("", 37, 2.5, 9.0, 1e6), ("critic_", 69, -1.5, 4.0, 2e6))

    model, opt, actor_norm, critic_norm = _fresh_state()
    restored = load_resume_checkpoint(src, model, opt, actor_norm, critic_norm, "cpu")
    assert restored == (64, (1.0, 0.0, 2.0))
    for norm, (_, dim, mean, var, count) in zip((actor_norm, critic_norm), stats):
        assert norm.mean.shape == (dim,) and norm.mean.dtype == np.float64
        assert np.all(norm.mean == mean) and np.all(norm.var == var) and norm.count == count
    for key, weight in saved.state_dict().items():
        assert torch.equal(model.state_dict()[key], weight)

    actor, mean, std = load_actor(src)
    assert not actor.training and mean.dtype == std.dtype == np.float32
    assert np.all(mean == 2.5) and np.all(std == 3.0)
    for key, weight in saved.actor.state_dict().items():
        assert torch.equal(actor.state_dict()[key], weight)

    # No steps remain, so the trainer only folds the reset observation into each normalizer.
    train(
        PPOConfig(
            resume=str(src), out=str(out), total_steps=64, rollout_steps=64, hidden=16, eval_every=0, device="cpu"
        )
    )
    dst = torch.load(out, map_location="cpu", weights_only=True)
    _assert_asymmetric_payload(dst)
    assert dst["global_step"] == 64 and dst["best_score"] == [1.0, 0.0, 2.0]
    for prefix, dim, mean, var, count in stats:
        torch.testing.assert_close(dst[f"{prefix}obs_mean"], torch.full((dim,), mean), rtol=0, atol=1e-3)
        torch.testing.assert_close(dst[f"{prefix}obs_var"], torch.full((dim,), var), rtol=0, atol=1e-2)
        assert dst[f"{prefix}obs_count"] == pytest.approx(count + 1)
    for key, weight in saved.critic.state_dict().items():
        assert torch.equal(dst["critic_state_dict"][key], weight)


def test_best_checkpoint_ranks_strike_then_pins_then_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import train as train_script

    # Each evaluation is (det_ret, touch, legal, pins, strike); ranked by (strike, pins, det_ret).
    results = iter([
        (10.0, 1.0, 1.0, 1.0, 0.2),  # first evaluation is the best so far
        (50.0, 1.0, 1.0, 3.0, 0.1),  # higher return and pins, but lower strike rate
        (-5.0, 1.0, 1.0, 2.0, 0.2),  # strike ties, higher pins wins despite lower return
        (-4.0, 1.0, 1.0, 2.0, 0.2),  # strike and pins tie, higher return wins
        (-4.0, 1.0, 1.0, 2.0, 0.2),  # exact tie
    ])
    monkeypatch.setattr(train_script, "_evaluate_greedy", lambda *_: next(results))
    best_saves: list[tuple] = []
    real_save = train_script.save_checkpoint

    def spy(path: Path, *args: object) -> None:
        if path.name == "ppo_best.pt":
            best_saves.append(args[-2:])  # (global_step, best_score)
        real_save(path, *args)

    monkeypatch.setattr(train_script, "save_checkpoint", spy)
    cfg = train_script.PPOConfig(
        out=str(tmp_path / "ppo.pt"), total_steps=320, rollout_steps=64, epochs=1, batch_size=32,
        eval_every=64, save_every=0, hidden=16, device="cpu",
    )
    train_script.train(cfg)
    assert best_saves == [(64, (0.2, 1.0, 10.0)), (192, (0.2, 2.0, -5.0)), (256, (0.2, 2.0, -4.0))]
    final = torch.load(cfg.out, map_location="cpu", weights_only=True)
    assert final["best_score"] == [0.2, 2.0, -4.0]

    # The best score survives resume: lower strike rate never replaces it.
    results = iter([(100.0, 1.0, 1.0, 3.0, 0.1)])
    best_saves.clear()
    train_script.train(replace(cfg, resume=str(tmp_path / "ppo_best.pt")))
    assert best_saves == []


@pytest.mark.parametrize("version", [None, 1, 2])
def test_checkpoint_loaders_reject_other_obs_layouts(tmp_path: Path, version: int | None) -> None:
    path = tmp_path / "ckpt.pt"
    _save_ckpt(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload.pop("obs_layout_version")
    if version is not None:
        payload["obs_layout_version"] = version
    torch.save(payload, path)

    with pytest.raises(ValueError, match="obs_layout_version"):
        load_actor(path)
    with pytest.raises(ValueError, match="obs_layout_version"):
        load_resume_checkpoint(path, *_fresh_state(), "cpu")


def test_checkpoint_loaders_validate_dims_stats_and_best_score(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.pt"
    _save_ckpt(path)
    good = torch.load(path, map_location="cpu", weights_only=True)

    def corrupt(**changes: object) -> Path:
        torch.save({**good, **changes}, path)
        return path

    nan = float("nan")
    for changes in (
        {"obs_std": torch.zeros(37)},
        {"obs_std": torch.full((37,), nan)},
        {"obs_mean": torch.full((37,), nan)},
        {"obs_mean": torch.zeros(36)},
    ):
        with pytest.raises(ValueError, match="obs_mean/obs_std"):
            load_actor(corrupt(**changes))

    model, opt, actor_norm, critic_norm = _fresh_state()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for changes in (
        {"obs_dim": 36},
        {"critic_obs_dim": 53},
        {"obs_var": torch.full((37,), nan)},
        {"critic_obs_mean": torch.zeros(37)},
        {"critic_obs_var": torch.full((69,), float("inf"))},
        {"critic_obs_count": nan},
    ):
        with pytest.raises(ValueError, match="Cannot resume"):
            load_resume_checkpoint(corrupt(**changes), model, opt, actor_norm, critic_norm, "cpu")
    # Rejected checkpoints leave the model and both normalizers untouched.
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
    assert np.all(actor_norm.mean == 0.0) and np.all(critic_norm.mean == 0.0)

    unset = (-float("inf"),) * 3
    for best in (None, 5.0, [1.0, 2.0], [1.0, nan, 2.0], ["a", "b", "c"]):
        assert load_resume_checkpoint(corrupt(best_score=best), *_fresh_state(), "cpu")[1] == unset
    del good["best_score"]
    assert load_resume_checkpoint(corrupt(), *_fresh_state(), "cpu")[1] == unset


def test_eval_rejects_wrong_actor_dim_before_viewer_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import eval as eval_script

    wide = tmp_path / "wide.pt"
    _save_ckpt(wide, actor_dim=CRITIC_OBS_DIM)
    # Any viewer import would now fail with ImportError instead of the expected ValueError.
    monkeypatch.setitem(sys.modules, "mujoco.viewer", None)
    with pytest.raises(ValueError, match="actor observations"):
        eval_script.evaluate(eval_script.parse_args(["--checkpoint", str(wide), "--gui"]))


def test_pin_rack_knockdown_and_contact_properties() -> None:
    env = SO101BowlingEnv(dr=False)
    m, d, ids = env.model, env.data, env.ids

    for gid in ids.pusher_geom_ids:
        assert m.geom_priority[gid] == 1
        np.testing.assert_allclose(m.geom_solref[gid], [0.005, 1.0])
        assert m.geom_friction[gid, 0] == pytest.approx(0.30)

    belly_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pin_0_col_belly")
    for gid in (ids.ball_geom_id, belly_gid):
        np.testing.assert_allclose(m.geom_solref[gid], [0.004, 0.45])
        assert m.geom_friction[gid, 0] == pytest.approx(0.18)

    desk_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "desk_front")
    assert m.geom_condim[desk_gid] == 3
    np.testing.assert_allclose(m.geom_solref[desk_gid], [0.006, 1.0])

    for pid in (*ids.pad_pair_ids, *ids.desk_pair_ids):
        np.testing.assert_allclose(m.pair_solref[pid], [0.006, 1.0])

    ba, bv = ids.ball_joint_qpos_addr, ids.ball_joint_qvel_addr
    for v, min_fallen in ((0.25, 1), (0.50, 3)):
        env.reset(seed=0)
        d.qpos[ba : ba + 3] = [0.48, 0.0, env.cfg.ball.radius]
        d.qvel[bv : bv + 6] = [v, 0.0, 0.0, 0.0, v / env.cfg.ball.radius, 0.0]
        mujoco.mj_forward(m, d)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        tilts = np.degrees(np.arccos(np.clip(d.xmat[ids.pin_body_ids, 8], -1.0, 1.0)))
        fallen = int(np.sum((tilts > env.cfg.delivery.full_fall_tilt_deg) | (d.xpos[ids.pin_body_ids, 2] < env.cfg.delivery.off_table_z_m)))
        assert fallen >= min_fallen, (v, fallen, tilts)


def test_actor_kinematic_features_velocity_disp_and_purity() -> None:
    env = SO101BowlingEnv(dr=False)
    obs0, _ = env.reset(seed=0)
    snap0 = env._last_snapshot
    assert np.array_equal(obs0["actor"][18:21], np.zeros(3, dtype=np.float32))
    assert np.array_equal(obs0["actor"][21:23], np.zeros(2, dtype=np.float32))
    assert np.array_equal(obs0["actor"][23:26], (snap0.ball_pos - snap0.paddle_pos).astype(np.float32))
    assert np.array_equal(obs0["actor"][26:32], snap0.pin_positions[:, :2].ravel().astype(np.float32))
    assert np.array_equal(obs0["actor"][32:34], (snap0.pin_positions[0, :2] - snap0.ball_pos[:2]).astype(np.float32))
    assert np.array_equal(
        obs0["actor"][34:36], (snap0.pin_positions[:, :2].mean(axis=0) - snap0.ball_pos[:2]).astype(np.float32)
    )

    def assert_obs_pure() -> None:
        q = env._prev_q_obs.copy()
        qd = np.zeros(4, dtype=np.float64)
        prev_ball = env._prev_ball_pos.copy()
        last_vel = env._last_ball_vel_actor.copy()
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        a = env._observation(q, qd)
        b = env._observation(q, qd)
        assert all(np.array_equal(a[k], b[k]) for k in ("actor", "critic"))
        assert np.array_equal(env._prev_ball_pos, prev_ball)
        assert np.array_equal(env._last_ball_vel_actor, last_vel)
        assert np.array_equal(env.data.qpos, qpos) and np.array_equal(env.data.qvel, qvel)

    assert_obs_pure()

    # Impart small ball velocity well within the 0.015 m pre-touch displacement threshold.
    bv = env.ids.ball_joint_qvel_addr
    env.data.qvel[bv : bv + 2] = [0.05, -0.02]
    init_ball_xy = env._init_ball_xy.copy()
    prev_ball_pos = env._prev_ball_pos.copy()
    zero = np.zeros(4, dtype=np.float32)
    for _ in range(4):
        obs, _, terminated, _, _ = env.step(zero)
        assert not terminated
        snap = env._last_snapshot
        ball_pos = snap.ball_pos
        pins_xy = snap.pin_positions[:, :2]
        assert np.array_equal(obs["actor"][18:21], ((ball_pos - prev_ball_pos) / env._control_dt).astype(np.float32))
        assert np.array_equal(obs["actor"][21:23], (ball_pos[:2] - init_ball_xy).astype(np.float32))
        assert np.array_equal(obs["actor"][23:26], (ball_pos - snap.paddle_pos).astype(np.float32))
        assert np.array_equal(obs["actor"][26:32], pins_xy.ravel().astype(np.float32))
        assert np.array_equal(obs["actor"][32:34], (pins_xy[0] - ball_pos[:2]).astype(np.float32))
        assert np.array_equal(obs["actor"][34:36], (pins_xy.mean(axis=0) - ball_pos[:2]).astype(np.float32))
        prev_ball_pos = ball_pos.copy()

    assert np.any(obs["actor"][18:20] != 0.0)
    assert np.any(obs["actor"][21:23] != 0.0)
    assert_obs_pure()

    obs_reset, _ = env.reset(seed=0)
    assert np.array_equal(obs_reset["actor"][18:21], np.zeros(3, dtype=np.float32))
    assert np.array_equal(obs_reset["actor"][21:23], np.zeros(2, dtype=np.float32))


def test_separate_actor_critic_grad_clipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import train as train_script

    def grad_norm(params) -> float:
        sq = sum(float(p.grad.detach().pow(2).sum()) for p in params if p.grad is not None)
        return float(np.sqrt(sq))

    torch.manual_seed(0)
    model = ActorCritic(ACTOR_OBS_DIM, 4, hidden=16, critic_obs_dim=CRITIC_OBS_DIM)
    actor_x = torch.randn(16, ACTOR_OBS_DIM)
    critic_x = torch.randn(16, CRITIC_OBS_DIM)
    actions = torch.randn(16, 4)

    _, logp, _, val = model.get_action_and_value(actor_x, critic_x, actions)
    loss = -logp.mean() + 0.5 * ((val - 1000.0) ** 2).mean()
    model.zero_grad()
    loss.backward()
    unclipped_actor = grad_norm(model.actor.parameters())
    assert unclipped_actor > 0.0
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    joint_actor = grad_norm(model.actor.parameters())

    _, logp2, _, val2 = model.get_action_and_value(actor_x, critic_x, actions)
    loss2 = -logp2.mean() + 0.5 * ((val2 - 1000.0) ** 2).mean()
    model.zero_grad()
    loss2.backward()
    torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
    torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
    sep_actor = grad_norm(model.actor.parameters())
    sep_critic = grad_norm(model.critic.parameters())

    assert sep_actor == pytest.approx(min(unclipped_actor, 0.5), rel=1e-5, abs=1e-6)
    assert sep_critic == pytest.approx(0.5, rel=1e-5, abs=1e-6)
    assert sep_actor > 10.0 * joint_actor

    calls: list[tuple[frozenset[int], float]] = []
    real_clip = train_script.nn.utils.clip_grad_norm_

    def spy_clip(parameters, max_norm: float, *args: object, **kwargs: object):
        params = list(parameters)
        calls.append((frozenset(id(p) for p in params), float(max_norm)))
        return real_clip(params, max_norm, *args, **kwargs)

    monkeypatch.setattr(train_script.nn.utils, "clip_grad_norm_", spy_clip)
    cfg = train_script.PPOConfig(
        out=str(tmp_path / "ppo_clip.pt"),
        total_steps=64,
        rollout_steps=64,
        batch_size=64,
        hidden=16,
        eval_every=0,
        save_every=0,
        num_envs=1,
        device="cpu",
    )
    train_script.train(cfg)

    assert len(calls) == 2 * cfg.epochs
    actor_groups = {ids for ids, _ in calls[0::2]}
    critic_groups = {ids for ids, _ in calls[1::2]}
    assert len(actor_groups) == 1 and len(critic_groups) == 1
    actor_ids = next(iter(actor_groups))
    critic_ids = next(iter(critic_groups))
    assert actor_ids.isdisjoint(critic_ids)
    assert len(actor_ids) == 7 and len(critic_ids) == 6
    assert all(max_norm == pytest.approx(cfg.max_grad_norm) for _, max_norm in calls)

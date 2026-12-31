"""Focused tests for the asymmetric off-policy building blocks and the SAC / TD3 trainer scripts."""

from __future__ import annotations

import inspect
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from so101_bowling import ACTOR_OBS_DIM, CRITIC_OBS_DIM, OBS_LAYOUT_VERSION
from so101_bowling.algos import (
    AsymmetricReplayBuffer,
    DeterministicActor,
    SquashedActor,
    TwinQCritic,
    load_offpolicy_actor,
    load_offpolicy_resume,
    make_env,
    make_vector_env,
    norm_tensors,
    normalize_t,
    resolve_next_obs,
    save_offpolicy_checkpoint,
)
from so101_bowling.config import load_config
from so101_bowling.policy import Actor, RunningObsNorm, load_any_actor

REPO_ROOT = Path(__file__).resolve().parents[1]
ACT_DIM = 4


def _run(script: str, *args: object) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    # Make the subprocess import this checkout's package even if another editable install exists.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")]))
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / script), *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)


def _tiny_buffer(capacity: int, n: int, start: int = 0) -> tuple[AsymmetricReplayBuffer, dict[str, np.ndarray]]:
    buf = AsymmetricReplayBuffer(capacity, 3, 5, 2)
    ids = np.arange(start, start + n, dtype=np.float32)
    batch = {
        "obs_a": np.repeat(ids[:, None], 3, axis=1),
        "obs_c": np.repeat(ids[:, None], 5, axis=1),
        "act": np.repeat(ids[:, None], 2, axis=1),
        "rew": ids,
        "next_obs_a": np.repeat(ids[:, None] + 0.5, 3, axis=1),
        "next_obs_c": np.repeat(ids[:, None] + 0.5, 5, axis=1),
        "done": (ids % 2 == 0),
    }
    buf.add_batch(*batch.values())
    return buf, batch


# --------------------------------------------------------------------------------------
# Replay buffer
# --------------------------------------------------------------------------------------
def test_replay_buffer_wraps_and_samples_typed_tensors() -> None:
    buf, _ = _tiny_buffer(capacity=5, n=3)
    assert (buf.ptr, buf.size) == (3, 3)
    ids = np.arange(3, 7, dtype=np.float32)
    buf.add_batch(
        np.repeat(ids[:, None], 3, axis=1), np.repeat(ids[:, None], 5, axis=1), np.repeat(ids[:, None], 2, axis=1),
        ids, np.repeat(ids[:, None] + 0.5, 3, axis=1), np.repeat(ids[:, None] + 0.5, 5, axis=1), ids % 2 == 0,
    )
    assert (buf.ptr, buf.size) == (2, 5)
    # Slots 3,4 hold ids 3,4; slots 0,1 were overwritten with ids 5,6; slot 2 keeps id 2.
    np.testing.assert_array_equal(buf.rew, [5.0, 6.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(buf.obs_a[:, 0], buf.rew)
    np.testing.assert_array_equal(buf.next_obs_c[:, 0], buf.rew + 0.5)

    batch = buf.sample(7, np.random.default_rng(0), "cpu")
    assert batch["obs_a"].shape == (7, 3) and batch["obs_c"].shape == (7, 5) and batch["act"].shape == (7, 2)
    for key in ("obs_a", "obs_c", "act", "rew", "next_obs_a", "next_obs_c"):
        assert batch[key].dtype == torch.float32
    assert batch["done"].dtype == torch.bool
    # Rows stay aligned and `done` follows the id parity.
    ids_s = batch["rew"]
    assert torch.equal(batch["obs_a"][:, 0], ids_s)
    assert torch.equal(batch["done"], (ids_s % 2 == 0))


def test_replay_buffer_oversized_add_keeps_newest_and_empty_sample_raises() -> None:
    buf, _ = _tiny_buffer(capacity=4, n=10)
    assert buf.size == 4 and buf.ptr == 0
    assert sorted(buf.rew.tolist()) == [6.0, 7.0, 8.0, 9.0]
    with pytest.raises(ValueError):
        AsymmetricReplayBuffer(4, 3, 5, 2).sample(1, np.random.default_rng(0))


def test_buffer_keeps_raw_obs_and_batch_normalization_tracks_current_stats() -> None:
    buf, _ = _tiny_buffer(capacity=8, n=8)
    norm = RunningObsNorm(3)
    batch = buf.sample(4, np.random.default_rng(0))
    before = normalize_t(batch["obs_a"], *norm_tensors(norm, "cpu"))
    norm.update(np.full((16, 3), 50.0))
    after = normalize_t(batch["obs_a"], *norm_tensors(norm, "cpu"))
    np.testing.assert_array_equal(buf.obs_a[:, 0], np.arange(8, dtype=np.float32))  # raw, never rewritten
    assert not torch.allclose(before, after)
    assert after.abs().max() <= 10.0


# --------------------------------------------------------------------------------------
# SAME_STEP final_obs handling
# --------------------------------------------------------------------------------------
def test_resolve_next_obs_recovers_terminal_successor_from_real_rollout() -> None:
    envs = make_vector_env(1, dr=False)
    ref = make_env(dr=False)
    try:
        envs.reset(seed=[0])
        ref.reset(seed=0)
        zero = np.zeros((1, ACT_DIM), dtype=np.float32)
        for t in range(200):
            raw_next, _, term, trunc, infos = envs.step(zero)
            ref_obs, _, ref_term, ref_trunc, _ = ref.step(zero[0])
            done = np.logical_or(term, trunc)
            next_a, next_c = resolve_next_obs(raw_next, infos, done)
            if not done[0]:
                np.testing.assert_array_equal(next_a[0], raw_next["actor"][0])
                continue
            assert ref_term or ref_trunc
            # The recovered successor is the true terminal obs, not the autoreset obs in raw_next.
            np.testing.assert_allclose(next_a[0], ref_obs["actor"], atol=1e-6)
            np.testing.assert_allclose(next_c[0], ref_obs["critic"], atol=1e-6)
            assert next_a.dtype == next_c.dtype == np.float32
            assert not np.allclose(next_a[0], raw_next["actor"][0])
            assert not np.allclose(next_c[0], raw_next["critic"][0])
            return
        pytest.fail("episode never finished")
    finally:
        envs.close()
        ref.close()


def test_resolve_next_obs_layouts_and_missing_final_obs() -> None:
    raw = {"actor": np.zeros((3, 2), np.float32), "critic": np.zeros((3, 4), np.float32)}
    done = np.array([False, True, True])
    per_env = np.empty(3, dtype=object)
    per_env[1] = {"actor": np.array([1.0, 1.0]), "critic": np.array([2.0] * 4)}
    per_env[2] = {"actor": np.array([3.0, 3.0]), "critic": np.array([4.0] * 4)}
    infos = {"final_obs": per_env, "_final_obs": done}
    next_a, next_c = resolve_next_obs(raw, infos, done)
    np.testing.assert_array_equal(next_a, [[0, 0], [1, 1], [3, 3]])
    np.testing.assert_array_equal(next_c[:, 0], [0, 2, 4])
    assert not raw["actor"].any()  # input untouched

    columnar = {
        "final_obs": {"actor": np.arange(6, dtype=np.float32).reshape(3, 2), "critic": np.ones((3, 4))},
        "_final_obs": done,
    }
    next_a, _ = resolve_next_obs(raw, columnar, done)
    np.testing.assert_array_equal(next_a[1], [2.0, 3.0])

    with pytest.raises(RuntimeError, match="final_obs"):
        resolve_next_obs(raw, {}, done)


# --------------------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("actor_cls", [SquashedActor, DeterministicActor])
def test_actor_act_matches_deployment_interface(actor_cls: type) -> None:
    assert inspect.signature(actor_cls.act) == inspect.signature(Actor.act)
    torch.manual_seed(0)
    actor = actor_cls(ACTOR_OBS_DIM, ACT_DIM, hidden=32).eval()
    rng = np.random.default_rng(0)
    obs = rng.normal(size=ACTOR_OBS_DIM).astype(np.float32)
    mean, std = rng.normal(size=ACTOR_OBS_DIM), np.abs(rng.normal(size=ACTOR_OBS_DIM)) + 0.5

    a1 = actor.act(obs, mean, std)
    a2 = actor.act(obs, mean, std, deterministic=True)
    assert isinstance(a1, np.ndarray) and a1.shape == (ACT_DIM,)
    assert np.all(np.abs(a1) <= 1.0) and np.isfinite(a1).all()
    np.testing.assert_array_equal(a1, a2)

    # Observations are clipped to [-10, 10] after normalization, so a huge outlier equals the clip.
    huge, clipped = obs.copy(), obs.copy()
    huge[0], clipped[0] = 1e9, mean[0] + 10.0 * std[0]
    np.testing.assert_allclose(actor.act(huge, mean, std), actor.act(clipped, mean, std), atol=1e-6)

    x = torch.from_numpy(np.clip((obs - mean) / std, -10, 10).astype(np.float32))[None]
    with torch.no_grad():
        expected = torch.tanh(actor(x)[0]) if actor_cls is SquashedActor else actor(x)
    np.testing.assert_allclose(a1, expected[0].numpy(), atol=1e-6)


def test_squashed_actor_stochastic_act_and_logp_matches_change_of_variables() -> None:
    torch.manual_seed(1)
    actor = SquashedActor(ACTOR_OBS_DIM, ACT_DIM, hidden=32)
    obs = np.zeros(ACTOR_OBS_DIM, dtype=np.float32)
    zeros, ones = np.zeros(ACTOR_OBS_DIM), np.ones(ACTOR_OBS_DIM)
    samples = np.stack([actor.act(obs, zeros, ones, deterministic=False) for _ in range(8)])
    assert samples.std(axis=0).min() > 0.0 and np.abs(samples).max() <= 1.0

    x = torch.randn(16, ACTOR_OBS_DIM)
    torch.manual_seed(2)
    action, logp = actor.sample_and_logp(x)
    assert action.shape == (16, ACT_DIM) and logp.shape == (16,)
    assert action.abs().max() < 1.0 and torch.isfinite(logp).all()
    # Independent reference: log N(u) - sum log(1 - tanh(u)^2), with u = atanh(action).
    mean, log_std = actor(x)
    u = torch.atanh(action.double().clamp(-1 + 1e-12, 1 - 1e-12))
    ref = torch.distributions.Normal(mean.double(), log_std.double().exp()).log_prob(u)
    ref = (ref - torch.log1p(-action.double() ** 2 + 1e-30)).sum(-1)
    torch.testing.assert_close(logp.double(), ref, atol=1e-3, rtol=1e-3)
    assert float(log_std.min().detach()) >= -5.0 and float(log_std.max().detach()) <= 2.0
    action.sum().backward()  # rsample keeps the graph
    assert actor.mean.weight.grad is not None


def test_twin_q_critic_networks_are_isolated() -> None:
    torch.manual_seed(0)
    critic = TwinQCritic(CRITIC_OBS_DIM, ACT_DIM, hidden=32)
    assert critic.q1[0].in_features == critic.q2[0].in_features == CRITIC_OBS_DIM + ACT_DIM
    assert critic.q1[0].weight.shape == (32, CRITIC_OBS_DIM + ACT_DIM)
    obs, act = torch.randn(6, CRITIC_OBS_DIM), torch.rand(6, ACT_DIM)
    q1, q2 = critic(obs, act)
    assert q1.shape == q2.shape == (6,)
    assert not torch.allclose(q1, q2)  # independently initialized

    q1.mean().backward()
    assert all(p.grad is not None for p in critic.q1.parameters())
    assert all(p.grad is None for p in critic.q2.parameters())


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------
def _build_state(algo: str, hidden: int = 16):
    torch.manual_seed(0)
    actor_cls = SquashedActor if algo == "sac" else DeterministicActor
    actor, critic = actor_cls(ACTOR_OBS_DIM, ACT_DIM, hidden), TwinQCritic(CRITIC_OBS_DIM, ACT_DIM, hidden)
    critic_target = TwinQCritic(CRITIC_OBS_DIM, ACT_DIM, hidden)
    actor_target = actor_cls(ACTOR_OBS_DIM, ACT_DIM, hidden) if algo == "td3" else None
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    log_alpha = torch.tensor(math.log(0.3), requires_grad=True) if algo == "sac" else None
    alpha_opt = torch.optim.Adam([log_alpha], lr=1e-3) if algo == "sac" else None
    a_norm, c_norm = RunningObsNorm(ACTOR_OBS_DIM), RunningObsNorm(CRITIC_OBS_DIM)
    rng = np.random.default_rng(0)
    a_norm.update(rng.normal(1.0, 2.0, size=(32, ACTOR_OBS_DIM)))
    c_norm.update(rng.normal(-1.0, 3.0, size=(32, CRITIC_OBS_DIM)))
    # One real optimizer step so optimizer state is non-trivial.
    loss = critic(torch.randn(4, CRITIC_OBS_DIM), torch.rand(4, ACT_DIM))[0].sum()
    loss.backward()
    critic_opt.step()
    return dict(
        actor=actor, critic=critic, critic_target=critic_target, actor_target=actor_target, actor_opt=actor_opt,
        critic_opt=critic_opt, log_alpha=log_alpha, alpha_opt=alpha_opt, actor_norm=a_norm, critic_norm=c_norm,
    )


@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_offpolicy_checkpoint_roundtrip(algo: str, tmp_path: Path) -> None:
    s = _build_state(algo)
    path = tmp_path / "nested" / f"{algo}.pt"
    save_offpolicy_checkpoint(
        path, algo=algo, actor=s["actor"], critic=s["critic"], actor_opt=s["actor_opt"], critic_opt=s["critic_opt"],
        actor_norm=s["actor_norm"], critic_norm=s["critic_norm"], actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, cfg_dict={"hidden": 16}, global_step=1234,
        best_score=(0.5, 1.0, -2.0), critic_target=s["critic_target"], actor_target=s["actor_target"],
        log_alpha=s["log_alpha"], alpha_opt=s["alpha_opt"],
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)  # raises on non-tensor payloads
    required = {
        "algo", "obs_layout_version", "obs_dim", "critic_obs_dim", "act_dim", "actor_state_dict",
        "critic_state_dict", "critic_target_state_dict", "actor_opt_state_dict", "critic_opt_state_dict",
        "log_alpha", "alpha_opt_state_dict", "obs_mean", "obs_std", "obs_var", "obs_count", "critic_obs_mean",
        "critic_obs_std", "critic_obs_var", "critic_obs_count", "global_step", "best_score", "args",
    }
    assert required <= payload.keys()
    assert payload["algo"] == algo and payload["obs_layout_version"] == OBS_LAYOUT_VERSION
    assert (payload["obs_dim"], payload["critic_obs_dim"], payload["act_dim"]) == (37, 69, 4)
    assert payload["global_step"] == 1234 and payload["best_score"] == [0.5, 1.0, -2.0]
    assert payload["obs_mean"].shape == (37,) and payload["critic_obs_std"].shape == (69,)
    if algo == "sac":
        assert float(payload["log_alpha"]) == pytest.approx(math.log(0.3))
        assert payload["alpha_opt_state_dict"] is not None
    else:
        assert payload["log_alpha"] is None and "actor_target_state_dict" in payload

    actor, mean, std = load_offpolicy_actor(path)
    assert isinstance(actor, SquashedActor if algo == "sac" else DeterministicActor)
    assert not actor.training and mean.dtype == std.dtype == np.float32
    np.testing.assert_allclose(mean, s["actor_norm"].mean, rtol=1e-5)
    obs = np.random.default_rng(1).normal(size=ACTOR_OBS_DIM).astype(np.float32)
    np.testing.assert_allclose(actor.act(obs, mean, std), s["actor"].act(obs, mean, std), atol=1e-6)

    # Full resume restores everything into freshly constructed objects.
    fresh = _build_state(algo)
    for mod in (fresh["actor"], fresh["critic"], fresh["critic_target"], fresh["actor_target"]):
        if mod is not None:
            for p in mod.parameters():
                torch.nn.init.normal_(p)
    if fresh["log_alpha"] is not None:
        fresh["log_alpha"].data.fill_(0.0)
    fresh["actor_norm"].update(np.full((8, ACTOR_OBS_DIM), 100.0))
    step, best = load_offpolicy_resume(
        path, algo=algo, actor=fresh["actor"], critic=fresh["critic"], actor_opt=fresh["actor_opt"],
        critic_opt=fresh["critic_opt"], actor_norm=fresh["actor_norm"], critic_norm=fresh["critic_norm"],
        device="cpu", critic_target=fresh["critic_target"], actor_target=fresh["actor_target"],
        log_alpha=fresh["log_alpha"], alpha_opt=fresh["alpha_opt"],
    )
    assert step == 1234 and best == (0.5, 1.0, -2.0)
    for key in ("actor", "critic", "critic_target", "actor_target"):
        if s[key] is not None:
            for a, b in zip(s[key].parameters(), fresh[key].parameters()):
                torch.testing.assert_close(a, b)
    np.testing.assert_allclose(fresh["actor_norm"].mean, s["actor_norm"].mean, rtol=1e-5)
    assert fresh["critic_opt"].state_dict()["state"], "critic optimizer state restored"
    if algo == "sac":
        assert float(fresh["log_alpha"].detach()) == pytest.approx(math.log(0.3))


def test_offpolicy_resume_and_load_reject_mismatches(tmp_path: Path) -> None:
    s = _build_state("sac")
    path = tmp_path / "sac.pt"
    common = dict(
        algo="sac", actor=s["actor"], critic=s["critic"], actor_opt=s["actor_opt"], critic_opt=s["critic_opt"],
        actor_norm=s["actor_norm"], critic_norm=s["critic_norm"], actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM, act_dim=ACT_DIM, cfg_dict={"hidden": 16}, global_step=10,
        best_score=(float("nan"), 0.0, 0.0),
    )
    # obs_layout_version is taken from the caller (future 6-pin env), not hard-coded.
    save_offpolicy_checkpoint(path, **common, obs_layout_version=4, critic_target=s["critic_target"])
    assert load_offpolicy_actor(path)[1].shape == (ACTOR_OBS_DIM,)

    kwargs = dict(
        actor=s["actor"], critic=s["critic"], actor_opt=s["actor_opt"], critic_opt=s["critic_opt"],
        actor_norm=s["actor_norm"], critic_norm=s["critic_norm"], device="cpu",
    )
    with pytest.raises(ValueError, match="algo"):
        load_offpolicy_resume(path, algo="td3", obs_layout_version=4, **kwargs)
    with pytest.raises(ValueError, match="obs_layout_version"):
        load_offpolicy_resume(path, algo="sac", obs_layout_version=OBS_LAYOUT_VERSION, **kwargs)
    # A malformed (NaN) best_score resets instead of poisoning lexicographic comparison.
    _, best = load_offpolicy_resume(path, algo="sac", obs_layout_version=4, **kwargs)
    assert best == (-math.inf,) * 3

    bad = tmp_path / "bad.pt"
    torch.save({"algo": "ppo", "obs_layout_version": 3}, bad)
    with pytest.raises(ValueError, match="algo"):
        load_offpolicy_actor(bad)


# --------------------------------------------------------------------------------------
# CLI smoke + resume
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_train_cli_smoke_and_resume(algo: str, tmp_path: Path) -> None:
    script, config = f"train_{algo}.py", REPO_ROOT / "configs" / f"{algo}.yaml"
    common = [
        "--config", config, "--learning-starts", 64, "--batch-size", 32, "--hidden", 32, "--num-envs", 2,
        "--eval-every", 80, "--eval-episodes", 2, "--save-every", 80, "--buffer-size", 1000, "--device", "cpu",
    ]
    out = tmp_path / f"{algo}.pt"
    res = _run(script, *common, "--total-steps", 160, "--out", out)
    best, latest, step80 = (tmp_path / f"{algo}_{tag}.pt" for tag in ("best", "latest", "step_80"))
    assert all(p.exists() for p in (out, best, latest, step80)), res.stderr
    assert "EVAL" in res.stdout and "step=" in res.stdout

    final = torch.load(out, map_location="cpu", weights_only=True)
    assert final["algo"] == algo and final["global_step"] == 160
    assert (final["obs_dim"], final["critic_obs_dim"], final["act_dim"]) == (37, 69, 4)
    assert final["obs_layout_version"] == OBS_LAYOUT_VERSION and final["args"]["hidden"] == 32
    assert final["obs_count"] > 100 and all(np.isfinite(final["best_score"]))
    assert torch.load(best, map_location="cpu", weights_only=True)["global_step"] in (80, 160)
    assert load_offpolicy_actor(out)[0].act(np.zeros(37, np.float32), np.zeros(37), np.ones(37)).shape == (4,)

    resumed = tmp_path / f"{algo}_resumed.pt"
    _run(script, *common, "--resume", step80, "--total-steps", 240, "--out", resumed)
    payload = torch.load(resumed, map_location="cpu", weights_only=True)
    assert payload["global_step"] == 240 and payload["algo"] == algo
    # Normalizers resumed from step 80 and kept accumulating.
    assert payload["obs_count"] > torch.load(step80, map_location="cpu", weights_only=True)["obs_count"] + 150

    # Resuming a checkpoint of the other algorithm is rejected.
    other = "td3" if algo == "sac" else "sac"
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _run(
            f"train_{other}.py", "--config", REPO_ROOT / "configs" / f"{other}.yaml", "--resume", step80,
            "--total-steps", 8, "--num-envs", 1, "--hidden", 32, "--eval-every", 0, "--save-every", 0,
            "--device", "cpu", "--out", tmp_path / "wrong.pt",
        )
    assert "algo" in exc.value.stderr


def test_offpolicy_configs_match_dataclass_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from train_sac import SACConfig
    from train_td3 import TD3Config
    from so101_bowling import load_policy_config

    for cls, name in ((SACConfig, "sac"), (TD3Config, "td3")):
        assert load_policy_config(cls, REPO_ROOT / "configs" / f"{name}.yaml") == cls()
    assert SACConfig().total_steps == TD3Config().total_steps == 400_000
    assert gym.vector.AutoresetMode.SAME_STEP is not None


def test_sac_yaml_loads_tuned_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from so101_bowling import load_policy_config
    from train_sac import SACConfig

    cfg = load_policy_config(SACConfig, REPO_ROOT / "configs" / "sac.yaml")
    assert cfg.reward_scale == 0.2
    assert cfg.target_entropy_scale == 0.5
    assert cfg.init_alpha == 0.1
    assert cfg.utd == 0.5


_PPO_ARGS = ("--rollout-steps", 32, "--batch-size", 32, "--epochs", 1)
_OFFPOLICY_ARGS = ("--learning-starts", 16, "--batch-size", 8)


@pytest.mark.parametrize("script, extra", [
    ("train.py", _PPO_ARGS),
    ("train_ppo_history.py", _PPO_ARGS),
    ("train_sac.py", _OFFPOLICY_ARGS),
    ("train_td3.py", _OFFPOLICY_ARGS),
])
def test_every_trainer_stores_the_workspace_it_trained_in(tmp_path: Path, script: str, extra: tuple):
    """The real-robot bridge checks these values before motion, so each trainer has to write them."""
    ws, out = tmp_path / "ws.yaml", tmp_path / "p.pt"
    ws.write_text("robot: {max_action_rad: 0.08}\n")
    _run(
        script, *extra, "--total-steps", 32, "--num-envs", 1, "--hidden", 16, "--eval-every", 0,
        "--save-every", 0, "--device", "cpu", "--workspace-config", ws, "--out", out,
    )
    meta = load_any_actor(out)[3]
    assert meta["workspace"] == asdict(load_config(ws))
    assert meta["workspace"]["robot"]["max_action_rad"] == 0.08

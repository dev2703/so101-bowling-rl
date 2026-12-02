"""Shared building blocks for the asymmetric off-policy trainers (SAC and TD3).

The actor sees only the deployable observation; the critic sees the wider privileged one. The replay
buffer stores *raw* observations so that sampled batches are normalized with the current
``RunningObsNorm`` statistics rather than whatever the statistics were at collection time.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from so101_bowling.config import load_config
from so101_bowling.env import OBS_LAYOUT_VERSION, SO101BowlingEnv
from so101_bowling.policy import RunningObsNorm

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
OBS_CLIP = 10.0


# --------------------------------------------------------------------------------------
# Environment helpers
# --------------------------------------------------------------------------------------
def make_env(dr: bool, workspace_config: str = "") -> SO101BowlingEnv:
    """Top-level so AsyncVectorEnv workers can unpickle it under the spawn start method."""
    return SO101BowlingEnv(cfg=load_config(workspace_config or None), dr=dr)


def make_vector_env(num_envs: int, dr: bool, workspace_config: str = "") -> gym.vector.VectorEnv:
    env_fns = [partial(make_env, dr=dr, workspace_config=workspace_config) for _ in range(num_envs)]
    if num_envs > 1:
        return gym.vector.AsyncVectorEnv(
            env_fns, context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
    return gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def env_layout_version(env: Any) -> int:
    return int(getattr(env, "obs_layout_version", OBS_LAYOUT_VERSION))


def resolve_next_obs(
    raw_obs: Mapping[str, np.ndarray], infos: Mapping[str, Any], done: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """True successor observations of a vector step under ``AutoresetMode.SAME_STEP``.

    ``raw_obs`` already holds the *reset* observation for every env that finished, so the terminal
    successor has to be recovered from ``infos["final_obs"]`` (an object array holding one
    ``{"actor", "critic"}`` dict per env, valid where ``infos["_final_obs"]`` is True).
    """
    next_actor = np.array(raw_obs["actor"], dtype=np.float32, copy=True)
    next_critic = np.array(raw_obs["critic"], dtype=np.float32, copy=True)
    for i in np.flatnonzero(done):
        if "_final_obs" not in infos or not infos["_final_obs"][i]:
            raise RuntimeError(f"env {i} finished but infos has no final_obs; use AutoresetMode.SAME_STEP")
        final = infos["final_obs"]
        if isinstance(final, Mapping):  # columnar layout: {"actor": (N, d), "critic": (N, d)}
            next_actor[i] = np.asarray(final["actor"][i], dtype=np.float32)
            next_critic[i] = np.asarray(final["critic"][i], dtype=np.float32)
        else:  # per-env layout: object array of {"actor", "critic"} dicts
            next_actor[i] = np.asarray(final[i]["actor"], dtype=np.float32)
            next_critic[i] = np.asarray(final[i]["critic"], dtype=np.float32)
    return next_actor, next_critic


class EpisodeTracker:
    """Accumulates per-env returns and a rolling window of finished-episode outcomes."""

    def __init__(self, num_envs: int, window: int = 50) -> None:
        self.rets = np.zeros(num_envs, dtype=np.float64)
        self.count = 0
        self.recent: deque[tuple[float, bool, int, bool, bool]] = deque(maxlen=window)

    def update(self, reward: np.ndarray, done: np.ndarray, infos: Mapping[str, Any]) -> None:
        self.rets += reward
        for i in np.flatnonzero(done):
            if "_final_info" in infos and infos["_final_info"][i]:
                fi = infos["final_info"]
                self.count += 1
                self.recent.append((
                    float(self.rets[i]),
                    bool(fi["legal_delivery"][i]),
                    int(fi["credited_pins"][i]),
                    bool(fi["legal_strike"][i]),
                    bool(fi["touched_ball"][i]),
                ))
            self.rets[i] = 0.0

    def summary(self) -> str:
        if not self.recent:
            return "ret=  0.00 touch=0.00 legal=0.00 pins=0.00 strike=0.00"
        ret, legal, pins, strike, touch = (float(np.mean([r[k] for r in self.recent])) for k in range(5))
        return f"ret={ret:6.2f} touch={touch:.2f} legal={legal:.2f} pins={pins:.2f} strike={strike:.2f}"


def evaluate_greedy(
    env: SO101BowlingEnv, actor: nn.Module, norm: RunningObsNorm, episodes: int, seed: int
) -> tuple[float, float, float, float, float]:
    """Mean (return, touch, legal, pins, strike) of the deterministic policy on fixed seeds."""
    actor.eval()
    results = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + seed * 100 + ep)
        ep_ret, done, info = 0.0, False, {}
        while not done:
            act = actor.act(obs["actor"], norm.mean, norm.std)
            obs, reward, term, trunc, info = env.step(act)
            ep_ret += float(reward)
            done = bool(term or trunc)
        results.append((
            ep_ret,
            info["touched_ball"],
            info["legal_delivery"],
            info["credited_pins"],
            info["legal_strike"],
        ))
    return tuple(float(v) for v in np.mean(np.asarray(results, dtype=np.float64), axis=0))


# --------------------------------------------------------------------------------------
# Replay buffer
# --------------------------------------------------------------------------------------
class AsymmetricReplayBuffer:
    """Circular buffer of raw (unnormalized) actor/critic observations."""

    def __init__(self, capacity: int, actor_obs_dim: int, critic_obs_dim: int, act_dim: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self.obs_a = np.zeros((capacity, actor_obs_dim), dtype=np.float32)
        self.obs_c = np.zeros((capacity, critic_obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs_a = np.zeros((capacity, actor_obs_dim), dtype=np.float32)
        self.next_obs_c = np.zeros((capacity, critic_obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add_batch(
        self,
        obs_a: np.ndarray,
        obs_c: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs_a: np.ndarray,
        next_obs_c: np.ndarray,
        done: np.ndarray,
    ) -> None:
        """Append ``n`` transitions; ``done`` is the *terminal* flag (truncation must not set it)."""
        n = len(rew)
        if n > self.capacity:  # keep only the newest `capacity` rows
            keep = slice(n - self.capacity, n)
            obs_a, obs_c, act, rew, next_obs_a, next_obs_c, done = (
                np.asarray(x)[keep] for x in (obs_a, obs_c, act, rew, next_obs_a, next_obs_c, done)
            )
            n = self.capacity
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.obs_a[idx] = obs_a
        self.obs_c[idx] = obs_c
        self.act[idx] = act
        self.rew[idx] = rew
        self.next_obs_a[idx] = next_obs_a
        self.next_obs_c[idx] = next_obs_c
        self.done[idx] = np.asarray(done, dtype=np.float32)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device | str = "cpu"
    ) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        idx = rng.integers(0, self.size, size=batch_size)

        def f32(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(a[idx]).to(device)

        return {
            "obs_a": f32(self.obs_a),
            "obs_c": f32(self.obs_c),
            "act": f32(self.act),
            "rew": f32(self.rew),
            "next_obs_a": f32(self.next_obs_a),
            "next_obs_c": f32(self.next_obs_c),
            "done": torch.from_numpy(self.done[idx] > 0.5).to(device),
        }


def norm_tensors(norm: RunningObsNorm, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Snapshot of the current (mean, std) as float32 tensors on ``device``."""
    mean = torch.from_numpy(norm.mean.astype(np.float32)).to(device)
    std = torch.from_numpy(norm.std.astype(np.float32)).to(device)
    return mean, std


def normalize_t(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return ((x - mean) / std).clamp(-OBS_CLIP, OBS_CLIP)


# --------------------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------------------
def _mlp_trunk(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
    )


class _ActMixin:
    """Deployment-compatible ``act`` shared by both actors (same signature as ``policy.Actor.act``)."""

    def _action_from_normalized(self, x: torch.Tensor, deterministic: bool) -> torch.Tensor:
        raise NotImplementedError

    def act(
        self, obs: np.ndarray, mean: np.ndarray, std: np.ndarray, *, deterministic: bool = True
    ) -> np.ndarray:
        """Normalize one actor observation and return a clipped action in [-1, 1]."""
        norm = np.clip((obs - mean) / std, -OBS_CLIP, OBS_CLIP).astype(np.float32)
        device = next(self.parameters()).device  # type: ignore[attr-defined]
        with torch.no_grad():
            x = torch.from_numpy(norm).unsqueeze(0).to(device)
            raw = self._action_from_normalized(x, deterministic)
        return np.clip(raw.squeeze(0).cpu().numpy(), -1.0, 1.0)


class SquashedActor(_ActMixin, nn.Module):
    """Tanh-squashed Gaussian policy for SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = _mlp_trunk(obs_dim, hidden)
        self.mean = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mean(h), self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample_and_logp(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized action in (-1, 1) and its log-probability (summed over action dims)."""
        mean, log_std = self(x)
        dist = torch.distributions.Normal(mean, log_std.exp())
        u = dist.rsample()
        logp = dist.log_prob(u) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return torch.tanh(u), logp.sum(dim=-1)

    def _action_from_normalized(self, x: torch.Tensor, deterministic: bool) -> torch.Tensor:
        if deterministic:
            return torch.tanh(self(x)[0])
        return self.sample_and_logp(x)[0]


class DeterministicActor(_ActMixin, nn.Module):
    """Tanh-bounded deterministic policy for TD3."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(*_mlp_trunk(obs_dim, hidden), nn.Linear(hidden, act_dim), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _action_from_normalized(self, x: torch.Tensor, deterministic: bool) -> torch.Tensor:
        return self(x)  # stochastic exploration noise is added by the trainer, not the policy


class TwinQCritic(nn.Module):
    """Two independent Q networks over (privileged critic observation, action)."""

    def __init__(self, critic_obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        in_dim = critic_obs_dim + act_dim
        self.q1 = nn.Sequential(*_mlp_trunk(in_dim, hidden), nn.Linear(hidden, 1))
        self.q2 = nn.Sequential(*_mlp_trunk(in_dim, hidden), nn.Linear(hidden, 1))

    def forward(self, critic_obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([critic_obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


@torch.no_grad()
def polyak_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.mul_(1.0 - tau).add_(sp, alpha=tau)


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------
def _cpu_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _opt_state(opt: torch.optim.Optimizer | None) -> dict | None:
    return None if opt is None else opt.state_dict()


def save_offpolicy_checkpoint(
    path: str | Path,
    *,
    algo: str,
    actor: nn.Module,
    critic: nn.Module,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    actor_obs_dim: int,
    critic_obs_dim: int,
    act_dim: int,
    cfg_dict: dict,
    global_step: int,
    best_score: tuple[float, float, float],
    obs_layout_version: int = OBS_LAYOUT_VERSION,
    critic_target: nn.Module | None = None,
    actor_target: nn.Module | None = None,
    log_alpha: torch.Tensor | None = None,
    alpha_opt: torch.optim.Optimizer | None = None,
) -> None:
    """Save deployable actor weights and stats plus full critic/target/optimizer resume state."""
    if algo not in ("sac", "td3"):
        raise ValueError(f"algo must be 'sac' or 'td3', got {algo!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, object] = {}
    for prefix, norm in (("", actor_norm), ("critic_", critic_norm)):
        for name in ("mean", "std", "var"):
            stats[f"{prefix}obs_{name}"] = torch.from_numpy(getattr(norm, name).astype(np.float32))
        stats[f"{prefix}obs_count"] = float(norm.count)
    payload: dict[str, object] = {
        "algo": algo,
        "obs_layout_version": int(obs_layout_version),
        "obs_dim": int(actor_obs_dim),
        "critic_obs_dim": int(critic_obs_dim),
        "act_dim": int(act_dim),
        "actor_state_dict": _cpu_state(actor),
        "critic_state_dict": _cpu_state(critic),
        "actor_opt_state_dict": _opt_state(actor_opt),
        "critic_opt_state_dict": _opt_state(critic_opt),
        "log_alpha": None if log_alpha is None else log_alpha.detach().cpu().clone(),
        "alpha_opt_state_dict": _opt_state(alpha_opt),
        **stats,
        "global_step": int(global_step),
        "best_score": [float(v) for v in best_score],
        "args": cfg_dict,
    }
    if critic_target is not None:
        payload["critic_target_state_dict"] = _cpu_state(critic_target)
    if actor_target is not None:
        payload["actor_target_state_dict"] = _cpu_state(actor_target)
    torch.save(payload, path)


def _check_offpolicy_payload(ckpt: dict) -> int:
    algo = ckpt.get("algo")
    if algo not in ("sac", "td3"):
        raise ValueError(f"Checkpoint algo must be 'sac' or 'td3', got {algo!r}")
    version = ckpt.get("obs_layout_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"Checkpoint obs_layout_version must be an int, got {version!r}")
    return version


def build_actor(algo: str, obs_dim: int, act_dim: int, hidden: int) -> nn.Module:
    return (SquashedActor if algo == "sac" else DeterministicActor)(obs_dim, act_dim, hidden=hidden)


def load_offpolicy_actor(ckpt_path: str | Path) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """Return (eval-mode actor, obs mean, obs std) from an off-policy checkpoint."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    _check_offpolicy_payload(ckpt)
    obs_dim, act_dim = ckpt["obs_dim"], ckpt["act_dim"]
    hidden = int(ckpt.get("args", {}).get("hidden", 256))
    actor = build_actor(ckpt["algo"], obs_dim, act_dim, hidden)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    mean = ckpt["obs_mean"].numpy().astype(np.float32)
    std = ckpt["obs_std"].numpy().astype(np.float32)
    if not mean.shape == std.shape == (obs_dim,):
        raise ValueError(f"Checkpoint obs_mean/obs_std must have shape ({obs_dim},), got {mean.shape}, {std.shape}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0.0).all()):
        raise ValueError("Checkpoint obs_mean/obs_std must be finite with obs_std > 0")
    return actor.eval(), mean, std


def load_offpolicy_resume(
    ckpt_path: str | Path,
    *,
    algo: str,
    actor: nn.Module,
    critic: nn.Module,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    device: torch.device | str,
    obs_layout_version: int = OBS_LAYOUT_VERSION,
    critic_target: nn.Module | None = None,
    actor_target: nn.Module | None = None,
    log_alpha: torch.Tensor | None = None,
    alpha_opt: torch.optim.Optimizer | None = None,
) -> tuple[int, tuple[float, float, float]]:
    """Restore networks, targets, optimizers, alpha, and both normalizers; return (global_step, best_score).

    The replay buffer is not checkpointed, so a resumed run refills it before updates resume.
    """
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    version = _check_offpolicy_payload(ckpt)
    if ckpt["algo"] != algo:
        raise ValueError(f"Cannot resume: checkpoint algo must be {algo!r}, got {ckpt['algo']!r}")
    if version != obs_layout_version:
        raise ValueError(f"Cannot resume: obs_layout_version must be {obs_layout_version}, got {version}")
    dims = (ckpt.get("obs_dim"), ckpt.get("critic_obs_dim"))
    expected = (actor_norm.mean.size, critic_norm.mean.size)
    if dims != expected:
        raise ValueError(f"Cannot resume: checkpoint (obs_dim, critic_obs_dim) must be {expected}, got {dims}")
    restored = []
    for prefix, norm in (("", actor_norm), ("critic_", critic_norm)):
        mean, var = (ckpt[f"{prefix}obs_{name}"].cpu().numpy().astype(np.float64) for name in ("mean", "var"))
        count = float(ckpt[f"{prefix}obs_count"])
        if not (
            mean.shape == var.shape == norm.mean.shape
            and np.isfinite(mean).all()
            and np.isfinite(var).all()
            and math.isfinite(count)
        ):
            raise ValueError(f"Cannot resume: checkpoint {prefix}obs statistics must be finite {norm.mean.shape}")
        restored.append((norm, mean, var, count))

    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
    if critic_target is not None:
        key = "critic_target_state_dict"
        critic_target.load_state_dict(ckpt[key] if key in ckpt else ckpt["critic_state_dict"], strict=True)
    if actor_target is not None:
        key = "actor_target_state_dict"
        actor_target.load_state_dict(ckpt[key] if key in ckpt else ckpt["actor_state_dict"], strict=True)
    for opt, key in ((actor_opt, "actor_opt_state_dict"), (critic_opt, "critic_opt_state_dict")):
        if ckpt.get(key) is not None:
            opt.load_state_dict(ckpt[key])
    if log_alpha is not None and ckpt.get("log_alpha") is not None:
        with torch.no_grad():
            log_alpha.copy_(ckpt["log_alpha"].to(log_alpha.device))
        if alpha_opt is not None and ckpt.get("alpha_opt_state_dict") is not None:
            alpha_opt.load_state_dict(ckpt["alpha_opt_state_dict"])
    for norm, mean, var, count in restored:
        norm.mean, norm.var, norm.count = mean, var, count

    best = ckpt.get("best_score")
    if not (
        isinstance(best, (list, tuple))
        and len(best) == 3
        and all(isinstance(v, (int, float)) and not math.isnan(v) for v in best)
    ):
        best = (-math.inf,) * 3
    return int(ckpt.get("global_step", 0)), tuple(float(v) for v in best)

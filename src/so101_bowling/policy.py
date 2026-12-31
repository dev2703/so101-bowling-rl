"""Actor-critic networks, observation normalizer, and checkpoint IO shared by train and eval."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from so101_bowling.config import WorkspaceConfig
from so101_bowling.env import OBS_LAYOUT_VERSION


class ActorHistoryWrapper(gym.Wrapper):
    """Stack the last `history_len` actor observations while passing critic obs through unstacked."""

    def __init__(self, env: gym.Env, history_len: int = 4) -> None:
        super().__init__(env)
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}")
        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError(f"Expected Dict observation space, got {type(env.observation_space).__name__}")
        actor_space = env.observation_space["actor"]
        critic_space = env.observation_space["critic"]
        self.history_len = int(history_len)
        self.base_actor_dim = int(actor_space.shape[0])
        self.obs_layout_version = getattr(env, "obs_layout_version", OBS_LAYOUT_VERSION)
        low = np.tile(actor_space.low, self.history_len).astype(np.float32)
        high = np.tile(actor_space.high, self.history_len).astype(np.float32)
        self.observation_space = spaces.Dict({
            "actor": spaces.Box(low=low, high=high, shape=(self.history_len * self.base_actor_dim,), dtype=np.float32),
            "critic": critic_space,
        })
        self._frames: deque[np.ndarray] = deque(maxlen=self.history_len)

    def _pack_obs(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        stacked = np.concatenate(list(self._frames), axis=0).astype(np.float32)
        return {"actor": stacked, "critic": obs["critic"]}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._frames.clear()
        frame = np.asarray(obs["actor"], dtype=np.float32).copy()
        for _ in range(self.history_len):
            self._frames.append(frame.copy())
        return self._pack_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(np.asarray(obs["actor"], dtype=np.float32).copy())
        return self._pack_obs(obs), reward, terminated, truncated, info


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class RunningObsNorm:
    """Welford running mean/std normalizer for 1D observations."""

    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch = x[None, :] if x.ndim == 1 else x
        b_mean = batch.mean(axis=0)
        b_var = batch.var(axis=0)
        b_count = batch.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + (delta**2) * (self.count * b_count / tot)
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.var, 1e-6))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -10.0, 10.0).astype(np.float32)


class Actor(nn.Module):
    """2-layer MLP Gaussian policy."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.mean = _ortho(nn.Linear(hidden, act_dim), std=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, x: torch.Tensor) -> Normal:
        mean = self.mean(self.net(x))
        std = torch.exp(self.log_std.clamp(-5.0, 2.0)).expand_as(mean)
        return Normal(mean, std)

    def act(
        self, obs: np.ndarray, mean: np.ndarray, std: np.ndarray, *, deterministic: bool = True
    ) -> np.ndarray:
        """Normalize one actor observation and return a clipped action in [-1, 1]."""
        norm = np.clip((obs - mean) / std, -10.0, 10.0).astype(np.float32)
        with torch.no_grad():
            dist = self.dist(torch.from_numpy(norm).unsqueeze(0))
            raw = dist.mean if deterministic else dist.sample()
        return np.clip(raw.squeeze(0).numpy(), -1.0, 1.0)


class ActorCritic(nn.Module):
    """Actor-Critic pairing deployable Actor with a 2-layer MLP value head.

    The critic may take a wider (privileged) observation than the actor; by default both match.
    """

    def __init__(
        self, actor_obs_dim: int, act_dim: int, hidden: int = 128, critic_obs_dim: int | None = None
    ) -> None:
        super().__init__()
        self.actor = Actor(actor_obs_dim, act_dim, hidden)
        c_dim = actor_obs_dim if critic_obs_dim is None else critic_obs_dim
        self.critic = nn.Sequential(
            _ortho(nn.Linear(c_dim, hidden)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), std=1.0),
        )

    def value(self, critic_x: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_x).squeeze(-1)

    def get_action_and_value(
        self, actor_x: torch.Tensor, critic_x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.actor.dist(actor_x)
        if action is None:
            action = dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return action, logp, ent, self.value(critic_x)


def _check_layout_version(ckpt: dict, expected_version: int = OBS_LAYOUT_VERSION) -> None:
    version = ckpt.get("obs_layout_version")
    if isinstance(version, bool) or version != expected_version:
        raise ValueError(f"Checkpoint obs_layout_version must be {expected_version}, got {version!r}")


def checkpoint_payload(
    *,
    algo: str,
    actor: nn.Module,
    critic: nn.Module,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    actor_obs_dim: int,
    critic_obs_dim: int,
    act_dim: int,
    cfg_dict: dict,
    global_step: int,
    best_score: tuple[float, float, float],
    obs_layout_version: int,
    history_len: int = 1,
    workspace: WorkspaceConfig | None = None,
) -> dict[str, Any]:
    """The fields every checkpoint shares, whichever trainer wrote it. Trainers add their own optimizer state."""
    stats: dict[str, object] = {}
    for prefix, norm in (("", actor_norm), ("critic_", critic_norm)):
        for name in ("mean", "std", "var"):
            stats[f"{prefix}obs_{name}"] = torch.from_numpy(getattr(norm, name).astype(np.float32))
        stats[f"{prefix}obs_count"] = float(norm.count)
    return {
        "algo": algo,
        "history_len": int(history_len),
        "obs_layout_version": int(obs_layout_version),
        "obs_dim": int(actor_obs_dim),
        "base_obs_dim": int(actor_obs_dim) // int(history_len),
        "critic_obs_dim": int(critic_obs_dim),
        "act_dim": int(act_dim),
        "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
        "critic_state_dict": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
        **stats,
        "global_step": int(global_step),
        "best_score": [float(v) for v in best_score],
        "args": cfg_dict,
        # The path the run was given, and the values it resolved to at the time.
        "workspace_config": str(cfg_dict.get("workspace_config", "")),
        "workspace": None if workspace is None else asdict(workspace),
    }


def save_checkpoint(
    path: Path,
    model: ActorCritic,
    opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    actor_obs_dim: int,
    critic_obs_dim: int,
    act_dim: int,
    cfg_dict: dict,
    global_step: int,
    best_score: tuple[float, float, float],
    *,
    obs_layout_version: int = OBS_LAYOUT_VERSION,
    algo: str = "ppo",
    history_len: int = 1,
    workspace: WorkspaceConfig | None = None,
) -> None:
    """Save deployable PPO actor weights and stats plus full critic/resume state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = checkpoint_payload(
        algo=algo, actor=model.actor, critic=model.critic, actor_norm=actor_norm, critic_norm=critic_norm,
        actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=act_dim, cfg_dict=cfg_dict,
        global_step=global_step, best_score=best_score, obs_layout_version=obs_layout_version,
        history_len=history_len, workspace=workspace,
    )
    torch.save({**payload, "optimizer_state_dict": opt.state_dict()}, path)


def read_actor_stats(ckpt: dict) -> tuple[np.ndarray, np.ndarray]:
    """Validated (obs mean, obs std) the saved actor normalizes its input with."""
    obs_dim = ckpt["obs_dim"]
    mean = ckpt["obs_mean"].numpy().astype(np.float32)
    std = ckpt["obs_std"].numpy().astype(np.float32)
    if not mean.shape == std.shape == (obs_dim,):
        raise ValueError(f"Checkpoint obs_mean/obs_std must have shape ({obs_dim},), got {mean.shape}, {std.shape}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0.0).all()):
        raise ValueError("Checkpoint obs_mean/obs_std must be finite with obs_std > 0")
    return mean, std


def read_resume_norms(
    ckpt: dict, actor_norm: RunningObsNorm, critic_norm: RunningObsNorm
) -> list[tuple[RunningObsNorm, np.ndarray, np.ndarray, float]]:
    """Validated (norm, mean, var, count) rows; the caller applies them once everything else has loaded."""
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
    return restored


def read_progress(ckpt: dict) -> tuple[int, tuple[float, float, float]]:
    """(global_step, best_score), with an unset best score when the saved one is missing or malformed."""
    best = ckpt.get("best_score")
    if not (
        isinstance(best, (list, tuple))
        and len(best) == 3
        and all(isinstance(v, (int, float)) and not math.isnan(v) for v in best)
    ):
        best = (-math.inf,) * 3
    return int(ckpt.get("global_step", 0)), tuple(float(v) for v in best)


def load_actor(
    ckpt_path: str | Path, *, expected_layout_version: int = OBS_LAYOUT_VERSION
) -> tuple[Actor, np.ndarray, np.ndarray]:
    """Return (eval-mode actor, obs mean, obs std) from a checkpoint."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    _check_layout_version(ckpt, expected_layout_version)
    obs_dim, act_dim = ckpt["obs_dim"], ckpt["act_dim"]
    hidden = int(ckpt.get("args", {}).get("hidden", 128))
    actor = Actor(obs_dim, act_dim, hidden=hidden)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    return actor.eval(), *read_actor_stats(ckpt)


def load_any_actor(
    ckpt_path: str | Path, *, expected_layout_version: int | None = None
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load an eval-mode actor (PPO, PPO-History, SAC, or TD3) plus checkpoint metadata."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    if expected_layout_version is not None:
        _check_layout_version(ckpt, expected_layout_version)
    else:
        raw_ver = ckpt.get("obs_layout_version")
        if isinstance(raw_ver, bool) or not isinstance(raw_ver, int):
            raise ValueError(f"Checkpoint obs_layout_version must be an int, got {raw_ver!r}")
    version = int(ckpt["obs_layout_version"])
    algo = str(ckpt.get("algo", "ppo"))
    args_dict = ckpt.get("args", {}) if isinstance(ckpt.get("args"), dict) else {}
    raw_hist = ckpt.get("history_len")
    if raw_hist is None:
        raw_hist = args_dict.get("history_len", 1)
    history_len = 1 if raw_hist is None else int(raw_hist)
    if history_len < 1:
        raise ValueError(f"Checkpoint history_len must be >= 1, got {history_len!r}")

    if algo in ("sac", "td3"):
        from so101_bowling.algos import load_offpolicy_actor

        actor, mean, std = load_offpolicy_actor(ckpt_path)
    elif algo in ("ppo", "ppo_history"):
        actor, mean, std = load_actor(ckpt_path, expected_layout_version=version)
    else:
        raise ValueError(f"Unsupported checkpoint algo: {algo!r}")

    raw_ws = ckpt.get("workspace_config", args_dict.get("workspace_config", ""))
    meta: dict[str, Any] = {
        "algo": algo,
        "history_len": history_len,
        "obs_layout_version": version,
        "workspace_config": "" if raw_ws is None else str(raw_ws),
        "workspace": ckpt.get("workspace"),  # resolved values; None for checkpoints saved before they were stored
    }
    return actor, mean, std, meta


def load_resume_checkpoint(
    ckpt_path: str | Path,
    model: ActorCritic,
    opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    device: torch.device | str,
    *,
    expected_layout_version: int = OBS_LAYOUT_VERSION,
) -> tuple[int, tuple[float, float, float]]:
    """Restore weights, optimizer, and both normalizers; return (global_step, best_score)."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    _check_layout_version(ckpt, expected_layout_version)
    restored = read_resume_norms(ckpt, actor_norm, critic_norm)
    model.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    model.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
    if "optimizer_state_dict" in ckpt:
        opt.load_state_dict(ckpt["optimizer_state_dict"])
    for norm, mean, var, count in restored:
        norm.mean, norm.var, norm.count = mean, var, count
    return read_progress(ckpt)

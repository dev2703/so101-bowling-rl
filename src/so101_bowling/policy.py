"""Actor-critic networks, observation normalizer, and checkpoint IO shared by train and eval."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from so101_bowling.env import OBS_LAYOUT_VERSION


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


def _check_layout_version(ckpt: dict) -> None:
    version = ckpt.get("obs_layout_version")
    if version != OBS_LAYOUT_VERSION:
        raise ValueError(f"Checkpoint obs_layout_version must be {OBS_LAYOUT_VERSION}, got {version!r}")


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
) -> None:
    """Save deployable actor weights and stats plus full critic/resume state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, object] = {}
    for prefix, norm in (("", actor_norm), ("critic_", critic_norm)):
        for name in ("mean", "std", "var"):
            stats[f"{prefix}obs_{name}"] = torch.from_numpy(getattr(norm, name).astype(np.float32))
        stats[f"{prefix}obs_count"] = float(norm.count)
    torch.save(
        {
            "obs_layout_version": OBS_LAYOUT_VERSION,
            "actor_state_dict": {k: v.detach().cpu() for k, v in model.actor.state_dict().items()},
            "critic_state_dict": {k: v.detach().cpu() for k, v in model.critic.state_dict().items()},
            "optimizer_state_dict": opt.state_dict(),
            "obs_dim": actor_obs_dim,
            "critic_obs_dim": critic_obs_dim,
            "act_dim": act_dim,
            **stats,
            "global_step": int(global_step),
            "best_score": [float(v) for v in best_score],
            "args": cfg_dict,
        },
        path,
    )


def load_actor(ckpt_path: str | Path) -> tuple[Actor, np.ndarray, np.ndarray]:
    """Return (eval-mode actor, obs mean, obs std) from a checkpoint."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    _check_layout_version(ckpt)
    obs_dim, act_dim = ckpt["obs_dim"], ckpt["act_dim"]
    hidden = int(ckpt.get("args", {}).get("hidden", 128))
    actor = Actor(obs_dim, act_dim, hidden=hidden)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    mean = ckpt["obs_mean"].numpy().astype(np.float32)
    std = ckpt["obs_std"].numpy().astype(np.float32)
    if not mean.shape == std.shape == (obs_dim,):
        raise ValueError(f"Checkpoint obs_mean/obs_std must have shape ({obs_dim},), got {mean.shape}, {std.shape}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0.0).all()):
        raise ValueError("Checkpoint obs_mean/obs_std must be finite with obs_std > 0")
    return actor.eval(), mean, std


def load_resume_checkpoint(
    ckpt_path: str | Path,
    model: ActorCritic,
    opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    device: torch.device | str,
) -> tuple[int, tuple[float, float, float]]:
    """Restore weights, optimizer, and both normalizers; return (global_step, best_score)."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    _check_layout_version(ckpt)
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

    model.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    model.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
    if "optimizer_state_dict" in ckpt:
        opt.load_state_dict(ckpt["optimizer_state_dict"])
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

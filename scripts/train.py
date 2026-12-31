"""Train plain PPO on SO101BowlingEnv: the shared PPO loop with one observation frame and no extra stabilizers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from so101_bowling import parse_policy_cli
from so101_bowling.ppo import PPOHistoryConfig
from so101_bowling.ppo import train as train_ppo


@dataclass(frozen=True)
class PPOConfig:
    total_steps: int = 500_000
    rollout_steps: int = 1024
    epochs: int = 4
    batch_size: int = 128
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    hidden: int = 128
    seed: int = 0
    out: str = "checkpoints/ppo.pt"
    device: str = "auto"
    save_every: int = 50_000
    resume: str = ""
    num_envs: int = 1
    eval_every: int = 25_000
    eval_episodes: int = 100
    dr: bool = True
    workspace_config: str = ""


def train(cfg: PPOConfig) -> Path:
    shared = asdict(cfg)
    lr_schedule = "linear" if shared.pop("anneal_lr") else "constant"
    core = PPOHistoryConfig(**shared, lr_schedule=lr_schedule, history_len=1, clip_vloss=False, target_kl=0.0)
    return train_ppo(core, algo="ppo", args=asdict(cfg))


def main(argv: list[str] | None = None) -> None:
    train(parse_policy_cli(PPOConfig, argv, description="Train PPO on SO101BowlingEnv."))


if __name__ == "__main__":
    main()

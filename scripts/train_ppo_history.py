"""Train history-stacked PPO on SO101BowlingEnv."""

from __future__ import annotations

from so101_bowling import parse_policy_cli
from so101_bowling.ppo import PPOHistoryConfig, train


def main(argv: list[str] | None = None) -> None:
    train(parse_policy_cli(PPOHistoryConfig, argv, description="Train History-Stacked PPO on SO101BowlingEnv."))


if __name__ == "__main__":
    main()

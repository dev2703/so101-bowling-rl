"""Evaluate a trained PPO checkpoint or random policy on SO101BowlingEnv."""

from __future__ import annotations

import argparse
from collections import Counter
import time

import numpy as np

from so101_bowling import SO101BowlingEnv, load_config
from so101_bowling.policy import load_any_actor

try:
    from scripts.train_ppo_history import ActorHistoryWrapper
except ImportError:
    from train_ppo_history import ActorHistoryWrapper


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained checkpoint (PPO, PPO-History, SAC, TD3) or random policy.")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint.")
    p.add_argument("--workspace-config", type=str, default=None, help="Path to workspace YAML config.")
    p.add_argument("--random", action="store_true", help="Run a uniform random policy.")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gui", action="store_true", help="Launch passive MuJoCo viewer (use mjpython on macOS).")
    p.add_argument(
        "--dr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force domain randomization on or off (default: workspace config).",
    )
    p.add_argument("--stochastic", action="store_true", help="Sample from policy instead of using mean action.")
    p.add_argument(
        "--reset-delay",
        type=float,
        default=0.0,
        help="Seconds to pause between episodes before resetting (e.g. for GUI inspection or real-world pin setup).",
    )
    return p.parse_args(argv)


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    use_random = args.random or args.checkpoint is None
    rng = np.random.default_rng(args.seed)
    ws_cfg = load_config(args.workspace_config)
    viewer = None
    coasted = [False]

    def _sync_coast(dt_s: float = 0.0) -> None:
        coasted[0] = True
        if viewer is not None and viewer.is_running():
            viewer.sync()
            if dt_s > 0.0:
                time.sleep(dt_s)

    base_env = SO101BowlingEnv(
        cfg=ws_cfg,
        seed=args.seed,
        dr=args.dr,
        on_coast_step=_sync_coast if args.gui else None,
    )
    env: SO101BowlingEnv | ActorHistoryWrapper = base_env
    actor = obs_mean = obs_std = None

    returns: list[float] = []
    legals: list[bool] = []
    pins: list[int] = []
    strikes: list[bool] = []
    reasons: Counter[str] = Counter()

    try:
        if not use_random:
            actor, obs_mean, obs_std, meta = load_any_actor(
                args.checkpoint, expected_layout_version=base_env.obs_layout_version
            )
            if meta["history_len"] > 1:
                env = ActorHistoryWrapper(base_env, history_len=meta["history_len"])
            env_obs_dim = env.observation_space["actor"].shape[0]
            if obs_mean.shape != (env_obs_dim,):
                raise ValueError(
                    f"Checkpoint expects {obs_mean.shape[0]}D actor observations, but the env returns {env_obs_dim}D"
                )
            print(
                f"Evaluating algo={meta['algo']} history_len={meta['history_len']} "
                f"workspace_config={args.workspace_config or 'default'} dr={base_env.dr_enabled}",
                flush=True,
            )
        else:
            print(
                f"Evaluating policy=random workspace_config={args.workspace_config or 'default'} "
                f"dr={base_env.dr_enabled}",
                flush=True,
            )
        if args.gui:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(base_env.model, base_env.data)

        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            ep_ret = 0.0
            steps = 0
            done = False
            info: dict = {}
            while not done:
                t_step = time.perf_counter()
                if use_random:
                    act = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
                else:
                    act = actor.act(obs["actor"], obs_mean, obs_std, deterministic=not args.stochastic)

                coasted[0] = False
                obs, rew, term, trunc, info = env.step(act)
                ep_ret += float(rew)
                steps += 1
                done = bool(term or trunc)

                if viewer is not None:
                    if not viewer.is_running():
                        return {}
                    if not coasted[0]:
                        viewer.sync()
                        rem = base_env._control_dt - (time.perf_counter() - t_step)
                        if rem > 0.0:
                            time.sleep(rem)

            legal = bool(info.get("legal_delivery", False))
            credited = int(info.get("credited_pins", 0))
            strike = bool(info.get("legal_strike", False))
            reason = str(info.get("end_reason", "unknown"))
            returns.append(ep_ret)
            legals.append(legal)
            pins.append(credited)
            strikes.append(strike)
            reasons[reason] += 1
            print(
                f"ep={ep:02d} steps={steps:2d} ret={ep_ret:6.2f} "
                f"legal={int(legal)} pins={credited} strike={int(strike)} reason={reason}",
                flush=True,
            )
            if args.reset_delay > 0.0 and ep < args.episodes - 1:
                delay_end = time.perf_counter() + args.reset_delay
                while time.perf_counter() < delay_end:
                    if viewer is not None:
                        if not viewer.is_running():
                            return {}
                        viewer.sync()
                    time.sleep(min(0.05, max(0.0, delay_end - time.perf_counter())))
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    summary = {
        "episodes": len(returns),
        "legal_rate": float(np.mean(legals)),
        "hit_rate": float(np.mean([p > 0 for p in pins])),
        "strike_rate": float(np.mean(strikes)),
        "mean_credited_pins": float(np.mean(pins)),
        "mean_return": float(np.mean(returns)),
        "end_reasons": dict(reasons),
    }
    print(
        f"SUMMARY ({'random' if use_random else args.checkpoint}): "
        f"legal={summary['legal_rate']:.2f} hit={summary['hit_rate']:.2f} "
        f"strike={summary['strike_rate']:.2f} pins={summary['mean_credited_pins']:.2f} "
        f"ret={summary['mean_return']:.2f} reasons={summary['end_reasons']}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    evaluate(parse_args(argv))


if __name__ == "__main__":
    main()

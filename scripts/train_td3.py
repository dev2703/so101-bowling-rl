"""Asymmetric TD3 trainer for SO101BowlingEnv (actor: deployable obs, twin critics: privileged obs)."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from so101_bowling import parse_policy_cli
from so101_bowling.algos import (
    AsymmetricReplayBuffer,
    DeterministicActor,
    EpisodeTracker,
    TwinQCritic,
    env_layout_version,
    evaluate_greedy,
    load_offpolicy_resume,
    make_env,
    make_vector_env,
    norm_tensors,
    normalize_t,
    polyak_update,
    resolve_next_obs,
    save_offpolicy_checkpoint,
)
from so101_bowling.policy import RunningObsNorm


@dataclass(frozen=True)
class TD3Config:
    total_steps: int = 400_000
    num_envs: int = 8
    buffer_size: int = 300_000
    learning_starts: int = 8_000
    batch_size: int = 256
    # Gradient updates per collected environment transition (utd * num_envs per vector step).
    utd: float = 1.0
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    policy_delay: int = 2  # critic updates per actor / target update
    target_noise: float = 0.2
    noise_clip: float = 0.5
    expl_noise: float = 0.15  # linearly annealed to expl_noise_end over total_steps
    expl_noise_end: float = 0.03
    reward_scale: float = 1.0
    hidden: int = 256
    max_grad_norm: float = 1.0
    seed: int = 0
    out: str = "checkpoints/td3.pt"
    device: str = "auto"
    save_every: int = 50_000
    eval_every: int = 25_000
    eval_episodes: int = 50
    dr: bool = True
    workspace_config: str = ""
    resume: str = ""


def _evaluate_greedy(env, actor: DeterministicActor, actor_norm: RunningObsNorm, cfg: TD3Config):
    """Mean (return, touch, legal, pins, strike) of the deterministic policy on fixed seeds."""
    return evaluate_greedy(env, actor, actor_norm, cfg.eval_episodes, cfg.seed)


def _expl_sigma(cfg: TD3Config, global_step: int) -> float:
    frac = min(1.0, max(0.0, global_step / max(1, cfg.total_steps)))
    return cfg.expl_noise + (cfg.expl_noise_end - cfg.expl_noise) * frac


def _update(
    cfg: TD3Config,
    update_idx: int,
    buffer: AsymmetricReplayBuffer,
    rng: np.random.Generator,
    device: torch.device,
    actor: DeterministicActor,
    actor_target: DeterministicActor,
    critic: TwinQCritic,
    critic_target: TwinQCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
) -> None:
    b = buffer.sample(cfg.batch_size, rng, device)
    a_mean, a_std = norm_tensors(actor_norm, device)
    c_mean, c_std = norm_tensors(critic_norm, device)
    obs_a = normalize_t(b["obs_a"], a_mean, a_std)
    obs_c = normalize_t(b["obs_c"], c_mean, c_std)
    next_a = normalize_t(b["next_obs_a"], a_mean, a_std)
    next_c = normalize_t(b["next_obs_c"], c_mean, c_std)
    not_done = (~b["done"]).float()

    with torch.no_grad():
        # Target policy smoothing.
        noise = (torch.randn_like(b["act"]) * cfg.target_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
        next_act = (actor_target(next_a) + noise).clamp(-1.0, 1.0)
        tq1, tq2 = critic_target(next_c, next_act)
        target = cfg.reward_scale * b["rew"] + cfg.gamma * not_done * torch.min(tq1, tq2)
    q1, q2 = critic(obs_c, b["act"])
    critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
    critic_opt.zero_grad(set_to_none=True)
    critic_loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
    critic_opt.step()

    if update_idx % max(1, cfg.policy_delay) == 0:
        actor_loss = -critic(obs_c, actor(obs_a))[0].mean()
        actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
        actor_opt.step()
        polyak_update(actor_target, actor, cfg.tau)
        polyak_update(critic_target, critic, cfg.tau)


def train(cfg: TD3Config) -> Path:
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)

    num_envs = max(1, cfg.num_envs)
    envs = eval_env = None
    try:
        envs = make_vector_env(num_envs, cfg.dr, cfg.workspace_config)
        # Always built in the main process: it supplies the observation-layout version for checkpoints.
        eval_env = make_env(cfg.dr, cfg.workspace_config)
        layout_version = env_layout_version(eval_env)
        actor_obs_dim = int(envs.single_observation_space["actor"].shape[0])
        critic_obs_dim = int(envs.single_observation_space["critic"].shape[0])
        act_dim = int(envs.single_action_space.shape[0])
        actor_norm = RunningObsNorm(actor_obs_dim)
        critic_norm = RunningObsNorm(critic_obs_dim)

        actor = DeterministicActor(actor_obs_dim, act_dim, cfg.hidden).to(device)
        actor_target = copy.deepcopy(actor).requires_grad_(False)
        critic = TwinQCritic(critic_obs_dim, act_dim, cfg.hidden).to(device)
        critic_target = copy.deepcopy(critic).requires_grad_(False)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)

        out_path = Path(cfg.out)
        suffix = out_path.suffix or ".pt"
        latest_path = out_path.parent / f"{out_path.stem}_latest{suffix}"
        best_path = out_path.parent / f"{out_path.stem}_best{suffix}"

        global_step = 0
        # (strike rate, mean credited pins, deterministic return), compared lexicographically.
        best_score = (-float("inf"),) * 3
        if cfg.resume:
            global_step, best_score = load_offpolicy_resume(
                cfg.resume, algo="td3", actor=actor, critic=critic, actor_opt=actor_opt, critic_opt=critic_opt,
                actor_norm=actor_norm, critic_norm=critic_norm, device=device, obs_layout_version=layout_version,
                critic_target=critic_target, actor_target=actor_target,
            )
        fresh_start = global_step == 0

        def save(path: Path) -> None:
            save_offpolicy_checkpoint(
                path, algo="td3", actor=actor, critic=critic, actor_opt=actor_opt, critic_opt=critic_opt,
                actor_norm=actor_norm, critic_norm=critic_norm, actor_obs_dim=actor_obs_dim,
                critic_obs_dim=critic_obs_dim, act_dim=act_dim, cfg_dict=asdict(cfg), global_step=global_step,
                best_score=best_score, obs_layout_version=layout_version, workspace=eval_env.cfg,
                critic_target=critic_target,
                actor_target=actor_target,
            )

        buffer = AsymmetricReplayBuffer(cfg.buffer_size, actor_obs_dim, critic_obs_dim, act_dim)
        updates_per_step = max(1, round(cfg.utd * num_envs))
        update_idx = 0  # critic-update counter driving policy_delay (not persisted across resume)
        next_save_step = ((global_step // cfg.save_every) + 1) * cfg.save_every if cfg.save_every > 0 else 0
        next_eval_step = ((global_step // cfg.eval_every) + 1) * cfg.eval_every if cfg.eval_every > 0 else 0
        next_log_step = global_step
        log_every = max(num_envs, cfg.total_steps // 20)

        raw_obs, _ = envs.reset(seed=[cfg.seed + i for i in range(num_envs)])
        actor_norm.update(raw_obs["actor"])
        critic_norm.update(raw_obs["critic"])
        tracker = EpisodeTracker(num_envs)
        t0, start_step = perf_counter(), global_step

        while global_step < cfg.total_steps:
            if fresh_start and buffer.size < cfg.learning_starts:
                act_np = rng.uniform(-1.0, 1.0, size=(num_envs, act_dim)).astype(np.float32)
            else:
                x_actor = torch.from_numpy(actor_norm.normalize(raw_obs["actor"])).to(device)
                with torch.no_grad():
                    act = actor(x_actor).cpu().numpy()
                noise = rng.normal(0.0, _expl_sigma(cfg, global_step), size=act.shape)
                act_np = np.clip(act + noise, -1.0, 1.0).astype(np.float32)

            # SAME_STEP autoreset: raw_next already holds reset obs for finished envs.
            raw_next, reward, term, trunc, infos = envs.step(act_np)
            done = np.logical_or(term, trunc)
            next_actor, next_critic = resolve_next_obs(raw_next, infos, done)
            # Only true termination blocks bootstrapping; a truncation still bootstraps.
            buffer.add_batch(
                raw_obs["actor"], raw_obs["critic"], act_np, np.asarray(reward, dtype=np.float32),
                next_actor, next_critic, term,
            )
            tracker.update(reward, done, infos)
            raw_obs = raw_next
            global_step += num_envs
            actor_norm.update(raw_obs["actor"])
            critic_norm.update(raw_obs["critic"])

            if buffer.size >= cfg.learning_starts:
                for _ in range(updates_per_step):
                    update_idx += 1
                    _update(
                        cfg, update_idx, buffer, rng, device, actor, actor_target, critic, critic_target,
                        actor_opt, critic_opt, actor_norm, critic_norm,
                    )

            if cfg.eval_every > 0 and global_step >= next_eval_step:
                det_ret, e_touch, e_leg, e_pin, e_str = _evaluate_greedy(eval_env, actor, actor_norm, cfg)
                print(
                    f"EVAL step={global_step:7d} det_ret={det_ret:6.2f} touch={e_touch:.2f} "
                    f"legal={e_leg:.2f} pins={e_pin:.2f} strike={e_str:.2f}",
                    flush=True,
                )
                eval_score = (e_pin, e_str, det_ret) if layout_version == 4 else (e_str, e_pin, det_ret)
                if eval_score > best_score:
                    best_score = eval_score
                    save(best_path)
                while global_step >= next_eval_step:
                    next_eval_step += cfg.eval_every

            if cfg.save_every > 0 and global_step >= next_save_step:
                save(out_path.parent / f"{out_path.stem}_step_{global_step}{suffix}")
                save(latest_path)
                while global_step >= next_save_step:
                    next_save_step += cfg.save_every

            if global_step >= next_log_step or global_step >= cfg.total_steps:
                sps = (global_step - start_step) / max(1e-6, perf_counter() - t0)
                print(
                    f"step={global_step:7d}/{cfg.total_steps} eps={tracker.count:4d} {tracker.summary()} "
                    f"sigma={_expl_sigma(cfg, global_step):.3f} buf={buffer.size} sps={sps:.0f}",
                    flush=True,
                )
                next_log_step = global_step + log_every

        save(out_path)
        save(latest_path)
        print(f"Saved checkpoint to {out_path}", flush=True)
        return out_path
    finally:
        if envs is not None:
            envs.close()
        if eval_env is not None:
            eval_env.close()


def main(argv: list[str] | None = None) -> None:
    train(parse_policy_cli(TD3Config, argv, description="Train asymmetric TD3 on SO101BowlingEnv."))


if __name__ == "__main__":
    main()

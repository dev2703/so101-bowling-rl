"""History-stacked asymmetric PPO trainer (K=4 SysID) for SO101BowlingEnv."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
from functools import partial
import math
from pathlib import Path
from time import perf_counter

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn

from so101_bowling import SO101BowlingEnv, load_config, parse_policy_cli
from so101_bowling.env import OBS_LAYOUT_VERSION
from so101_bowling.policy import ActorCritic, RunningObsNorm, load_resume_checkpoint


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


@dataclass(frozen=True)
class PPOHistoryConfig:
    total_steps: int = 2_000_000
    rollout_steps: int = 8192
    epochs: int = 8
    batch_size: int = 512
    lr: float = 3e-4
    lr_schedule: str = "cosine"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    target_kl: float = 0.03
    vf_coef: float = 0.5
    ent_coef: float = 0.002
    max_grad_norm: float = 0.5
    hidden: int = 256
    history_len: int = 4
    seed: int = 0
    out: str = "checkpoints/ppo_hist.pt"
    device: str = "auto"
    save_every: int = 100_000
    eval_every: int = 100_000
    eval_episodes: int = 100
    num_envs: int = 8
    dr: bool = True
    workspace_config: str = ""
    resume: str = ""


def _sync_rollout_model(rollout_model: ActorCritic, model: ActorCritic) -> None:
    if rollout_model is not model:
        rollout_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    rollout_model.eval()


def _make_env(dr: bool, workspace_config: str, history_len: int) -> ActorHistoryWrapper:
    """Top-level so AsyncVectorEnv workers can unpickle it under the spawn start method."""
    ws_cfg = load_config(workspace_config or None)
    return ActorHistoryWrapper(SO101BowlingEnv(cfg=ws_cfg, dr=dr), history_len=history_len)


def _make_vector_env(cfg: PPOHistoryConfig, num_envs: int) -> gym.vector.VectorEnv:
    env_fns = [
        partial(_make_env, dr=cfg.dr, workspace_config=cfg.workspace_config, history_len=cfg.history_len)
        for _ in range(num_envs)
    ]
    if num_envs > 1:
        return gym.vector.AsyncVectorEnv(
            env_fns, context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
    return gym.vector.SyncVectorEnv(env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def _compute_lr(cfg: PPOHistoryConfig, update_idx: int, total_updates: int) -> float:
    progress = min(1.0, max(0.0, update_idx / max(1, total_updates)))
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "linear":
        return cfg.lr * max(0.0, 1.0 - progress)
    if cfg.lr_schedule == "cosine":
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unsupported lr_schedule {cfg.lr_schedule!r}; expected 'linear', 'cosine', or 'constant'")


def _save_history_checkpoint(
    path: Path,
    model: ActorCritic,
    opt: torch.optim.Optimizer,
    actor_norm: RunningObsNorm,
    critic_norm: RunningObsNorm,
    actor_obs_dim: int,
    critic_obs_dim: int,
    act_dim: int,
    cfg: PPOHistoryConfig,
    base_actor_dim: int,
    obs_layout_version: int,
    global_step: int,
    best_score: tuple[float, float, float],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, object] = {}
    for prefix, norm in (("", actor_norm), ("critic_", critic_norm)):
        for name in ("mean", "std", "var"):
            stats[f"{prefix}obs_{name}"] = torch.from_numpy(getattr(norm, name).astype(np.float32))
        stats[f"{prefix}obs_count"] = float(norm.count)
    torch.save(
        {
            "obs_layout_version": obs_layout_version,
            "algo": "ppo_history",
            "history_len": int(cfg.history_len),
            "base_obs_dim": int(base_actor_dim),
            "workspace_config": cfg.workspace_config,
            "actor_state_dict": {k: v.detach().cpu() for k, v in model.actor.state_dict().items()},
            "critic_state_dict": {k: v.detach().cpu() for k, v in model.critic.state_dict().items()},
            "optimizer_state_dict": opt.state_dict(),
            "obs_dim": int(actor_obs_dim),
            "critic_obs_dim": int(critic_obs_dim),
            "act_dim": int(act_dim),
            **stats,
            "global_step": int(global_step),
            "best_score": [float(v) for v in best_score],
            "args": asdict(cfg),
        },
        path,
    )


def _evaluate_greedy(
    env: ActorHistoryWrapper, model: ActorCritic, actor_norm: RunningObsNorm, cfg: PPOHistoryConfig
) -> tuple[float, float, float, float, float]:
    """Mean (return, touch, legal, pins, strike) of the mean-action policy on fixed seeds."""
    results = []
    for ep in range(cfg.eval_episodes):
        obs, _ = env.reset(seed=10_000 + cfg.seed * 100 + ep)
        ep_ret, done, info = 0.0, False, {}
        while not done:
            act = model.actor.act(obs["actor"], actor_norm.mean, actor_norm.std)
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


def train(cfg: PPOHistoryConfig) -> Path:
    if cfg.history_len < 1:
        raise ValueError(f"history_len must be >= 1, got {cfg.history_len}")
    if cfg.lr_schedule not in ("linear", "cosine", "constant"):
        raise ValueError(f"Unsupported lr_schedule {cfg.lr_schedule!r}; expected 'linear', 'cosine', or 'constant'")

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)

    ws_cfg = load_config(cfg.workspace_config or None)
    num_envs = max(1, cfg.num_envs)
    envs = eval_env = probe_env = None
    try:
        probe_env = SO101BowlingEnv(cfg=ws_cfg, dr=cfg.dr)
        obs_layout_version = getattr(probe_env, "obs_layout_version", OBS_LAYOUT_VERSION)
        base_actor_dim = int(probe_env.observation_space["actor"].shape[0])
        probe_env.close()
        probe_env = None

        envs = _make_vector_env(cfg, num_envs)
        actor_obs_dim = int(envs.single_observation_space["actor"].shape[0])
        critic_obs_dim = int(envs.single_observation_space["critic"].shape[0])
        act_dim = int(envs.single_action_space.shape[0])
        if actor_obs_dim != cfg.history_len * base_actor_dim:
            raise RuntimeError(
                f"Expected stacked actor_obs_dim={cfg.history_len * base_actor_dim}, got {actor_obs_dim}"
            )

        actor_norm = RunningObsNorm(actor_obs_dim)
        critic_norm = RunningObsNorm(critic_obs_dim)

        model = ActorCritic(actor_obs_dim, act_dim, hidden=cfg.hidden, critic_obs_dim=critic_obs_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
        rollout_model = (
            model
            if device.type == "cpu"
            else ActorCritic(actor_obs_dim, act_dim, hidden=cfg.hidden, critic_obs_dim=critic_obs_dim)
        )

        out_path = Path(cfg.out)
        suffix = out_path.suffix or ".pt"
        latest_path = out_path.parent / f"{out_path.stem}_latest{suffix}"
        best_path = out_path.parent / f"{out_path.stem}_best{suffix}"

        global_step = 0
        best_score = (-float("inf"),) * 3
        if cfg.resume:
            ckpt = torch.load(Path(cfg.resume), map_location=device, weights_only=True)
            ckpt_hist = ckpt.get("history_len")
            if ckpt_hist is not None and int(ckpt_hist) != cfg.history_len:
                raise ValueError(f"Cannot resume: checkpoint history_len={ckpt_hist} != {cfg.history_len}")
            global_step, best_score = load_resume_checkpoint(
                cfg.resume,
                model,
                opt,
                actor_norm,
                critic_norm,
                device,
                expected_layout_version=obs_layout_version,
            )

        def save(path: Path) -> None:
            _save_history_checkpoint(
                path,
                model,
                opt,
                actor_norm,
                critic_norm,
                actor_obs_dim,
                critic_obs_dim,
                act_dim,
                cfg,
                base_actor_dim,
                obs_layout_version,
                global_step,
                best_score,
            )

        steps_per_env = max(1, cfg.rollout_steps // num_envs)
        batch_steps = steps_per_env * num_envs
        batch_size = min(cfg.batch_size, batch_steps)
        remaining_steps = max(0, cfg.total_steps - global_step)
        num_updates = (remaining_steps + batch_steps - 1) // batch_steps
        total_updates = max(1, (cfg.total_steps + batch_steps - 1) // batch_steps)
        start_update = global_step // batch_steps
        next_save_step = ((global_step // cfg.save_every) + 1) * cfg.save_every if cfg.save_every > 0 else 0
        next_eval_step = ((global_step // cfg.eval_every) + 1) * cfg.eval_every if cfg.eval_every > 0 else 0
        if cfg.eval_every > 0:
            eval_env = ActorHistoryWrapper(SO101BowlingEnv(cfg=ws_cfg, dr=cfg.dr), history_len=cfg.history_len)

        actor_obs_buf = torch.empty((steps_per_env, num_envs, actor_obs_dim), dtype=torch.float32)
        critic_obs_buf = torch.empty((steps_per_env, num_envs, critic_obs_dim), dtype=torch.float32)
        act_buf = torch.empty((steps_per_env, num_envs, act_dim), dtype=torch.float32)
        logp_buf = torch.empty((steps_per_env, num_envs), dtype=torch.float32)
        rew_buf = torch.empty((steps_per_env, num_envs), dtype=torch.float32)
        done_buf = torch.empty((steps_per_env, num_envs), dtype=torch.bool)
        val_buf = torch.empty((steps_per_env, num_envs), dtype=torch.float32)

        raw_obs, _ = envs.reset(seed=[cfg.seed + i for i in range(num_envs)])
        actor_norm.update(raw_obs["actor"])
        critic_norm.update(raw_obs["critic"])
        ep_rets = np.zeros(num_envs, dtype=np.float64)
        ep_count = 0
        recent: deque[tuple] = deque(maxlen=50)
        t0 = perf_counter()

        for update in range(1, num_updates + 1):
            opt.param_groups[0]["lr"] = _compute_lr(cfg, start_update + update - 1, total_updates)

            _sync_rollout_model(rollout_model, model)
            for t in range(steps_per_env):
                x_actor = torch.from_numpy(actor_norm.normalize(raw_obs["actor"]))
                x_critic = torch.from_numpy(critic_norm.normalize(raw_obs["critic"]))
                with torch.no_grad():
                    act, logp, _, val = rollout_model.get_action_and_value(x_actor, x_critic)
                act_np = np.clip(act.numpy(), -1.0, 1.0)
                raw_obs, reward, term, trunc, infos = envs.step(act_np)
                done = np.logical_or(term, trunc)

                actor_obs_buf[t].copy_(x_actor)
                critic_obs_buf[t].copy_(x_critic)
                act_buf[t].copy_(act)
                logp_buf[t].copy_(logp)
                rew_buf[t].copy_(torch.from_numpy(np.asarray(reward, dtype=np.float32)))
                done_buf[t].copy_(torch.from_numpy(done))
                val_buf[t].copy_(val)

                ep_rets += reward
                global_step += num_envs

                for i in np.flatnonzero(done):
                    if not infos["_final_info"][i]:
                        continue
                    fi = infos["final_info"]
                    outcome = fi["outcome"]
                    ep_count += 1
                    recent.append((
                        float(ep_rets[i]),
                        bool(fi["legal_delivery"][i]),
                        int(fi["credited_pins"][i]),
                        bool(fi["legal_strike"][i]),
                        bool(fi["touched_ball"][i]),
                        str(fi["end_reason"][i]),
                        float(outcome["shaping_reward"][i]),
                        float(outcome["contact_reward"][i]),
                        float(outcome["cost_reward"][i]),
                        float(outcome["launch_reward"][i]),
                        float(outcome["approach_reward"][i]),
                        float(outcome["pin_reward"][i]),
                        float(outcome["penalty_reward"][i]),
                    ))
                    ep_rets[i] = 0.0
                actor_norm.update(raw_obs["actor"])
                critic_norm.update(raw_obs["critic"])

            with torch.no_grad():
                next_val = rollout_model.value(torch.from_numpy(critic_norm.normalize(raw_obs["critic"])))

            adv = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
            last_gae = torch.zeros(num_envs, dtype=torch.float32)
            for t in reversed(range(steps_per_env)):
                non_term = (~done_buf[t]).float()
                nv = next_val if t == steps_per_env - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * nv * non_term - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            returns = adv + val_buf

            adv = adv.flatten()
            b_actor_obs = actor_obs_buf.flatten(0, 1).to(device)
            b_critic_obs = critic_obs_buf.flatten(0, 1).to(device)
            b_act = act_buf.flatten(0, 1).to(device)
            b_logp = logp_buf.flatten().to(device)
            b_val = val_buf.flatten().to(device)
            b_adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).to(device)
            b_ret = returns.flatten().to(device)

            model.train()
            last_approx_kl = 0.0
            for _epoch in range(cfg.epochs):
                perm = rng.permutation(batch_steps)
                epoch_kls: list[float] = []
                for start in range(0, batch_steps, batch_size):
                    mb = perm[start : start + batch_size]
                    _, new_logp, ent, new_val = model.get_action_and_value(
                        b_actor_obs[mb], b_critic_obs[mb], b_act[mb]
                    )
                    logratio = new_logp - b_logp[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                    epoch_kls.append(float(approx_kl.item()))

                    pg1 = -b_adv[mb] * ratio
                    pg2 = -b_adv[mb] * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    if cfg.clip_vloss:
                        v_unclipped = (new_val - b_ret[mb]) ** 2
                        v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                        v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - b_ret[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()

                    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent.mean()

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.actor.parameters(), cfg.max_grad_norm)
                    nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.max_grad_norm)
                    opt.step()

                last_approx_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
                if cfg.target_kl > 0.0 and last_approx_kl > cfg.target_kl:
                    break

            if cfg.eval_every > 0 and global_step >= next_eval_step:
                _sync_rollout_model(rollout_model, model)
                det_ret, e_touch, e_leg, e_pin, e_str = _evaluate_greedy(
                    eval_env, rollout_model, actor_norm, cfg
                )
                print(
                    f"EVAL step={global_step:7d} det_ret={det_ret:6.2f} touch={e_touch:.2f} "
                    f"legal={e_leg:.2f} pins={e_pin:.2f} strike={e_str:.2f}",
                    flush=True,
                )
                eval_score = (e_pin, e_str, det_ret) if obs_layout_version == 4 else (e_str, e_pin, det_ret)
                if eval_score > best_score:
                    best_score = eval_score
                    save(best_path)
                while global_step >= next_eval_step:
                    next_eval_step += cfg.eval_every

            if cfg.save_every > 0 and global_step >= next_save_step:
                step_path = out_path.parent / f"{out_path.stem}_step_{global_step}{suffix}"
                save(step_path)
                save(latest_path)
                while global_step >= next_save_step:
                    next_save_step += cfg.save_every

            if update == 1 or update % max(1, num_updates // 20) == 0 or update == num_updates:
                if recent:
                    m_ret = float(np.mean([r[0] for r in recent]))
                    m_leg = float(np.mean([r[1] for r in recent]))
                    m_pin = float(np.mean([r[2] for r in recent]))
                    m_str = float(np.mean([r[3] for r in recent]))
                    m_touch = float(np.mean([r[4] for r in recent]))
                    m_parts = [float(np.mean([r[k] for r in recent])) for k in range(6, 13)]
                    top = ",".join(
                        f"{reason}:{count / len(recent):.0%}"
                        for reason, count in Counter(r[5] for r in recent).most_common(2)
                    )
                else:
                    m_ret = m_leg = m_pin = m_str = m_touch = 0.0
                    m_parts = [0.0] * 7
                    top = "none"
                sps = global_step / max(1e-6, perf_counter() - t0)
                shp, cnt, cst, lch, app, pin, pen = m_parts
                print(
                    f"step={global_step:7d}/{cfg.total_steps} eps={ep_count:4d} "
                    f"ret={m_ret:6.2f} touch={m_touch:.2f} legal={m_leg:.2f} pins={m_pin:.2f} "
                    f"strike={m_str:.2f} kl={last_approx_kl:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"sps={sps:.0f} | R[shp={shp:.2f} cnt={cnt:.2f} cst={cst:.2f} lch={lch:.2f} "
                    f"app={app:.2f} pin={pin:.2f} pen={pen:.2f}] top={top}",
                    flush=True,
                )

        save(out_path)
        save(latest_path)
        print(f"Saved checkpoint to {out_path}", flush=True)
        return out_path
    finally:
        if probe_env is not None:
            probe_env.close()
        if envs is not None:
            envs.close()
        if eval_env is not None:
            eval_env.close()


def main(argv: list[str] | None = None) -> None:
    train(parse_policy_cli(PPOHistoryConfig, argv, description="Train History-Stacked PPO on SO101BowlingEnv."))


if __name__ == "__main__":
    main()

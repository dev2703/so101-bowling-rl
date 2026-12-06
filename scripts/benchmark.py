"""Unified multi-algo and servo-lag benchmark for SO-101 bowling checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import importlib
import json
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from so101_bowling import SO101BowlingEnv, load_config
from so101_bowling.config import WorkspaceConfig
from so101_bowling.env import OBS_LAYOUT_VERSION
from so101_bowling.policy import Actor
from so101_bowling.scorer import DeliveryPhase

try:
    from scripts.train_ppo_history import ActorHistoryWrapper
except ImportError:
    from train_ppo_history import ActorHistoryWrapper


class _LaggedArmEnv(SO101BowlingEnv):
    """SO101BowlingEnv with 1st-order servo lag tau and 12 deg/step relative target cap at 20 Hz."""

    def __init__(
        self,
        cfg: WorkspaceConfig | None = None,
        *,
        tau_s: float = 0.05,
        max_relative_deg: float = 12.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(cfg=cfg, seed=seed, dr=False)
        self.tau_s = float(tau_s)
        self.max_relative_rad = math.radians(max_relative_deg)
        self._lag_q = np.zeros(len(self.ids.active_qpos_addrs), dtype=np.float64)
        self._q0: np.ndarray | None = None
        self._q1: np.ndarray | None = None
        self._sub = 0
        self.peak_tracking_err_rad = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._sub = 0
        self._q0 = None
        self._q1 = None
        obs, info = super().reset(seed=seed, options=options)
        self._lag_q = self.data.qpos[self.ids.active_qpos_addrs].copy()
        self.peak_tracking_err_rad = 0.0
        return obs, info

    def step(self, action):
        self._sub = 0
        return super().step(action)

    def _advance(self):
        if self._sub < self.substeps:
            qa, va = self.ids.active_qpos_addrs, self.ids.active_qvel_addrs
            if self._sub == 0:
                self._q0 = self._lag_q.copy()
                delta = np.clip(self._cmd_target - self._q0, -self.max_relative_rad, self.max_relative_rad)
                clipped_target = self._q0 + delta
                alpha = 1.0 - math.exp(-self._control_dt / self.tau_s) if self.tau_s > 0.0 else 1.0
                self._q1 = self._q0 + alpha * (clipped_target - self._q0)
                self._lag_q = self._q1.copy()
                err = float(np.max(np.abs(self._cmd_target - self._q1)))
                if err > self.peak_tracking_err_rad:
                    self.peak_tracking_err_rad = err
            s0, s1 = self._sub / self.substeps, (self._sub + 1) / self.substeps
            self.data.qpos[qa] = self._q0 + s0 * (self._q1 - self._q0)
            self.data.qvel[va] = (self._q1 - self._q0) / self._control_dt
            self.data.ctrl[self.ids.active_actuator_ids] = self._q0 + s1 * (self._q1 - self._q0)
        self._sub += 1
        snap = super()._advance()
        end_of_step = self._sub == self.substeps or self.scorer.phase == DeliveryPhase.INVALID
        if self._sub <= self.substeps and end_of_step and self._q1 is not None:
            self.data.qpos[self.ids.active_qpos_addrs] = self._q1
        return snap


class _PhysicalLaggedArmEnv(SO101BowlingEnv):
    """SO101BowlingEnv with calibrated STS3215 actuator dynamics, 1-tick delay, and servo tau."""

    STS3215_KP = 18.5
    STS3215_KV = 1.35
    STS3215_DAMPING = 0.70
    STS3215_FRICTIONLOSS = 0.18
    STS3215_FORCERANGE = (-1.47, 1.47)

    def __init__(
        self,
        cfg: WorkspaceConfig | None = None,
        *,
        tau_s: float = 0.05,
        seed: int | None = None,
    ) -> None:
        super().__init__(cfg=cfg, seed=seed, dr=False)
        self.tau_s = float(tau_s)
        if not math.isfinite(self.tau_s) or self.tau_s < 0.0:
            raise ValueError(f"tau_s must be finite and >= 0, got {tau_s!r}")
        self._sub = 0
        self._step_ctrl_target = self._active_home.copy()
        self.peak_tracking_err_rad = 0.0
        self._apply_sts3215_dynamics()

    def _apply_sts3215_dynamics(self) -> None:
        m = self.model
        aids, dofs = self.ids.active_actuator_ids, self.ids.active_qvel_addrs
        m.actuator_gainprm[aids, 0] = self.STS3215_KP
        m.actuator_biasprm[aids, 1] = -self.STS3215_KP
        m.actuator_biasprm[aids, 2] = -self.STS3215_KV
        m.dof_damping[dofs] = self.STS3215_DAMPING
        m.dof_frictionloss[dofs] = self.STS3215_FRICTIONLOSS
        m.actuator_forcerange[aids] = self.STS3215_FORCERANGE
        self._servo_alpha = (
            1.0 - math.exp(-self.cfg.robot.physics_dt / self.tau_s) if self.tau_s > 0.0 else 0.0
        )

    def _restore_nominal_model(self) -> None:
        super()._restore_nominal_model()
        self._apply_sts3215_dynamics()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._sub = 0
        obs, info = super().reset(seed=seed, options=options)
        self._action_delay = 1
        self._dr_params[self._i_delay] = float(self._action_delay)
        self._target_queue = deque([self._cmd_target.copy()])
        self._lag_ctrl = self._cmd_target.copy()
        self._step_ctrl_target = self._cmd_target.copy()
        self.peak_tracking_err_rad = 0.0
        obs = self._observation(self._prev_q_obs, np.zeros_like(self._prev_q_obs))
        return obs, info

    def step(self, action):
        self._sub = 0
        out = super().step(action)
        err = float(np.max(np.abs(self._cmd_target - self.data.qpos[self.ids.active_qpos_addrs])))
        if err > self.peak_tracking_err_rad:
            self.peak_tracking_err_rad = err
        return out

    def _advance(self):
        if self._sub < self.substeps:
            if self._sub == 0:
                self._step_ctrl_target = self.data.ctrl[self.ids.active_actuator_ids].copy()
            if self._servo_alpha > 0.0:
                self._lag_ctrl += self._servo_alpha * (self._step_ctrl_target - self._lag_ctrl)
                self._hold(self._lag_ctrl)
            else:
                self._hold(self._step_ctrl_target)
        self._sub += 1
        return super()._advance()


def _make_lag_env(ws_cfg: WorkspaceConfig, tau_s: float, lag_mode: str) -> SO101BowlingEnv:
    if lag_mode == "physical":
        return _PhysicalLaggedArmEnv(cfg=ws_cfg, tau_s=tau_s)
    if lag_mode == "kinematic":
        return _LaggedArmEnv(cfg=ws_cfg, tau_s=tau_s)
    raise ValueError(f"Unsupported lag_mode {lag_mode!r}; expected 'physical' or 'kinematic'")


def parse_lag_taus(raw: str) -> list[float]:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "none":
        return []
    taus = [float(tok.strip()) for tok in cleaned.split(",") if tok.strip()]
    for tau in taus:
        if not math.isfinite(tau) or tau < 0.0:
            raise ValueError(f"Lag tau must be finite and >= 0, got {tau!r}")
    return taus


def _load_checkpoint_policy(
    ckpt_path: Path, base_env: SO101BowlingEnv
) -> tuple[str, int, Any, np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    algo = str(ckpt.get("algo", "ppo"))
    args_dict = ckpt.get("args", {}) if isinstance(ckpt.get("args"), dict) else {}
    history_len = int(ckpt.get("history_len", args_dict.get("history_len", 1)))
    if history_len < 1:
        raise ValueError(f"{ckpt_path}: invalid history_len={history_len}")

    expected_layout = getattr(base_env, "obs_layout_version", OBS_LAYOUT_VERSION)
    ckpt_layout = ckpt.get("obs_layout_version")
    if ckpt_layout != expected_layout:
        raise ValueError(
            f"{ckpt_path}: obs_layout_version={ckpt_layout!r} does not match env {expected_layout!r}"
        )

    base_actor_dim = int(base_env.observation_space["actor"].shape[0])
    expected_obs_dim = base_actor_dim * history_len
    expected_act_dim = int(base_env.action_space.shape[0])

    if algo in ("ppo", "ppo_history"):
        obs_dim = int(ckpt["obs_dim"])
        act_dim = int(ckpt["act_dim"])
        if obs_dim != expected_obs_dim:
            raise ValueError(
                f"{ckpt_path}: obs_dim={obs_dim} != expected {expected_obs_dim} "
                f"(base={base_actor_dim}, history_len={history_len})"
            )
        if act_dim != expected_act_dim:
            raise ValueError(f"{ckpt_path}: act_dim={act_dim} != env {expected_act_dim}")
        hidden = int(args_dict.get("hidden", 128))
        actor = Actor(obs_dim, act_dim, hidden=hidden)
        actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        actor.eval()
        obs_mean = ckpt["obs_mean"].numpy().astype(np.float32)
        obs_std = ckpt["obs_std"].numpy().astype(np.float32)
    elif algo in ("sac", "td3"):
        try:
            algos_mod = importlib.import_module("so101_bowling.algos")
            load_offpolicy_actor = getattr(algos_mod, "load_offpolicy_actor")
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                f"{ckpt_path}: algo={algo!r} requires so101_bowling.algos.load_offpolicy_actor"
            ) from exc
        actor, obs_mean, obs_std = load_offpolicy_actor(ckpt_path)
        obs_mean = np.asarray(obs_mean, dtype=np.float32)
        obs_std = np.asarray(obs_std, dtype=np.float32)
    else:
        raise ValueError(f"{ckpt_path}: unsupported checkpoint algo {algo!r}")

    if obs_mean.shape != (expected_obs_dim,) or obs_std.shape != (expected_obs_dim,):
        raise ValueError(
            f"{ckpt_path}: obs_mean/obs_std shape {obs_mean.shape}/{obs_std.shape} != ({expected_obs_dim},)"
        )
    if not (np.isfinite(obs_mean).all() and np.isfinite(obs_std).all() and (obs_std > 0.0).all()):
        raise ValueError(f"{ckpt_path}: obs_mean/obs_std must be finite with obs_std > 0")
    return algo, history_len, actor, obs_mean, obs_std


def _wrap_for_history(env: SO101BowlingEnv, history_len: int) -> gym.Env:
    return ActorHistoryWrapper(env, history_len=history_len) if history_len > 1 else env


def _eval_env(
    env: gym.Env,
    actor: Any,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    episodes: int,
    seed: int,
    presets: tuple[str, ...] = (),
) -> tuple[dict[str, Any], float]:
    returns: list[float] = []
    legals: list[bool] = []
    hits: list[bool] = []
    strikes: list[bool] = []
    pins: list[int] = []
    legal_speeds: list[float] = []
    legal_angles_deg: list[float] = []
    reasons: Counter[str] = Counter()
    peak_err = 0.0

    for ep in range(episodes):
        reset_opts = {"preset": presets[ep % len(presets)]} if presets else None
        obs, _ = env.reset(seed=seed + ep, options=reset_opts)
        done = False
        ep_ret = 0.0
        info: dict[str, Any] = {}
        while not done:
            act = actor.act(obs["actor"], obs_mean, obs_std, deterministic=True)
            obs, reward, term, trunc, info = env.step(act)
            ep_ret += float(reward)
            done = bool(term or trunc)
        legal = bool(info.get("legal_delivery", False))
        credited = int(info.get("credited_pins", 0))
        strike = bool(info.get("legal_strike", False))
        reason = str(info.get("end_reason", "unknown"))
        returns.append(ep_ret)
        legals.append(legal)
        hits.append(credited > 0)
        strikes.append(strike)
        pins.append(credited)
        reasons[reason] += 1
        if legal:
            outcome = info.get("outcome", {})
            legal_speeds.append(float(outcome.get("launch_speed", 0.0)))
            legal_angles_deg.append(math.degrees(abs(float(outcome.get("launch_angle_err_rad", 0.0)))))
        unwrapped = env.unwrapped
        if hasattr(unwrapped, "peak_tracking_err_rad"):
            peak_err = max(peak_err, float(unwrapped.peak_tracking_err_rad))

    metrics = {
        "episodes": int(episodes),
        "legal_rate": float(np.mean(legals)) if legals else 0.0,
        "hit_rate": float(np.mean(hits)) if hits else 0.0,
        "strike_rate": float(np.mean(strikes)) if strikes else 0.0,
        "mean_pins": float(np.mean(pins)) if pins else 0.0,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "median_launch_speed": float(np.median(legal_speeds)) if legal_speeds else 0.0,
        "median_angle_deg": float(np.median(legal_angles_deg)) if legal_angles_deg else 0.0,
        "end_reasons": dict(reasons),
    }
    return metrics, peak_err


def _format_markdown(results: list[dict[str, Any]], lag_taus: list[float]) -> str:
    lines = [
        "| Checkpoint | Algo | H | NoDR Strike | NoDR Pins | DR Legal | DR Hit | DR Strike | DR Pins | DR Return | Speed (m/s) | Angle (deg) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        nodr = r["NoDR"]
        dr = r["DR_heldout"]
        name = Path(r["checkpoint"]).name
        lines.append(
            f"| {name} | {r['algo']} | {r['history_len']} | "
            f"{nodr['strike_rate']:.2f} | {nodr['mean_pins']:.2f} | "
            f"{dr['legal_rate']:.2f} | {dr['hit_rate']:.2f} | {dr['strike_rate']:.2f} | "
            f"{dr['mean_pins']:.2f} | {dr['mean_return']:.2f} | "
            f"{dr['median_launch_speed']:.2f} | {dr['median_angle_deg']:.1f} |"
        )
    if lag_taus and any("LagStress" in r and r["LagStress"] for r in results):
        lines.extend([
            "",
            "| Checkpoint | tau (s) | Legal | Pins | Strike | Peak Track Err (rad) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in results:
            name = Path(r["checkpoint"]).name
            for tau_key, m in r.get("LagStress", {}).items():
                lines.append(
                    f"| {name} | {tau_key} | {m['legal']:.2f} | {m['pins']:.2f} | "
                    f"{m['strike']:.2f} | {m['peak_tracking_err_rad']:.3f} |"
                )
    return "\n".join(lines)


def run_benchmark(
    checkpoints: list[str],
    *,
    workspace_config: str | None = None,
    dr_episodes: int = 200,
    nodr_episodes: int = 20,
    seed: int = 50000,
    lag_taus: list[float] | None = None,
    lag_mode: str = "physical",
    out_json: str | None = None,
) -> dict[str, Any]:
    if lag_mode not in ("physical", "kinematic"):
        raise ValueError(f"Unsupported lag_mode {lag_mode!r}; expected 'physical' or 'kinematic'")
    ws_cfg = load_config(workspace_config or None)
    taus = [] if lag_taus is None else lag_taus
    can_lag = len(taus) > 0
    nodr_presets = ws_cfg.dr.scene_presets if ws_cfg.dr.scene_presets else ()

    results: list[dict[str, Any]] = []
    probe_env = SO101BowlingEnv(cfg=ws_cfg, dr=False)
    try:
        for raw_ckpt in checkpoints:
            ckpt_path = Path(raw_ckpt)
            algo, history_len, actor, obs_mean, obs_std = _load_checkpoint_policy(ckpt_path, probe_env)

            nodr_env = _wrap_for_history(SO101BowlingEnv(cfg=ws_cfg, dr=False), history_len)
            try:
                nodr_metrics, _ = _eval_env(
                    nodr_env,
                    actor,
                    obs_mean,
                    obs_std,
                    episodes=nodr_episodes,
                    seed=seed,
                    presets=nodr_presets,
                )
            finally:
                nodr_env.close()

            dr_env = _wrap_for_history(SO101BowlingEnv(cfg=ws_cfg, dr=True), history_len)
            try:
                dr_metrics, _ = _eval_env(
                    dr_env, actor, obs_mean, obs_std, episodes=dr_episodes, seed=seed
                )
            finally:
                dr_env.close()

            lag_metrics: dict[str, dict[str, float]] = {}
            if can_lag:
                lag_episodes = max(1, nodr_episodes)
                for tau in taus:
                    lag_env = _wrap_for_history(_make_lag_env(ws_cfg, tau, lag_mode), history_len)
                    try:
                        m, peak_err = _eval_env(
                            lag_env, actor, obs_mean, obs_std, episodes=lag_episodes, seed=seed
                        )
                    finally:
                        lag_env.close()
                    tau_key = f"{tau:g}"
                    lag_metrics[tau_key] = {
                        "tau": float(tau),
                        "strike": float(m["strike_rate"]),
                        "pins": float(m["mean_pins"]),
                        "legal": float(m["legal_rate"]),
                        "peak_tracking_err_rad": float(peak_err),
                    }

            entry: dict[str, Any] = {
                "checkpoint": str(ckpt_path),
                "algo": algo,
                "history_len": history_len,
                "NoDR": nodr_metrics,
                "DR_heldout": dr_metrics,
            }
            if can_lag:
                entry["LagStress"] = lag_metrics
            results.append(entry)
    finally:
        probe_env.close()

    report = {
        "seed": int(seed),
        "dr_episodes": int(dr_episodes),
        "nodr_episodes": int(nodr_episodes),
        "lag_taus": [float(t) for t in taus] if can_lag else [],
        "lag_mode": lag_mode,
        "workspace_config": workspace_config or "",
        "results": results,
    }
    print(_format_markdown(results, taus if can_lag else []), flush=True)
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark PPO / PPO-History / SAC / TD3 bowling checkpoints.")
    p.add_argument("--checkpoints", nargs="+", required=True, help="One or more .pt checkpoint paths.")
    p.add_argument("--workspace-config", type=str, default=None, help="Optional workspace YAML path.")
    p.add_argument("--dr-episodes", type=int, default=200, help="Number of held-out DR episodes.")
    p.add_argument("--nodr-episodes", type=int, default=20, help="Number of NoDR episodes.")
    p.add_argument("--seed", type=int, default=50000, help="Starting evaluation seed.")
    p.add_argument(
        "--lag-taus",
        type=str,
        default="0.05,0.08,0.10,0.12",
        help="Comma-separated servo lag taus in seconds, or 'none' / '' to skip.",
    )
    p.add_argument(
        "--lag-mode",
        choices=["physical", "kinematic"],
        default="physical",
        help="Servo lag stress model: 'physical' (STS3215 actuator dynamics) or 'kinematic' (_LaggedArmEnv).",
    )
    p.add_argument("--out-json", type=str, default=None, help="Optional path to write JSON benchmark report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_benchmark(
        args.checkpoints,
        workspace_config=args.workspace_config,
        dr_episodes=args.dr_episodes,
        nodr_episodes=args.nodr_episodes,
        seed=args.seed,
        lag_taus=parse_lag_taus(args.lag_taus),
        lag_mode=args.lag_mode,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()

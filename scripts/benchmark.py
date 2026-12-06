"""Unified multi-algo and servo-lag benchmark for SO-101 bowling checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from so101_bowling import SO101BowlingEnv, load_config
from so101_bowling.config import WorkspaceConfig
from so101_bowling.env import OBS_LAYOUT_VERSION, START_POSE_PRESETS
from so101_bowling.policy import ActorHistoryWrapper, load_any_actor
from so101_bowling.scorer import DeliveryPhase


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
    expected_layout = getattr(base_env, "obs_layout_version", OBS_LAYOUT_VERSION)
    actor, obs_mean, obs_std, meta = load_any_actor(
        ckpt_path, expected_layout_version=expected_layout
    )
    algo = str(meta["algo"])
    history_len = int(meta["history_len"])
    base_actor_dim = int(base_env.observation_space["actor"].shape[0])
    expected_obs_dim = base_actor_dim * history_len
    expected_act_dim = int(base_env.action_space.shape[0])

    obs_mean = np.asarray(obs_mean, dtype=np.float32)
    obs_std = np.asarray(obs_std, dtype=np.float32)
    if obs_mean.shape != (expected_obs_dim,) or obs_std.shape != (expected_obs_dim,):
        raise ValueError(
            f"{ckpt_path}: obs_mean/obs_std shape {obs_mean.shape}/{obs_std.shape} "
            f"!= ({expected_obs_dim},) (base={base_actor_dim}, history_len={history_len})"
        )
    if not (np.isfinite(obs_mean).all() and np.isfinite(obs_std).all() and (obs_std > 0.0).all()):
        raise ValueError(f"{ckpt_path}: obs_mean/obs_std must be finite with obs_std > 0")

    out_dim: int | None = None
    if hasattr(actor, "mean") and hasattr(actor.mean, "out_features"):
        out_dim = int(actor.mean.out_features)
    elif hasattr(actor, "net"):
        for layer in reversed(list(actor.net)):
            if hasattr(layer, "out_features"):
                out_dim = int(layer.out_features)
                break
    if out_dim is not None and out_dim != expected_act_dim:
        raise ValueError(f"{ckpt_path}: act_dim={out_dim} != env {expected_act_dim}")
    return algo, history_len, actor, obs_mean, obs_std


def _wrap_for_history(env: SO101BowlingEnv, history_len: int) -> gym.Env:
    return ActorHistoryWrapper(env, history_len=history_len) if history_len > 1 else env


def _summarize_buckets(
    buckets: dict[str, list[tuple[bool, bool, bool, int, float]]],
) -> dict[str, dict[str, Any]]:
    """Summarize per-preset or per-start-pose episode tuples into metric dicts."""
    return {
        name: {
            "episodes": len(rows),
            "legal_rate": float(np.mean([r[0] for r in rows])),
            "hit_rate": float(np.mean([r[1] for r in rows])),
            "strike_rate": float(np.mean([r[2] for r in rows])),
            "mean_pins": float(np.mean([r[3] for r in rows])),
            "mean_return": float(np.mean([r[4] for r in rows])),
        }
        for name, rows in buckets.items()
    }


def _aggregate_hw_metrics(hw_list: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate episode-level ``info['hw_metrics']`` dicts across evaluation episodes."""
    if not hw_list:
        return {}
    return {
        "mean_peak_tracking_err_rad": float(np.mean([h.get("peak_tracking_err_rad", 0.0) for h in hw_list])),
        "max_peak_tracking_err_rad": float(np.max([h.get("peak_tracking_err_rad", 0.0) for h in hw_list])),
        "mean_rms_tracking_err_rad": float(np.mean([h.get("rms_tracking_err_rad", 0.0) for h in hw_list])),
        "mean_backlash_deadband_ticks": float(np.mean([h.get("backlash_deadband_ticks", 0.0) for h in hw_list])),
        "mean_backlash_lost_motion_rad": float(np.mean([h.get("backlash_lost_motion_rad", 0.0) for h in hw_list])),
        "mean_stiction_stall_ticks": float(np.mean([h.get("stiction_stall_ticks", 0.0) for h in hw_list])),
        "mean_max_elbow_sag_rad": float(np.mean([h.get("max_elbow_sag_rad", 0.0) for h in hw_list])),
        "max_elbow_sag_rad": float(np.max([h.get("max_elbow_sag_rad", 0.0) for h in hw_list])),
        "mean_action_saturation_rate": float(np.mean([h.get("action_saturation_rate", 0.0) for h in hw_list])),
    }


def _eval_env(
    env: gym.Env,
    actor: Any,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    *,
    episodes: int,
    seed: int,
    presets: tuple[str, ...] = (),
    start_poses: tuple[str, ...] = (),
) -> tuple[dict[str, Any], float]:
    returns: list[float] = []
    legals: list[bool] = []
    hits: list[bool] = []
    strikes: list[bool] = []
    pins: list[int] = []
    legal_speeds: list[float] = []
    legal_angles_deg: list[float] = []
    reasons: Counter[str] = Counter()
    hw_list: list[dict[str, Any]] = []
    preset_buckets: dict[str, list[tuple[bool, bool, bool, int, float]]] = defaultdict(list)
    pose_buckets: dict[str, list[tuple[bool, bool, bool, int, float]]] = defaultdict(list)
    peak_err = 0.0

    for ep in range(episodes):
        reset_opts: dict[str, str] = {}
        if presets and start_poses:
            pose_idx = ep % len(start_poses)
            cycle_idx = ep // len(start_poses)
            reset_opts["start_pose"] = start_poses[pose_idx]
            reset_opts["preset"] = presets[cycle_idx % len(presets)]
            ep_seed = seed + cycle_idx
        else:
            if presets:
                reset_opts["preset"] = presets[ep % len(presets)]
            if start_poses:
                reset_opts["start_pose"] = start_poses[ep % len(start_poses)]
            ep_seed = seed + ep
        obs, _ = env.reset(seed=ep_seed, options=reset_opts or None)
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

        hw = info.get("hw_metrics")
        hw_dict = hw if isinstance(hw, dict) else {}
        if hw_dict:
            hw_list.append(hw_dict)
        unwrapped = env.unwrapped
        if hasattr(unwrapped, "peak_tracking_err_rad"):
            peak_err = max(peak_err, float(unwrapped.peak_tracking_err_rad))
        elif "peak_tracking_err_rad" in hw_dict:
            peak_err = max(peak_err, float(hw_dict["peak_tracking_err_rad"]))

        ep_row = (legal, credited > 0, strike, credited, ep_ret)
        preset_name = hw_dict.get("preset") or reset_opts.get("preset")
        if preset_name:
            preset_buckets[str(preset_name)].append(ep_row)
        pose_name = hw_dict.get("start_pose") or reset_opts.get("start_pose")
        if pose_name:
            pose_buckets[str(pose_name)].append(ep_row)

    metrics: dict[str, Any] = {
        "episodes": int(episodes),
        "legal_rate": float(np.mean(legals)) if legals else 0.0,
        "hit_rate": float(np.mean(hits)) if hits else 0.0,
        "strike_rate": float(np.mean(strikes)) if strikes else 0.0,
        "mean_pins": float(np.mean(pins)) if pins else 0.0,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "median_launch_speed": float(np.median(legal_speeds)) if legal_speeds else 0.0,
        "median_angle_deg": float(np.median(legal_angles_deg)) if legal_angles_deg else 0.0,
        "end_reasons": dict(reasons),
        "by_preset": _summarize_buckets(preset_buckets),
        "by_start_pose": _summarize_buckets(pose_buckets),
    }
    if hw_list:
        metrics["hw_metrics"] = _aggregate_hw_metrics(hw_list)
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
    if any(r.get("DR_heldout", {}).get("hw_metrics") for r in results):
        lines.extend([
            "",
            "### Hardware Diagnostics (DR)",
            "| Checkpoint | Peak Err | RMS Err | Lash Ticks | Lost Motion | Stall Ticks | Max Sag | Sat Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in results:
            hw = r.get("DR_heldout", {}).get("hw_metrics")
            if not hw:
                continue
            name = Path(r["checkpoint"]).name
            lines.append(
                f"| {name} | {hw.get('mean_peak_tracking_err_rad', 0.0):.3f} | "
                f"{hw.get('mean_rms_tracking_err_rad', 0.0):.3f} | "
                f"{hw.get('mean_backlash_deadband_ticks', 0.0):.1f} | "
                f"{hw.get('mean_backlash_lost_motion_rad', 0.0):.4f} | "
                f"{hw.get('mean_stiction_stall_ticks', 0.0):.1f} | "
                f"{hw.get('mean_max_elbow_sag_rad', 0.0):.3f} | "
                f"{hw.get('mean_action_saturation_rate', 0.0):.3f} |"
            )
    if any("StartPoses" in r and r["StartPoses"] for r in results):
        lines.extend([
            "",
            "### Start-Pose Breakdown",
            "| Checkpoint | Start Pose | Episodes | Legal | Hit | Strike | Pins | Return |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in results:
            sp = r.get("StartPoses")
            if not sp:
                continue
            name = Path(r["checkpoint"]).name
            for pose_name, pm in sp.get("by_start_pose", {}).items():
                lines.append(
                    f"| {name} | {pose_name} | {pm['episodes']} | {pm['legal_rate']:.2f} | "
                    f"{pm['hit_rate']:.2f} | {pm['strike_rate']:.2f} | {pm['mean_pins']:.2f} | "
                    f"{pm['mean_return']:.2f} |"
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
    eval_start_poses: bool = False,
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

            lag_metrics: dict[str, dict[str, Any]] = {}
            if can_lag:
                lag_episodes = max(1, nodr_episodes)
                for tau in taus:
                    lag_env = _wrap_for_history(_make_lag_env(ws_cfg, tau, lag_mode), history_len)
                    try:
                        m, peak_err = _eval_env(
                            lag_env,
                            actor,
                            obs_mean,
                            obs_std,
                            episodes=lag_episodes,
                            seed=seed,
                            presets=nodr_presets,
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
                        "hw_metrics": m.get("hw_metrics", {}),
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
            if eval_start_poses:
                poses = tuple(ws_cfg.dr.start_pose_presets) or tuple(START_POSE_PRESETS.keys())
                eps_per_pose = max(1, math.ceil(nodr_episodes / len(poses)))
                pose_episodes = len(poses) * eps_per_pose
                pose_env = _wrap_for_history(SO101BowlingEnv(cfg=ws_cfg, dr=False), history_len)
                try:
                    pose_metrics, _ = _eval_env(
                        pose_env,
                        actor,
                        obs_mean,
                        obs_std,
                        episodes=pose_episodes,
                        seed=seed,
                        presets=nodr_presets,
                        start_poses=poses,
                    )
                finally:
                    pose_env.close()
                entry["StartPoses"] = pose_metrics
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
    p.add_argument(
        "--eval-start-poses",
        action="store_true",
        default=False,
        help="Run an extra NoDR sweep cycling across start pose presets.",
    )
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
        eval_start_poses=args.eval_start_poses,
    )


if __name__ == "__main__":
    main()

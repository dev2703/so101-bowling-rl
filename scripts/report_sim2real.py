"""Aggregate and render sim-to-real training logs, benchmark JSONs, and real-robot .npz telemetry."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

ACTIVE_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
)

_NUM_RE = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_EVAL_RE = re.compile(
    rf"\bEVAL\s+step=\s*(\d+)\s+det_ret=\s*({_NUM_RE})\s+touch=\s*({_NUM_RE})\s+"
    rf"legal=\s*({_NUM_RE})\s+pins=\s*({_NUM_RE})\s+strike=\s*({_NUM_RE})"
)
_TRAIN_RE = re.compile(
    rf"\bstep=\s*(\d+)/(\d+)\s+eps=\s*(\d+)\s+ret=\s*({_NUM_RE})\s+touch=\s*({_NUM_RE})\s+"
    rf"legal=\s*({_NUM_RE})\s+pins=\s*({_NUM_RE})\s+strike=\s*({_NUM_RE})(?P<extra>.*?)\bsps=\s*({_NUM_RE})"
)
_REWARD_PARTS_RE = re.compile(r"\|\s*R\[([^\]]+)\]")
_KV_NUM_RE = re.compile(rf"([a-zA-Z_]+)=\s*({_NUM_RE})")
_TOP_RE = re.compile(r"\btop=([^\s]+)")
_SAVED_CKPT_RE = re.compile(r"Saved checkpoint to\s+(.+?)\s*$")


def _scalar_bool(arr: Any) -> bool:
    return bool(np.asarray(arr).item())


def _scalar_int(arr: Any) -> int:
    return int(np.asarray(arr).item())


def _scalar_str(arr: Any) -> str:
    val = np.asarray(arr).item()
    return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)


def _infer_algo_hint(
    path: Path,
    saved_checkpoint: str | None,
    train_points: list[dict[str, Any]],
) -> str:
    if any("kl" in pt or "lr" in pt for pt in train_points):
        return "ppo_history"
    if any("alpha" in pt for pt in train_points):
        return "sac"
    if any("sigma" in pt for pt in train_points):
        return "td3"
    if any("reward_parts" in pt for pt in train_points):
        return "ppo"
    hint_text = f"{path.name} {saved_checkpoint or ''}".lower()
    for token, algo in (("ppo_hist", "ppo_history"), ("history", "ppo_history"), ("sac", "sac"), ("td3", "td3"), ("ppo", "ppo")):
        if token in hint_text:
            return algo
    return "unknown"


def parse_train_log(path: Path) -> dict[str, Any]:
    """Parse training and EVAL progress lines from a trainer stdout log file."""
    log_path = Path(path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    train_points: list[dict[str, Any]] = []
    eval_points: list[dict[str, Any]] = []
    total_steps: int | None = None
    saved_checkpoint: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if (m_eval := _EVAL_RE.search(line)) is not None:
            eval_points.append({
                "step": int(m_eval.group(1)),
                "det_ret": float(m_eval.group(2)),
                "touch": float(m_eval.group(3)),
                "legal": float(m_eval.group(4)),
                "pins": float(m_eval.group(5)),
                "strike": float(m_eval.group(6)),
            })
            continue

        if (m_train := _TRAIN_RE.search(line)) is not None:
            step = int(m_train.group(1))
            tot = int(m_train.group(2))
            total_steps = tot
            point: dict[str, Any] = {
                "step": step,
                "total_steps": tot,
                "eps": int(m_train.group(3)),
                "ret": float(m_train.group(4)),
                "touch": float(m_train.group(5)),
                "legal": float(m_train.group(6)),
                "pins": float(m_train.group(7)),
                "strike": float(m_train.group(8)),
                "sps": float(m_train.group(10)),
            }
            extra = m_train.group("extra")
            for k, v in _KV_NUM_RE.findall(extra):
                point[k] = int(v) if k == "buf" else float(v)
            if (m_r := _REWARD_PARTS_RE.search(line)) is not None:
                point["reward_parts"] = {k: float(v) for k, v in _KV_NUM_RE.findall(m_r.group(1))}
            if (m_top := _TOP_RE.search(line)) is not None:
                point["top"] = m_top.group(1)
            train_points.append(point)
            continue

        if (m_saved := _SAVED_CKPT_RE.search(line)) is not None:
            saved_checkpoint = m_saved.group(1).strip()

    best_eval = (
        max(eval_points, key=lambda p: (p["pins"], p["strike"], p["det_ret"]))
        if eval_points
        else None
    )
    return {
        "path": str(log_path),
        "name": log_path.name,
        "algo_hint": _infer_algo_hint(log_path, saved_checkpoint, train_points),
        "total_steps": total_steps,
        "saved_checkpoint": saved_checkpoint,
        "train_points": train_points,
        "eval_points": eval_points,
        "best_eval": best_eval,
        "final_eval": eval_points[-1] if eval_points else None,
        "final_train": train_points[-1] if train_points else None,
    }


def _detect_npz_mode(keys: set[str]) -> str:
    if "obs_actor" in keys or "qd" in keys:
        return "tandem"
    if "paddle_sim" in keys or "interp_substeps" in keys:
        return "replay"
    if "q_sim" in keys:
        return "shadow"
    if "legal_strike" in keys:
        return "tandem"
    if {"t", "target", "q_real"}.issubset(keys):
        return "replay"
    return "unknown"


def _analyze_joint_steps(
    tgt: np.ndarray,
    q: np.ndarray,
    t: np.ndarray,
    *,
    dt_fallback: float,
    step_thresh_rad: float,
) -> dict[str, Any]:
    """Identify clean step commands (|d_target| >= step_thresh_rad held >= 8 ticks) and measure response."""
    n = len(tgt)
    dead_ticks_list: list[float] = []
    t90_list: list[float] = []
    tau_list: list[float] = []
    pos_errs: list[float] = []
    neg_errs: list[float] = []
    step_count = 0

    idx = 1
    while idx < n:
        d_tgt = float(tgt[idx] - tgt[idx - 1])
        if abs(d_tgt) < step_thresh_rad:
            idx += 1
            continue
        s0 = idx
        s1 = s0 + 1
        while s1 < n and abs(float(tgt[s1] - tgt[s0])) <= 1e-4:
            s1 += 1
        seg_len = s1 - s0
        if seg_len < 8:
            idx = s1
            continue

        step_count += 1
        q_seg = q[s0:s1]
        q0 = float(q[s0 - 1])
        sign = 1.0 if d_tgt > 0.0 else -1.0
        move_thresh = min(0.01, 0.2 * abs(d_tgt))

        dead: int | None = None
        for k, val in enumerate(q_seg):
            if (float(val) - q0) * sign > move_thresh:
                dead = k
                break
        if dead is not None:
            dead_ticks_list.append(float(dead))

        tail = min(10, max(3, seg_len // 3))
        tail_seg = q_seg[-tail:]
        steady_q = float(np.mean(tail_seg))
        span = steady_q - q0
        tail_ptp = float(np.max(tail_seg) - np.min(tail_seg))
        settled = tail_ptp <= max(0.005, 0.05 * abs(span))

        if settled:
            steady_err = float(tgt[s0]) - steady_q
            if d_tgt > 0.0:
                pos_errs.append(steady_err)
            else:
                neg_errs.append(steady_err)

            if abs(span) > max(0.01, 0.2 * step_thresh_rad):
                t_base = float(t[s0 - 1]) if len(t) == n else (s0 - 1) * dt_fallback
                prev_t = 0.0
                prev_frac = 0.0
                t90: float | None = None
                for k, val in enumerate(q_seg):
                    cur_t = float(t[s0 + k]) - t_base if len(t) == n else (k + 1) * dt_fallback
                    if cur_t <= 0.0:
                        cur_t = (k + 1) * dt_fallback
                    cur_frac = (float(val) - q0) / span
                    if cur_frac >= 0.9:
                        denom = cur_frac - prev_frac
                        alpha = (0.9 - prev_frac) / denom if abs(denom) > 1e-9 else 1.0
                        alpha = min(1.0, max(0.0, alpha))
                        t90 = prev_t + alpha * (cur_t - prev_t)
                        break
                    prev_t = cur_t
                    prev_frac = cur_frac
                if t90 is not None:
                    t90_list.append(float(t90))
                    if dead is not None and dead > 0:
                        dead_s = (
                            float(t[s0 + dead - 1] - t_base)
                            if (len(t) == n and float(t[s0 + dead - 1] - t_base) > 0.0)
                            else dead * dt_fallback
                        )
                    else:
                        dead_s = 0.0
                    tau_list.append(max(0.0, float(t90 - dead_s) / math.log(10.0)))

        idx = s1

    if step_count == 0:
        return {"step_count": 0}

    pos_ss = float(np.median(pos_errs)) if pos_errs else None
    neg_ss = float(np.median(neg_errs)) if neg_errs else None
    lost_motion = float(abs(pos_ss - neg_ss)) if (pos_ss is not None and neg_ss is not None) else None
    return {
        "step_count": step_count,
        "median_dead_ticks": float(np.median(dead_ticks_list)) if dead_ticks_list else None,
        "median_t90_s": float(np.median(t90_list)) if t90_list else None,
        "median_tau_s": float(np.median(tau_list)) if tau_list else None,
        "pos_dir_steady_err_rad": pos_ss,
        "neg_dir_steady_err_rad": neg_ss,
        "reversal_lost_motion_rad": lost_motion,
    }


def analyze_real_npz(path: Path, *, step_thresh_rad: float = 0.03) -> dict[str, Any]:
    """Analyze a real-hardware or dry-run .npz telemetry recording."""
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
        mode = _detect_npz_mode(keys)
        t = np.asarray(data["t"], dtype=np.float64) if "t" in keys else np.zeros((0,), dtype=np.float64)
        n_ticks = int(len(t))
        duration_s = float(t[-1] - t[0]) if n_ticks >= 2 else 0.0
        dt_median_s = float(np.median(np.diff(t))) if n_ticks >= 2 else 0.0
        dt_fallback = dt_median_s if dt_median_s > 0.0 else 0.05

        fault = _scalar_bool(data["fault"]) if "fault" in keys else False
        interrupted = _scalar_bool(data["interrupted"]) if "interrupted" in keys else False
        fault_reason = _scalar_str(data["fault_reason"]) if "fault_reason" in keys else ""

        timing_ms: dict[str, dict[str, float]] = {}
        for k in ("send_ms", "read_ms", "loop_ms", "dwell_ms"):
            if k in keys:
                arr = np.asarray(data[k], dtype=np.float64)
                if len(arr) > 0:
                    p50, p95, vmax = np.percentile(arr, [50, 95, 100])
                    timing_ms[k] = {"p50": float(p50), "p95": float(p95), "max": float(vmax)}

        target = (
            np.asarray(data["target"], dtype=np.float64)
            if "target" in keys
            else np.zeros((n_ticks, len(ACTIVE_JOINTS)), dtype=np.float64)
        )
        q_real = (
            np.asarray(data["q_real"], dtype=np.float64)
            if "q_real" in keys
            else np.zeros((n_ticks, len(ACTIVE_JOINTS)), dtype=np.float64)
        )

        n_active = min(len(ACTIVE_JOINTS), target.shape[1] if target.ndim == 2 else 0, q_real.shape[1] if q_real.ndim == 2 else 0)
        active_joints: dict[str, dict[str, Any]] = {}
        for j_idx, j_name in enumerate(ACTIVE_JOINTS):
            if n_ticks == 0 or j_idx >= n_active:
                active_joints[j_name] = {
                    "rms_err_rad": None,
                    "peak_err_rad": None,
                    "mean_signed_err_rad": None,
                    "stiction_stall_ticks": 0,
                    "step_count": 0,
                }
                continue
            tgt_j = target[:n_ticks, j_idx]
            q_j = q_real[:n_ticks, j_idx]
            err_j = tgt_j - q_j
            stall_ticks = (
                int(np.count_nonzero((np.abs(err_j[1:]) > 0.02) & (np.abs(np.diff(q_j)) < 0.002)))
                if n_ticks >= 2
                else 0
            )
            j_metrics: dict[str, Any] = {
                "rms_err_rad": float(np.sqrt(np.mean(err_j**2))),
                "peak_err_rad": float(np.max(np.abs(err_j))),
                "mean_signed_err_rad": float(np.mean(err_j)),
                "stiction_stall_ticks": stall_ticks,
            }
            j_metrics.update(
                _analyze_joint_steps(
                    tgt_j,
                    q_j,
                    t,
                    dt_fallback=dt_fallback,
                    step_thresh_rad=step_thresh_rad,
                )
            )
            active_joints[j_name] = j_metrics

        if n_ticks > 0 and n_active > 0:
            err_all = target[:n_ticks, :n_active] - q_real[:n_ticks, :n_active]
            overall_rms: float | None = float(np.sqrt(np.mean(err_all**2)))
            overall_peak: float | None = float(np.max(np.abs(err_all)))
        else:
            overall_rms = None
            overall_peak = None
        total_stall = int(sum(m["stiction_stall_ticks"] for m in active_joints.values()))

        out: dict[str, Any] = {
            "path": str(npz_path),
            "name": npz_path.name,
            "mode": mode,
            "n_ticks": n_ticks,
            "duration_s": duration_s,
            "dt_median_s": dt_median_s,
            "fault": fault,
            "interrupted": interrupted,
            "fault_reason": fault_reason,
            "timing_ms": timing_ms,
            "active_joints": active_joints,
            "overall_rms_err_rad": overall_rms,
            "overall_peak_err_rad": overall_peak,
            "total_stiction_stall_ticks": total_stall,
        }

        if "q_sim" in keys:
            q_sim = np.asarray(data["q_sim"], dtype=np.float64)
            n_sub = max(1, _scalar_int(data["interp_substeps"])) if "interp_substeps" in keys else 1
            q_end = q_real[:n_ticks, :n_active][n_sub - 1 :: n_sub] if n_ticks > 0 and n_active > 0 else np.zeros((0, 0))
            n_cmp = min(len(q_end), len(q_sim))
            if n_cmp > 0 and q_sim.ndim == 2 and q_sim.shape[1] >= n_active and n_active > 0:
                diff_sim = q_end[:n_cmp, :n_active] - q_sim[:n_cmp, :n_active]
                out["sim_vs_real_rms_rad"] = float(np.sqrt(np.mean(diff_sim**2)))
                out["sim_vs_real_peak_rad"] = float(np.max(np.abs(diff_sim)))

        # Outcomes come from the simulated twin; older logs stored them without the sim_ prefix.
        for name, cast in (("legal_strike", _scalar_bool), ("credited_pins", _scalar_int)):
            key = f"sim_{name}" if f"sim_{name}" in keys else name
            if key in keys:
                out[f"sim_{name}"] = cast(data[key])

        return out


def load_benchmark_reports(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Load one or more benchmark JSON files, normalizing both legacy and PR #33 schemas."""
    reports: list[dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        data = json.loads(p.read_text(encoding="utf-8"))
        reports.append({
            "path": str(p),
            "name": p.name,
            "seed": data.get("seed"),
            "dr_episodes": data.get("dr_episodes"),
            "nodr_episodes": data.get("nodr_episodes"),
            "lag_taus": list(data.get("lag_taus", [])),
            "lag_mode": data.get("lag_mode", ""),
            "workspace_config": data.get("workspace_config", ""),
            "results": list(data.get("results", [])),
        })
    return reports


def _resolve_inputs(raw_paths: Sequence[Path | str], suffixes: tuple[str, ...]) -> list[Path]:
    resolved: list[Path] = []
    for item in raw_paths:
        p = Path(item)
        if p.is_dir():
            resolved.extend(sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in suffixes))
        else:
            resolved.append(p)
    return resolved


def build_report(
    *,
    train_logs: Sequence[Path | str] = (),
    bench_jsons: Sequence[Path | str] = (),
    real_npz: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Build a unified sim-to-real telemetry report from training logs, benchmarks, and real .npz files."""
    log_paths = _resolve_inputs(train_logs, (".log", ".txt"))
    bench_paths = _resolve_inputs(bench_jsons, (".json",))
    npz_paths = _resolve_inputs(real_npz, (".npz",))

    train_runs = [parse_train_log(p) for p in log_paths]
    benchmarks = load_benchmark_reports(bench_paths)
    real_sessions = [analyze_real_npz(p) for p in npz_paths]

    all_bench_results = [r for b in benchmarks for r in b.get("results", [])]
    best_bench = None
    if all_bench_results:
        best_r = max(
            all_bench_results,
            key=lambda r: (
                float(r.get("DR_heldout", {}).get("strike_rate", 0.0)),
                float(r.get("DR_heldout", {}).get("mean_pins", 0.0)),
                float(r.get("DR_heldout", {}).get("mean_return", 0.0)),
            ),
        )
        best_bench = {
            "checkpoint": Path(str(best_r.get("checkpoint", ""))).name,
            "algo": best_r.get("algo", ""),
            "dr_strike": float(best_r.get("DR_heldout", {}).get("strike_rate", 0.0)),
            "dr_pins": float(best_r.get("DR_heldout", {}).get("mean_pins", 0.0)),
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_runs": train_runs,
        "benchmarks": benchmarks,
        "real_sessions": real_sessions,
        "summary": {
            "n_train_runs": len(train_runs),
            "n_benchmarks": len(benchmarks),
            "n_benchmark_checkpoints": len(all_bench_results),
            "n_real_sessions": len(real_sessions),
            "n_real_faults": sum(1 for s in real_sessions if s.get("fault")),
            "best_benchmark": best_bench,
            "max_real_peak_err_rad": max(
                (s["overall_peak_err_rad"] for s in real_sessions if s.get("overall_peak_err_rad") is not None),
                default=0.0,
            ),
        },
    }


def _fmt_opt(val: float | None, fmt: str = ".3f") -> str:
    return "-" if val is None else format(val, fmt)


def render_markdown(report: dict[str, Any]) -> str:
    """Render a structured report dict into GitHub-flavored Markdown."""
    summary = report.get("summary", {})
    lines = [
        "# Sim-to-Real Telemetry Report",
        "",
        f"- Generated: `{report.get('generated_at', '')}`",
        f"- Training logs: {summary.get('n_train_runs', len(report.get('train_runs', [])))} | "
        f"Benchmarks: {summary.get('n_benchmarks', len(report.get('benchmarks', [])))} | "
        f"Real sessions: {summary.get('n_real_sessions', len(report.get('real_sessions', [])))} "
        f"(faults: {summary.get('n_real_faults', 0)})",
    ]

    train_runs = report.get("train_runs", [])
    if train_runs:
        lines.extend([
            "",
            "## Training Runs",
            "| Run | Algo | Total Steps | Best Eval (step / pins / strike / ret) | Final Train (ret / legal / pins / strike) | Checkpoint |",
            "| --- | --- | ---: | --- | --- | --- |",
        ])
        for run in train_runs:
            be = run.get("best_eval")
            be_str = (
                f"{be['step']} / {be['pins']:.2f} / {be['strike']:.2f} / {be['det_ret']:.2f}"
                if be
                else "-"
            )
            ft = run.get("final_train")
            ft_str = (
                f"{ft['ret']:.2f} / {ft['legal']:.2f} / {ft['pins']:.2f} / {ft['strike']:.2f}"
                if ft
                else "-"
            )
            ckpt = Path(run["saved_checkpoint"]).name if run.get("saved_checkpoint") else "-"
            tot = str(run["total_steps"]) if run.get("total_steps") is not None else "-"
            lines.append(f"| {run['name']} | {run['algo_hint']} | {tot} | {be_str} | {ft_str} | {ckpt} |")

    benchmarks = report.get("benchmarks", [])
    all_results = [r for b in benchmarks for r in b.get("results", [])]
    if all_results:
        lines.extend([
            "",
            "## Simulation Benchmarks",
            "| Checkpoint | Algo | H | NoDR Strike | NoDR Pins | DR Legal | DR Hit | DR Strike | DR Pins | DR Return |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in all_results:
            nodr = r.get("NoDR", {})
            dr = r.get("DR_heldout", {})
            name = Path(str(r.get("checkpoint", ""))).name
            lines.append(
                f"| {name} | {r.get('algo', '-')} | {r.get('history_len', 1)} | "
                f"{nodr.get('strike_rate', 0.0):.2f} | {nodr.get('mean_pins', 0.0):.2f} | "
                f"{dr.get('legal_rate', 0.0):.2f} | {dr.get('hit_rate', 0.0):.2f} | "
                f"{dr.get('strike_rate', 0.0):.2f} | {dr.get('mean_pins', 0.0):.2f} | "
                f"{dr.get('mean_return', 0.0):.2f} |"
            )

        if any(r.get("LagStress") for r in all_results):
            lines.extend([
                "",
                "### Lag Stress",
                "| Checkpoint | tau (s) | Legal | Pins | Strike | Peak Track Err (rad) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in all_results:
                name = Path(str(r.get("checkpoint", ""))).name
                for tau_key, m in r.get("LagStress", {}).items():
                    lines.append(
                        f"| {name} | {tau_key} | {m.get('legal', 0.0):.2f} | {m.get('pins', 0.0):.2f} | "
                        f"{m.get('strike', 0.0):.2f} | {m.get('peak_tracking_err_rad', 0.0):.3f} |"
                    )

        if any(r.get("DR_heldout", {}).get("hw_metrics") for r in all_results):
            lines.extend([
                "",
                "### Hardware Diagnostics (DR)",
                "| Checkpoint | Peak Err | RMS Err | Lash Ticks | Lost Motion | Stall Ticks | Max Sag | Sat Rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in all_results:
                hw = r.get("DR_heldout", {}).get("hw_metrics")
                if not hw:
                    continue
                name = Path(str(r.get("checkpoint", ""))).name
                lines.append(
                    f"| {name} | {hw.get('mean_peak_tracking_err_rad', 0.0):.3f} | "
                    f"{hw.get('mean_rms_tracking_err_rad', 0.0):.3f} | "
                    f"{hw.get('mean_backlash_deadband_ticks', 0.0):.1f} | "
                    f"{hw.get('mean_backlash_lost_motion_rad', 0.0):.4f} | "
                    f"{hw.get('mean_stiction_stall_ticks', 0.0):.1f} | "
                    f"{hw.get('mean_max_elbow_sag_rad', 0.0):.3f} | "
                    f"{hw.get('mean_action_saturation_rate', 0.0):.3f} |"
                )

        if any(r.get("StartPoses") for r in all_results):
            lines.extend([
                "",
                "### Start-Pose Breakdown",
                "| Checkpoint | Start Pose | Episodes | Legal | Hit | Strike | Pins | Return |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in all_results:
                sp = r.get("StartPoses")
                if not sp:
                    continue
                name = Path(str(r.get("checkpoint", ""))).name
                for pose_name, pm in sp.get("by_start_pose", {}).items():
                    lines.append(
                        f"| {name} | {pose_name} | {pm['episodes']} | {pm['legal_rate']:.2f} | "
                        f"{pm['hit_rate']:.2f} | {pm['strike_rate']:.2f} | {pm['mean_pins']:.2f} | "
                        f"{pm['mean_return']:.2f} |"
                    )

    real_sessions = report.get("real_sessions", [])
    if real_sessions:
        lines.extend([
            "",
            "## Real-Robot Telemetry",
            "| Session | Mode | Ticks | Duration (s) | Fault | Int | Overall RMS | Overall Peak | Stall Ticks | Sim-vs-Real RMS | Twin Strike / Pins (sim) |",
            "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ])
        for s in real_sessions:
            sim_rms = _fmt_opt(s.get("sim_vs_real_rms_rad"), ".4f")
            outcome = (
                f"{int(bool(s['sim_legal_strike']))} / {s['sim_credited_pins']}"
                if "sim_legal_strike" in s and "sim_credited_pins" in s
                else "-"
            )
            lines.append(
                f"| {s['name']} | {s['mode']} | {s['n_ticks']} | {s['duration_s']:.2f} | "
                f"{'YES' if s['fault'] else 'no'} | {'YES' if s['interrupted'] else 'no'} | "
                f"{_fmt_opt(s.get('overall_rms_err_rad'), '.4f')} | {_fmt_opt(s.get('overall_peak_err_rad'), '.4f')} | "
                f"{s['total_stiction_stall_ticks']} | {sim_rms} | {outcome} |"
            )

        timing_rows = [
            (s["name"], metric, stats)
            for s in real_sessions
            for metric, stats in s.get("timing_ms", {}).items()
        ]
        if timing_rows:
            lines.extend([
                "",
                "### Loop Timing (ms)",
                "| Session | Metric | p50 | p95 | max |",
                "| --- | --- | ---: | ---: | ---: |",
            ])
            for s_name, metric, stats in timing_rows:
                lines.append(
                    f"| {s_name} | {metric} | {stats['p50']:.2f} | {stats['p95']:.2f} | {stats['max']:.2f} |"
                )

        lines.extend([
            "",
            "### Per-Joint Tracking & Step Response",
            "| Session | Joint | RMS (rad) | Peak (rad) | Signed Err | Stall | Steps | Dead Ticks | t90 (s) | tau (s) | +SS Err | -SS Err | Lost Motion |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for s in real_sessions:
            for j_name, jm in s.get("active_joints", {}).items():
                lines.append(
                    f"| {s['name']} | {j_name} | {_fmt_opt(jm.get('rms_err_rad'), '.4f')} | "
                    f"{_fmt_opt(jm.get('peak_err_rad'), '.4f')} | "
                    f"{_fmt_opt(jm.get('mean_signed_err_rad'), '+.4f')} | {jm['stiction_stall_ticks']} | "
                    f"{jm.get('step_count', 0)} | {_fmt_opt(jm.get('median_dead_ticks'), '.1f')} | "
                    f"{_fmt_opt(jm.get('median_t90_s'), '.3f')} | {_fmt_opt(jm.get('median_tau_s'), '.3f')} | "
                    f"{_fmt_opt(jm.get('pos_dir_steady_err_rad'), '+.4f')} | "
                    f"{_fmt_opt(jm.get('neg_dir_steady_err_rad'), '+.4f')} | "
                    f"{_fmt_opt(jm.get('reversal_lost_motion_rad'), '.4f')} |"
                )

    return "\n".join(lines) + "\n"


_PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2")


def _svg_line_chart(
    title: str,
    series: list[tuple[str, list[tuple[float, float]]]],
    *,
    x_label: str,
    y_label: str,
    y_min: float | None = None,
    y_max: float | None = None,
    width: int = 640,
    height: int = 240,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 18, 34, 42
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    pts_all = [(x, y) for _, pts in series for x, y in pts]
    if not pts_all:
        return (
            f'<svg width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" fill="#64748b" font-size="13">'
            f"{html.escape(title)}: no data</text></svg>"
        )

    xs = [x for x, _ in pts_all]
    ys = [y for _, y in pts_all]
    x_lo, x_hi = min(xs), max(xs)
    if x_hi <= x_lo:
        x_lo, x_hi = x_lo - 1.0, x_hi + 1.0
    y_lo = min(ys) if y_min is None else y_min
    y_hi = max(ys) if y_max is None else y_max
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0

    def _px(x: float) -> float:
        return pad_l + ((x - x_lo) / (x_hi - x_lo)) * pw

    def _py(y: float) -> float:
        return pad_t + ph - ((y - y_lo) / (y_hi - y_lo)) * ph

    parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = y_lo + frac * (y_hi - y_lo)
        yp = _py(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.2g}</text>')

    for frac in (0.0, 0.5, 1.0):
        xv = x_lo + frac * (x_hi - x_lo)
        xp = _px(xv)
        parts.append(f'<text x="{xp:.1f}" y="{height - 18}" text-anchor="middle" font-size="10" fill="#475569">{xv:.3g}</text>')

    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#94a3b8" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" y2="{pad_t + ph}" stroke="#94a3b8" stroke-width="1.2"/>')
    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 4}" text-anchor="middle" font-size="10" fill="#475569">{html.escape(x_label)}</text>')
    parts.append(
        f'<text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="10" fill="#475569" '
        f'transform="rotate(-90 14 {pad_t + ph / 2:.1f})">{html.escape(y_label)}</text>'
    )

    leg_x = pad_l + 110
    for idx, (label, pts) in enumerate(series):
        if not pts:
            continue
        color = _PALETTE[idx % len(_PALETTE)]
        coords = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in pts)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{_px(x):.1f}" cy="{_py(y):.1f}" r="2.8" fill="{color}"/>')
        if leg_x < width - 70:
            parts.append(f'<rect x="{leg_x}" y="11" width="10" height="3" fill="{color}"/>')
            parts.append(f'<text x="{leg_x + 14}" y="16" font-size="10" fill="#334155">{html.escape(label[:18])}</text>')
            leg_x += 120

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
    *,
    y_label: str,
    width: int = 640,
    height: int = 240,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 18, 36, 48
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    all_vals = [v for _, vals in series for v in vals]
    if not categories or not all_vals:
        return (
            f'<svg width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" fill="#64748b" font-size="13">'
            f"{html.escape(title)}: no data</text></svg>"
        )

    y_hi = max(1e-6, max(all_vals) * 1.12)
    parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = frac * y_hi
        yp = pad_t + ph - frac * ph
        parts.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.3g}</text>')

    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#94a3b8" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{width - pad_r}" y2="{pad_t + ph}" stroke="#94a3b8" stroke-width="1.2"/>')
    parts.append(
        f'<text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="10" fill="#475569" '
        f'transform="rotate(-90 14 {pad_t + ph / 2:.1f})">{html.escape(y_label)}</text>'
    )

    n_cat = len(categories)
    n_ser = max(1, len(series))
    group_w = pw / n_cat
    bar_w = min(28.0, max(6.0, (group_w * 0.72) / n_ser))
    for c_idx, cat in enumerate(categories):
        gx = pad_l + c_idx * group_w + (group_w - n_ser * bar_w) / 2.0
        for s_idx, (_, vals) in enumerate(series):
            val = max(0.0, float(vals[c_idx]) if c_idx < len(vals) else 0.0)
            bh = (val / y_hi) * ph
            bx = gx + s_idx * bar_w
            by = pad_t + ph - bh
            color = _PALETTE[s_idx % len(_PALETTE)]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 2):.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
        cx = pad_l + (c_idx + 0.5) * group_w
        parts.append(f'<text x="{cx:.1f}" y="{height - 16}" text-anchor="middle" font-size="10" fill="#334155">{html.escape(cat[:16])}</text>')

    leg_x = pad_l + 180
    for s_idx, (label, _) in enumerate(series):
        color = _PALETTE[s_idx % len(_PALETTE)]
        if leg_x < width - 60:
            parts.append(f'<rect x="{leg_x}" y="11" width="10" height="8" fill="{color}" rx="1"/>')
            parts.append(f'<text x="{leg_x + 14}" y="18" font-size="10" fill="#334155">{html.escape(label[:16])}</text>')
            leg_x += 110

    parts.append("</svg>")
    return "\n".join(parts)


def render_html(report: dict[str, Any]) -> str:
    """Render a standalone HTML report with inline SVG charts and zero external dependencies."""
    summary = report.get("summary", {})
    train_runs = report.get("train_runs", [])
    benchmarks = report.get("benchmarks", [])
    all_results = [r for b in benchmarks for r in b.get("results", [])]
    real_sessions = report.get("real_sessions", [])

    eval_pin_series = [
        (r["name"], [(float(p["step"]), float(p["pins"])) for p in r.get("eval_points", [])])
        for r in train_runs
        if r.get("eval_points")
    ]
    eval_strike_series = [
        (r["name"], [(float(p["step"]), float(p["strike"])) for p in r.get("eval_points", [])])
        for r in train_runs
        if r.get("eval_points")
    ]

    bench_cats = [Path(str(r.get("checkpoint", ""))).name for r in all_results]
    bench_strike_svg = _svg_bar_chart(
        "Benchmark Strike Rate (NoDR vs DR)",
        bench_cats,
        [
            ("NoDR Strike", [float(r.get("NoDR", {}).get("strike_rate", 0.0)) for r in all_results]),
            ("DR Strike", [float(r.get("DR_heldout", {}).get("strike_rate", 0.0)) for r in all_results]),
        ],
        y_label="Strike Rate",
    )
    bench_pins_svg = _svg_bar_chart(
        "Benchmark Mean Pins (NoDR vs DR)",
        bench_cats,
        [
            ("NoDR Pins", [float(r.get("NoDR", {}).get("mean_pins", 0.0)) for r in all_results]),
            ("DR Pins", [float(r.get("DR_heldout", {}).get("mean_pins", 0.0)) for r in all_results]),
        ],
        y_label="Mean Pins",
    )

    lag_series: list[tuple[str, list[tuple[float, float]]]] = []
    for r in all_results:
        lag = r.get("LagStress", {})
        if lag:
            pts = sorted((float(m.get("tau", k)), float(m.get("strike", 0.0))) for k, m in lag.items())
            lag_series.append((Path(str(r.get("checkpoint", ""))).name, pts))

    joint_cats: list[str] = []
    rms_vals: list[float] = []
    peak_vals: list[float] = []
    for j in ACTIVE_JOINTS:
        j_rms = [
            float(s["active_joints"][j]["rms_err_rad"])
            for s in real_sessions
            if s.get("active_joints", {}).get(j, {}).get("rms_err_rad") is not None
        ]
        j_peak = [
            float(s["active_joints"][j]["peak_err_rad"])
            for s in real_sessions
            if s.get("active_joints", {}).get(j, {}).get("peak_err_rad") is not None
        ]
        if j_rms and j_peak:
            joint_cats.append(j)
            rms_vals.append(float(np.mean(j_rms)))
            peak_vals.append(float(np.max(j_peak)))

    real_err_svg = (
        _svg_bar_chart(
            "Real-Robot Per-Joint Tracking Error",
            joint_cats,
            [("Mean RMS (rad)", rms_vals), ("Max Peak (rad)", peak_vals)],
            y_label="Error (rad)",
        )
        if rms_vals
        else ""
    )

    sag_cats = [Path(str(r.get("checkpoint", ""))).name for r in all_results if r.get("DR_heldout", {}).get("hw_metrics")]
    sag_vals = [
        float(r["DR_heldout"]["hw_metrics"].get("mean_max_elbow_sag_rad", 0.0))
        for r in all_results
        if r.get("DR_heldout", {}).get("hw_metrics")
    ]
    sag_svg = _svg_bar_chart(
        "DR Mean Max Elbow Sag (rad)",
        sag_cats,
        [("Max Elbow Sag", sag_vals)] if sag_vals else [],
        y_label="Sag (rad)",
    )

    charts: list[str] = []
    if eval_pin_series:
        charts.append(_svg_line_chart("Training Eval Mean Pins", eval_pin_series, x_label="Step", y_label="Pins", y_min=0.0))
        charts.append(_svg_line_chart("Training Eval Strike Rate", eval_strike_series, x_label="Step", y_label="Strike", y_min=0.0, y_max=1.0))
    if bench_cats:
        charts.append(bench_strike_svg)
        charts.append(bench_pins_svg)
    if lag_series:
        charts.append(_svg_line_chart("Lag Stress Strike Rate vs Tau", lag_series, x_label="Servo Tau (s)", y_label="Strike", y_min=0.0, y_max=1.0))
    if real_err_svg:
        charts.append(real_err_svg)
    if sag_cats:
        charts.append(sag_svg)
    if not charts:
        charts.append(_svg_bar_chart("Sim-to-Real Telemetry", [], [], y_label="Value"))

    chart_cards = "\n".join(f'<div class="card">{svg}</div>' for svg in charts)

    real_rows = ""
    for s in real_sessions:
        real_rows += (
            f"<tr><td>{html.escape(str(s.get('name', '')))}</td><td>{html.escape(str(s.get('mode', '')))}</td>"
            f"<td>{html.escape(str(s.get('n_ticks', 0)))}</td><td>{float(s.get('duration_s', 0.0)):.2f}</td>"
            f"<td>{'YES' if s.get('fault') else 'no'}</td>"
            f"<td>{_fmt_opt(s.get('overall_rms_err_rad'), '.4f')}</td>"
            f"<td>{_fmt_opt(s.get('overall_peak_err_rad'), '.4f')}</td>"
            f"<td>{html.escape(str(s.get('total_stiction_stall_ticks', 0)))}</td></tr>"
        )
    real_table = (
        "<h2>Real-Robot Sessions</h2>"
        "<table><thead><tr><th>Session</th><th>Mode</th><th>Ticks</th><th>Duration (s)</th>"
        "<th>Fault</th><th>Overall RMS</th><th>Overall Peak</th><th>Stall Ticks</th></tr></thead>"
        f"<tbody>{real_rows}</tbody></table>"
        if real_sessions
        else ""
    )

    bench_rows = ""
    for r in all_results:
        nodr = r.get("NoDR", {})
        dr = r.get("DR_heldout", {})
        name = Path(str(r.get("checkpoint", ""))).name
        bench_rows += (
            f"<tr><td>{html.escape(name)}</td><td>{html.escape(str(r.get('algo', '-')))}</td>"
            f"<td>{html.escape(str(r.get('history_len', 1)))}</td>"
            f"<td>{float(nodr.get('strike_rate', 0.0)):.2f}</td><td>{float(nodr.get('mean_pins', 0.0)):.2f}</td>"
            f"<td>{float(dr.get('legal_rate', 0.0)):.2f}</td><td>{float(dr.get('strike_rate', 0.0)):.2f}</td>"
            f"<td>{float(dr.get('mean_pins', 0.0)):.2f}</td><td>{float(dr.get('mean_return', 0.0)):.2f}</td></tr>"
        )
    bench_table = (
        "<h2>Benchmark Summary</h2>"
        "<table><thead><tr><th>Checkpoint</th><th>Algo</th><th>H</th><th>NoDR Strike</th>"
        "<th>NoDR Pins</th><th>DR Legal</th><th>DR Strike</th><th>DR Pins</th><th>DR Return</th></tr></thead>"
        f"<tbody>{bench_rows}</tbody></table>"
        if all_results
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SO-101 Sim-to-Real Telemetry Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
  h1, h2 {{ margin: 0 0 12px 0; }}
  .meta {{ color: #475569; margin-bottom: 18px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; margin-bottom: 20px; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
</style>
</head>
<body>
  <h1>SO-101 Sim-to-Real Telemetry Report</h1>
  <div class="meta">
    Generated: {html.escape(str(report.get("generated_at", "")))} |
    Train runs: {html.escape(str(summary.get("n_train_runs", len(train_runs))))} |
    Benchmarks: {html.escape(str(summary.get("n_benchmarks", len(benchmarks))))} |
    Real sessions: {html.escape(str(summary.get("n_real_sessions", len(real_sessions))))} (faults: {html.escape(str(summary.get("n_real_faults", 0)))})
  </div>
  <div class="grid">
    {chart_cards}
  </div>
  {bench_table}
  {real_table}
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate and report SO-101 sim-to-real telemetry.")
    p.add_argument("--train-logs", nargs="*", default=[], help="Training log files or directories.")
    p.add_argument("--bench-jsons", nargs="*", default=[], help="Benchmark JSON files or directories.")
    p.add_argument("--real-npz", nargs="*", default=[], help="Real-hardware / dry-run .npz files or directories.")
    p.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report output path.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path.")
    p.add_argument("--out-html", type=Path, default=None, help="Optional standalone HTML report output path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(
        train_logs=args.train_logs,
        bench_jsons=args.bench_jsons,
        real_npz=args.real_npz,
    )
    md_text = render_markdown(report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_html is not None:
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(render_html(report), encoding="utf-8")
    if args.out_md is None and args.out_json is None and args.out_html is None:
        print(md_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

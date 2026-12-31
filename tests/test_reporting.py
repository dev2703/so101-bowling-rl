"""Tests for benchmark hw_metrics / start-pose reporting and scripts/report_sim2real.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = str(_REPO / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import benchmark
import report_sim2real as rs
from so101_bowling import SO101BowlingEnv, load_config
from so101_bowling.policy import Actor

WS_3PIN = _REPO / "configs" / "workspace_sim2real_3pin.yaml"
WS_6PIN = _REPO / "configs" / "workspace_sim2real_6pin.yaml"

HW_AGG_KEYS = {
    "mean_peak_tracking_err_rad",
    "max_peak_tracking_err_rad",
    "mean_rms_tracking_err_rad",
    "mean_backlash_deadband_ticks",
    "mean_backlash_lost_motion_rad",
    "mean_stiction_stall_ticks",
    "mean_max_elbow_sag_rad",
    "max_elbow_sag_rad",
    "mean_action_saturation_rate",
}

# ---------------------------------------------------------------------------------------
# parse_train_log
# ---------------------------------------------------------------------------------------

# Lines copied from the trainer f-strings (train.py, train_ppo_history.py, train_sac.py, train_td3.py).
PPO_LOG = """\
Using device: cpu
step=     64/1000 eps=   2 ret= -1.23 touch=0.10 legal=0.20 pins=0.50 strike=0.00 sps=512 | R[shp=0.12 cnt=0.00 cst=-0.05 lch=0.30 app=0.01 pin=1.50 pen=-0.20] top=pin
EVAL step=     64 det_ret= -0.50 touch=0.00 legal=0.00 pins=0.00 strike=0.00
step=    128/1000 eps=   5 ret=  2.25 touch=0.40 legal=0.60 pins=1.50 strike=0.25 sps=530 | R[shp=0.20 cnt=0.10 cst=-0.04 lch=0.45 app=0.02 pin=2.00 pen=-1.25] top=lch
EVAL step=    128 det_ret=  3.10 touch=1.00 legal=1.00 pins=2.00 strike=0.50
Saved checkpoint to runs/ppo_v4.pt
"""

PPO_HIST_LOG = """\
step=    256/4096 eps=   8 ret=  1.00 touch=0.50 legal=0.25 pins=0.75 strike=0.00 kl=0.0123 lr=3.00e-04 sps=480 | R[shp=0.10 cnt=0.00 cst=-0.01 lch=0.20 app=0.00 pin=0.75 pen=-0.05] top=shp
"""

SAC_LOG = """\
step=    256/2000 eps=  10 ret=  2.50 touch=0.40 legal=0.30 pins=1.00 strike=0.10 alpha=0.200 buf=256 sps=150
"""

TD3_LOG = """\
step=    512/2000 eps=  12 ret=  0.00 touch=0.00 legal=0.00 pins=0.00 strike=0.00 sigma=0.150 buf=512 sps=200
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_train_log_ppo_reward_parts_eval_and_checkpoint(tmp_path: Path):
    run = rs.parse_train_log(_write(tmp_path / "run_a.log", PPO_LOG))

    assert run["name"] == "run_a.log"
    assert run["algo_hint"] == "ppo"
    assert run["total_steps"] == 1000
    assert run["saved_checkpoint"] == "runs/ppo_v4.pt"
    assert [p["step"] for p in run["train_points"]] == [64, 128]
    assert [p["step"] for p in run["eval_points"]] == [64, 128]

    first = run["train_points"][0]
    assert first == {
        "step": 64,
        "total_steps": 1000,
        "eps": 2,
        "ret": -1.23,
        "touch": 0.10,
        "legal": 0.20,
        "pins": 0.50,
        "strike": 0.00,
        "sps": 512.0,
        "reward_parts": {
            "shp": 0.12, "cnt": 0.00, "cst": -0.05, "lch": 0.30, "app": 0.01, "pin": 1.50, "pen": -0.20,
        },
        "top": "pin",
    }
    assert run["final_train"]["reward_parts"]["pen"] == -1.25
    assert run["final_train"]["top"] == "lch"
    assert run["final_eval"] == {
        "step": 128, "det_ret": 3.10, "touch": 1.00, "legal": 1.00, "pins": 2.00, "strike": 0.50,
    }
    assert run["best_eval"] == run["final_eval"]


def test_parse_train_log_ppo_history_sac_td3_extras(tmp_path: Path):
    hist = rs.parse_train_log(_write(tmp_path / "a.log", PPO_HIST_LOG))
    pt = hist["final_train"]
    assert hist["algo_hint"] == "ppo_history"
    assert pt["kl"] == pytest.approx(0.0123)
    assert pt["lr"] == pytest.approx(3.0e-4)
    assert pt["sps"] == 480.0
    assert pt["reward_parts"]["pin"] == 0.75
    assert hist["total_steps"] == 4096

    sac = rs.parse_train_log(_write(tmp_path / "b.log", SAC_LOG))
    pt = sac["final_train"]
    assert sac["algo_hint"] == "sac"
    assert pt["alpha"] == pytest.approx(0.2)
    assert pt["buf"] == 256 and isinstance(pt["buf"], int)
    assert pt["sps"] == 150.0
    assert "reward_parts" not in pt and "top" not in pt

    td3 = rs.parse_train_log(_write(tmp_path / "c.log", TD3_LOG))
    pt = td3["final_train"]
    assert td3["algo_hint"] == "td3"
    assert pt["sigma"] == pytest.approx(0.15)
    assert pt["buf"] == 512 and isinstance(pt["buf"], int)
    assert td3["eval_points"] == [] and td3["best_eval"] is None and td3["final_eval"] is None


def test_parse_train_log_best_eval_tiebreak_and_last_checkpoint_wins(tmp_path: Path):
    text = "\n".join([
        "EVAL step=    100 det_ret=  5.00 touch=1.00 legal=1.00 pins=1.00 strike=0.00",
        "EVAL step=    200 det_ret=  1.00 touch=1.00 legal=1.00 pins=1.00 strike=0.50",
        "EVAL step=    300 det_ret=  2.00 touch=1.00 legal=1.00 pins=1.00 strike=0.50",
        "EVAL step=    400 det_ret=  9.00 touch=1.00 legal=1.00 pins=0.50 strike=1.00",
        "Saved checkpoint to runs/first.pt",
        "Saved checkpoint to runs/my run/sac_final.pt",
    ])
    run = rs.parse_train_log(_write(tmp_path / "evals_only.log", text))
    assert run["best_eval"]["step"] == 300  # pins, then strike, then det_ret
    assert run["final_eval"]["step"] == 400
    assert run["train_points"] == [] and run["final_train"] is None and run["total_steps"] is None
    assert run["saved_checkpoint"] == "runs/my run/sac_final.pt"
    # No train points -> fall back to the filename / saved checkpoint hint.
    assert run["algo_hint"] == "sac"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "\n\n   \n",
        "Using device: cpu\nwarning: step=abc ret=nan\nEVAL pending\nstep=5/10 eps=1\nTraceback (most recent call last):\n",
    ],
)
def test_parse_train_log_empty_and_noise_only(tmp_path: Path, text: str):
    run = rs.parse_train_log(_write(tmp_path / "noise.log", text))
    assert run["train_points"] == [] and run["eval_points"] == []
    assert run["best_eval"] is None and run["final_eval"] is None and run["final_train"] is None
    assert run["total_steps"] is None and run["saved_checkpoint"] is None
    assert run["algo_hint"] == "unknown"


# ---------------------------------------------------------------------------------------
# analyze_real_npz
# ---------------------------------------------------------------------------------------

DT = 0.05  # 20 Hz
TAU = 0.08
N_STALL = 6
_HOLD0, _SEG = 10, 30
# Steady-state error (target - q) per direction: (pos_step_err, neg_step_err). |err| <= 0.015 keeps
# settled ticks out of the stall count (|err| > 0.02).
_SS_ERR = {
    0: (0.0, 0.0),  # shoulder_pan: clean
    1: (0.010, -0.010),  # shoulder_lift: symmetric backlash, lost motion 0.02
    2: (0.012, 0.004),  # elbow_flex: asymmetric gravity sag (always below target), lost motion 0.008
}


def _step_response_arrays() -> dict[str, np.ndarray]:
    """20 Hz recording with 1 dead tick + first-order tau on joints 0-2 and a stiction stall on joint 3."""
    levels = [0.0, 0.2, 0.0, 0.2, 0.0]
    n = _HOLD0 + _SEG * (len(levels) - 1)
    t = np.arange(n, dtype=np.float64) * DT
    target = np.zeros((n, 6), dtype=np.float64)
    q_real = np.zeros((n, 6), dtype=np.float64)

    tgt_1d = np.concatenate([np.full(_HOLD0, levels[0])] + [np.full(_SEG, lv) for lv in levels[1:]])
    for j, (e_pos, e_neg) in _SS_ERR.items():
        target[:, j] = tgt_1d
        q_prev = levels[0] - e_neg  # settled as if last approached from above
        q_real[:_HOLD0, j] = q_prev
        for s_idx, lv in enumerate(levels[1:]):
            s0 = _HOLD0 + s_idx * _SEG
            q_ss = lv - (e_pos if lv > levels[s_idx] else e_neg)
            k = np.arange(_SEG, dtype=np.float64)
            # Tick s0 still reads the old pose (1 dead tick), then first-order approach with tau.
            q_real[s0 : s0 + _SEG, j] = q_prev + (q_ss - q_prev) * (1.0 - np.exp(-k * DT / TAU))
            q_prev = q_ss

    # wrist_flex: 0.05 rad step that sticks for N_STALL ticks then snaps to target.
    target[_HOLD0:, 3] = 0.05
    q_real[_HOLD0 + N_STALL :, 3] = 0.05

    loop_ms = np.full(n, 50.0)
    loop_ms[-1] = 80.0
    return {
        "t": t,
        "target": target,
        "q_real": q_real,
        "send_ms": np.full(n, 2.0),
        "read_ms": np.full(n, 3.0),
        "loop_ms": loop_ms,
    }


def _pr30_extras(n: int) -> dict[str, Any]:
    return {
        "dwell_ms": np.full(n, 30.0),
        "ramp_t": np.linspace(0.0, 1.0, 5),
        "ramp_target": np.zeros((5, 6)),
        "ramp_q_real": np.ones((5, 6)),
        "fault_reason": "",
        "fault_traceback": "",
    }


def _save_npz(path: Path, **arrs: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    return path


def test_analyze_real_npz_recovers_injected_hardware_issues(tmp_path: Path):
    arrs = _step_response_arrays()
    n = len(arrs["t"])
    path = _save_npz(
        tmp_path / "steps.npz", **arrs, **_pr30_extras(n), fault=np.bool_(False), interrupted=np.bool_(False)
    )
    out = rs.analyze_real_npz(path)

    assert out["mode"] == "replay"  # base keys only
    assert out["n_ticks"] == n
    assert out["dt_median_s"] == pytest.approx(DT)
    assert out["duration_s"] == pytest.approx((n - 1) * DT)
    assert out["fault"] is False and out["interrupted"] is False and out["fault_reason"] == ""

    joints = out["active_joints"]
    for j_name in ("shoulder_pan", "shoulder_lift", "elbow_flex"):
        jm = joints[j_name]
        assert jm["step_count"] == 4
        assert jm["median_dead_ticks"] == 1.0
        assert jm["median_tau_s"] == pytest.approx(TAU, rel=0.10)
        assert jm["median_t90_s"] == pytest.approx(DT + TAU * math.log(10.0), rel=0.05)
        # Exactly one stall tick per step: the dead tick (err = step size, dq = 0).
        assert jm["stiction_stall_ticks"] == 4

    pan, lift, elbow = joints["shoulder_pan"], joints["shoulder_lift"], joints["elbow_flex"]
    assert pan["pos_dir_steady_err_rad"] == pytest.approx(0.0, abs=1e-4)
    assert pan["neg_dir_steady_err_rad"] == pytest.approx(0.0, abs=1e-4)
    assert pan["reversal_lost_motion_rad"] == pytest.approx(0.0, abs=1e-4)

    assert lift["pos_dir_steady_err_rad"] == pytest.approx(0.010, abs=1e-4)
    assert lift["neg_dir_steady_err_rad"] == pytest.approx(-0.010, abs=1e-4)
    assert lift["reversal_lost_motion_rad"] == pytest.approx(0.020, abs=1e-4)

    # Asymmetric gravity sag: elbow sits below target in both directions, more so on the way up.
    assert elbow["pos_dir_steady_err_rad"] == pytest.approx(0.012, abs=1e-4)
    assert elbow["neg_dir_steady_err_rad"] == pytest.approx(0.004, abs=1e-4)
    assert elbow["pos_dir_steady_err_rad"] > elbow["neg_dir_steady_err_rad"] > 0.0
    assert elbow["reversal_lost_motion_rad"] == pytest.approx(0.008, abs=1e-4)

    wrist = joints["wrist_flex"]
    assert wrist["stiction_stall_ticks"] == N_STALL
    assert wrist["step_count"] == 1
    assert wrist["median_dead_ticks"] == float(N_STALL)
    assert out["total_stiction_stall_ticks"] == 3 * 4 + N_STALL

    assert out["overall_peak_err_rad"] == pytest.approx(0.2 + 0.004)  # elbow first up-step from settled -0.004
    assert out["timing_ms"]["send_ms"] == {"p50": 2.0, "p95": 2.0, "max": 2.0}
    assert out["timing_ms"]["loop_ms"]["p50"] == 50.0 and out["timing_ms"]["loop_ms"]["max"] == 80.0
    assert out["timing_ms"]["dwell_ms"]["p50"] == 30.0


def test_analyze_real_npz_legacy_schema_matches_pr30_schema(tmp_path: Path):
    arrs = _step_response_arrays()
    n = len(arrs["t"])
    flags = {"fault": np.bool_(True), "interrupted": np.bool_(True)}
    legacy = rs.analyze_real_npz(_save_npz(tmp_path / "legacy.npz", **arrs, **flags))
    extras = _pr30_extras(n)
    extras["fault_reason"] = "SafetyFault('tracking')"
    new = rs.analyze_real_npz(_save_npz(tmp_path / "pr30.npz", **arrs, **extras, **flags))

    assert legacy["fault_reason"] == ""
    assert new["fault_reason"] == "SafetyFault('tracking')"
    assert "dwell_ms" not in legacy["timing_ms"]
    assert new["timing_ms"]["dwell_ms"] == {"p50": 30.0, "p95": 30.0, "max": 30.0}

    ignore = {"path", "name", "timing_ms", "fault_reason"}
    assert {k: v for k, v in legacy.items() if k not in ignore} == {
        k: v for k, v in new.items() if k not in ignore
    }
    assert legacy["timing_ms"] == {k: v for k, v in new["timing_ms"].items() if k != "dwell_ms"}
    assert legacy["fault"] is True and legacy["interrupted"] is True


def test_analyze_real_npz_shadow_tandem_replay_modes(tmp_path: Path):
    arrs = _step_response_arrays()
    n = len(arrs["t"])

    # shadow: q_sim per tick, compared 1:1 against q_real on the 4 active joints only.
    offset = np.array([0.01, -0.02, 0.0, 0.0, 9.0, 9.0])
    shadow = rs.analyze_real_npz(
        _save_npz(tmp_path / "shadow.npz", **arrs, q_sim=arrs["q_real"] + offset)
    )
    assert shadow["mode"] == "shadow"
    assert shadow["sim_vs_real_rms_rad"] == pytest.approx(math.sqrt((0.01**2 + 0.02**2) / 4.0))
    assert shadow["sim_vs_real_peak_rad"] == pytest.approx(0.02)
    assert "sim_legal_strike" not in shadow and "sim_credited_pins" not in shadow

    # replay: q_sim per policy step, compared against the last substep's q_real.
    n_sub = 2
    q_sim = arrs["q_real"][n_sub - 1 :: n_sub, :4] + 0.03
    replay = rs.analyze_real_npz(
        _save_npz(
            tmp_path / "replay.npz",
            **arrs,
            q_sim=q_sim,
            paddle_sim=np.zeros((len(q_sim), 3)),
            interp_substeps=np.int64(n_sub),
            legal_strike=np.bool_(False),
            credited_pins=np.int64(1),
        )
    )
    assert replay["mode"] == "replay"
    assert replay["sim_vs_real_rms_rad"] == pytest.approx(0.03)
    assert replay["sim_vs_real_peak_rad"] == pytest.approx(0.03)
    assert replay["sim_legal_strike"] is False and replay["sim_credited_pins"] == 1

    tandem = rs.analyze_real_npz(
        _save_npz(
            tmp_path / "tandem.npz",
            **arrs,
            obs_actor=np.zeros((n, 8), dtype=np.float32),
            qd=np.zeros((n, 4), dtype=np.float32),
            sim_legal_strike=np.bool_(True),
            sim_credited_pins=np.int64(3),
        )
    )
    assert tandem["mode"] == "tandem"
    assert tandem["sim_legal_strike"] is True and type(tandem["sim_legal_strike"]) is bool
    assert tandem["sim_credited_pins"] == 3 and type(tandem["sim_credited_pins"]) is int
    assert "sim_vs_real_rms_rad" not in tandem


def _save_zero_tick_npz(path: Path) -> Path:
    empty6 = np.zeros((0, 6), dtype=np.float64)
    empty = np.zeros((0,), dtype=np.float64)
    return _save_npz(
        path,
        t=empty,
        target=empty6,
        q_real=empty6,
        send_ms=empty,
        read_ms=empty,
        loop_ms=empty,
        dwell_ms=empty,
        ramp_t=empty,
        ramp_target=empty6,
        ramp_q_real=empty6,
        q_sim=np.zeros((0, 4)),
        fault=np.bool_(True),
        interrupted=np.bool_(False),
        fault_reason="RuntimeError('bus timeout')",
        fault_traceback="Traceback ...",
    )


def test_analyze_real_npz_zero_tick_aborted_session(tmp_path: Path):
    out = rs.analyze_real_npz(_save_zero_tick_npz(tmp_path / "aborted.npz"))
    assert out["mode"] == "shadow"
    assert out["n_ticks"] == 0
    assert out["duration_s"] == 0.0 and out["dt_median_s"] == 0.0
    assert out["fault"] is True and out["fault_reason"] == "RuntimeError('bus timeout')"
    assert out["timing_ms"] == {}
    # No ticks -> tracking error is unmeasured (None), not a perfect 0.0.
    assert out["overall_rms_err_rad"] is None and out["overall_peak_err_rad"] is None
    assert out["total_stiction_stall_ticks"] == 0
    assert "sim_vs_real_rms_rad" not in out
    assert set(out["active_joints"]) == set(rs.ACTIVE_JOINTS)
    for jm in out["active_joints"].values():
        assert jm["step_count"] == 0 and jm["stiction_stall_ticks"] == 0
        assert jm["rms_err_rad"] is None
        assert jm["peak_err_rad"] is None
        assert jm["mean_signed_err_rad"] is None
    json.dumps(out)  # no numpy scalars leak

    report = rs.build_report(real_npz=[tmp_path / "aborted.npz"])
    assert report["summary"]["max_real_peak_err_rad"] == 0.0
    md = rs.render_markdown(report)
    assert "| aborted.npz | shadow | 0 | 0.00 | YES | no | - | - | 0 | - | - |" in md
    for j_name in rs.ACTIVE_JOINTS:
        assert f"| aborted.npz | {j_name} | - | - | - | 0 | 0 | - | - | - | - | - | - |" in md
    assert "0.0000" not in md
    page = rs.render_html(report)
    assert "<td>0</td><td>0.00</td><td>YES</td><td>-</td><td>-</td><td>0</td>" in page
    assert "0.0000" not in page
    # Only unmeasured sessions -> no per-joint tracking chart at all.
    assert "Real-Robot Per-Joint Tracking Error" not in page


def test_render_html_tracking_chart_excludes_zero_tick_sessions(tmp_path: Path):
    arrs = _step_response_arrays()
    measured_path = _save_npz(tmp_path / "measured.npz", **arrs)
    aborted_path = _save_zero_tick_npz(tmp_path / "aborted.npz")
    measured = rs.analyze_real_npz(measured_path)
    joints = measured["active_joints"]
    rms = [joints[j]["rms_err_rad"] for j in rs.ACTIVE_JOINTS]
    peak = [joints[j]["peak_err_rad"] for j in rs.ACTIVE_JOINTS]
    assert all(v > 0.0 for v in rms)

    def chart(rms_vals: list[float]) -> str:
        return rs._svg_bar_chart(
            "Real-Robot Per-Joint Tracking Error",
            list(rs.ACTIVE_JOINTS),
            [("Mean RMS (rad)", rms_vals), ("Max Peak (rad)", peak)],
            y_label="Error (rad)",
        )

    mixed = rs.build_report(real_npz=[measured_path, aborted_path])
    assert mixed["summary"]["max_real_peak_err_rad"] == pytest.approx(measured["overall_peak_err_rad"])
    page = rs.render_html(mixed)
    assert page.count("Real-Robot Per-Joint Tracking Error") == 1
    assert chart(rms) in page
    assert chart([v / 2.0 for v in rms]) not in page  # not diluted by the 0-tick session


_STEP_KEYS = (
    "median_t90_s",
    "median_tau_s",
    "pos_dir_steady_err_rad",
    "neg_dir_steady_err_rad",
    "reversal_lost_motion_rad",
)


def _hold_trace(levels: list[float], hold: int, q_of_k) -> tuple[np.ndarray, np.ndarray]:
    """Target steps through `levels` (first one held 10 ticks); q follows q_of_k(q_prev, level, k) per hold."""
    tgt = np.concatenate([np.full(10, levels[0])] + [np.full(hold, lv) for lv in levels[1:]])
    q = np.full(len(tgt), levels[0])
    q_prev = levels[0]
    for s_idx, lv in enumerate(levels[1:]):
        s0 = 10 + s_idx * hold
        q[s0 : s0 + hold] = [q_of_k(q_prev, lv, k) for k in range(hold)]
        q_prev = float(q[s0 + hold - 1])
    return tgt, q


def test_analyze_joint_steps_ignores_short_and_unsettled_holds():
    levels = [0.0, 0.2, 0.0, 0.2, 0.0]

    # 4-tick holds that settle quickly (with a 0.01 rad offset that would read as backlash).
    def fast(q_prev: float, lv: float, k: int) -> float:
        q_ss = lv - 0.01 * np.sign(lv - q_prev)
        return q_ss + (q_prev - q_ss) * math.exp(-(k + 1) * DT / 0.02)

    tgt, q = _hold_trace(levels, 4, fast)
    short = rs._analyze_joint_steps(tgt, q, np.arange(len(tgt)) * DT, dt_fallback=DT, step_thresh_rad=0.03)
    assert short["step_count"] == 0
    for k in _STEP_KEYS:
        assert short.get(k) is None, k

    # 12-tick holds where q is still ramping 0.012 rad/tick at the end of every hold.
    def ramp(q_prev: float, lv: float, k: int) -> float:
        return q_prev + 0.012 * (k + 1) * np.sign(lv - q_prev)

    tgt, q = _hold_trace(levels, 12, ramp)
    unsettled = rs._analyze_joint_steps(tgt, q, np.arange(len(tgt)) * DT, dt_fallback=DT, step_thresh_rad=0.03)
    assert unsettled["step_count"] == 4
    for k in _STEP_KEYS:
        assert unsettled[k] is None, k


def test_analyze_joint_steps_subtracts_dead_tick_using_sample_clock():
    hold0, seg, gap = 10, 30, 0.25
    n = hold0 + seg
    tgt = np.zeros(n)
    tgt[hold0:] = 0.2
    k = np.arange(seg, dtype=np.float64)
    q = np.zeros(n)
    q[hold0:] = 0.2 * (1.0 - np.exp(-k * DT / TAU))  # tick hold0 still reads 0 (1 dead tick)

    # 20 Hz everywhere except a 0.25 s stall on the dead tick (e.g. a slow bus read).
    t = np.arange(n, dtype=np.float64) * DT
    t[hold0:] = t[hold0 - 1] + gap + k * DT

    out = rs._analyze_joint_steps(tgt, q, t, dt_fallback=DT, step_thresh_rad=0.03)
    assert out["step_count"] == 1
    assert out["median_dead_ticks"] == 1.0
    assert out["median_t90_s"] == pytest.approx(gap + TAU * math.log(10.0), rel=0.05)
    # Deadtime is measured on the sample clock (0.25 s), not dead * dt (0.05 s).
    assert out["median_tau_s"] == pytest.approx(TAU, rel=0.10)
    assert out["pos_dir_steady_err_rad"] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------------------
# benchmark._eval_env aggregation
# ---------------------------------------------------------------------------------------


class _StubActor:
    def act(self, obs, obs_mean, obs_std, deterministic=True):
        return np.zeros(4, dtype=np.float32)


class _Bare:
    pass


class _StubEnv:
    """One-step episodes replaying a scripted list of terminal infos."""

    def __init__(self, infos: list[dict[str, Any]], rewards: list[float], peak_attr: float | None = None):
        self.infos = infos
        self.rewards = rewards
        self.reset_calls: list[tuple[int | None, dict | None]] = []
        self._ep = -1
        self._unwrapped: Any = _Bare()
        if peak_attr is not None:
            self._unwrapped.peak_tracking_err_rad = peak_attr

    @property
    def unwrapped(self):
        return self._unwrapped

    def reset(self, *, seed=None, options=None):
        self.reset_calls.append((seed, options))
        self._ep += 1
        return {"actor": np.zeros(3, dtype=np.float32)}, {}

    def step(self, action):
        return {"actor": np.zeros(3, dtype=np.float32)}, self.rewards[self._ep], True, False, self.infos[self._ep]


def _ep_info(legal: bool, pins: int, strike: bool, hw: Any = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "legal_delivery": legal,
        "credited_pins": pins,
        "legal_strike": strike,
        "end_reason": "settled",
        "outcome": {"launch_speed": 1.0, "launch_angle_err_rad": 0.0},
    }
    if hw is not None:
        info["hw_metrics"] = hw
    return info


def _hw(peak: float, rms: float, lash: float, lost: float, stall: float, sag: float, sat: float, **tags) -> dict:
    return dict(
        peak_tracking_err_rad=peak,
        rms_tracking_err_rad=rms,
        backlash_deadband_ticks=lash,
        backlash_lost_motion_rad=lost,
        stiction_stall_ticks=stall,
        max_elbow_sag_rad=sag,
        action_saturation_rate=sat,
        **tags,
    )


def test_eval_env_aggregates_hw_metrics_and_buckets():
    infos = [
        _ep_info(True, 3, True, _hw(0.10, 0.02, 4, 0.010, 2, 0.03, 0.10, preset="from_env", start_pose="pan_left")),
        _ep_info(True, 1, False, _hw(0.30, 0.04, 6, 0.030, 0, 0.05, 0.20)),
        _ep_info(False, 0, False, _hw(0.20, 0.06, 8, 0.020, 4, 0.01, 0.30)),
    ]
    env = _StubEnv(infos, rewards=[3.0, 1.0, -1.0])
    metrics, peak = benchmark._eval_env(
        env, _StubActor(), None, None, episodes=3, seed=100, presets=("a", "b"), start_poses=("p1", "p2", "p3"),
    )

    # Presets + poses: one cycle sweeps every pose with the same preset and seed.
    assert env.reset_calls == [
        (100, {"preset": "a", "start_pose": "p1"}),
        (100, {"preset": "a", "start_pose": "p2"}),
        (100, {"preset": "a", "start_pose": "p3"}),
    ]
    hw = metrics["hw_metrics"]
    assert set(hw) == HW_AGG_KEYS
    assert hw["mean_peak_tracking_err_rad"] == pytest.approx(0.20)
    assert hw["max_peak_tracking_err_rad"] == pytest.approx(0.30)
    assert hw["mean_rms_tracking_err_rad"] == pytest.approx(0.04)
    assert hw["mean_backlash_deadband_ticks"] == pytest.approx(6.0)
    assert hw["mean_backlash_lost_motion_rad"] == pytest.approx(0.02)
    assert hw["mean_stiction_stall_ticks"] == pytest.approx(2.0)
    assert hw["mean_max_elbow_sag_rad"] == pytest.approx(0.03)
    assert hw["max_elbow_sag_rad"] == pytest.approx(0.05)
    assert hw["mean_action_saturation_rate"] == pytest.approx(0.20)
    assert all(type(v) is float for v in hw.values())

    # No unwrapped.peak_tracking_err_rad -> fall back to max hw peak.
    assert peak == pytest.approx(0.30)

    # info['hw_metrics'] preset/start_pose tags win over reset options.
    assert set(metrics["by_preset"]) == {"from_env", "a"}
    assert metrics["by_preset"]["from_env"] == {
        "episodes": 1, "legal_rate": 1.0, "hit_rate": 1.0, "strike_rate": 1.0, "mean_pins": 3.0, "mean_return": 3.0,
    }
    assert metrics["by_preset"]["a"]["episodes"] == 2
    assert set(metrics["by_start_pose"]) == {"pan_left", "p2", "p3"}
    assert metrics["by_start_pose"]["p3"]["legal_rate"] == 0.0
    assert metrics["by_start_pose"]["p3"]["mean_return"] == -1.0

    assert metrics["episodes"] == 3
    assert metrics["legal_rate"] == pytest.approx(2 / 3)
    assert metrics["strike_rate"] == pytest.approx(1 / 3)
    assert metrics["mean_pins"] == pytest.approx(4 / 3)
    json.dumps(metrics)


def test_eval_env_pairs_every_pose_with_every_preset_across_cycles():
    infos = [_ep_info(True, 1, False, _hw(0.1, 0, 0, 0, 0, 0, 0)) for _ in range(6)]
    env = _StubEnv(infos, rewards=[0.0] * 6)
    metrics, _ = benchmark._eval_env(
        env, _StubActor(), None, None, episodes=6, seed=100, presets=("a", "b"), start_poses=("p1", "p2", "p3"),
    )
    assert env.reset_calls == [
        (100, {"preset": "a", "start_pose": "p1"}),
        (100, {"preset": "a", "start_pose": "p2"}),
        (100, {"preset": "a", "start_pose": "p3"}),
        (101, {"preset": "b", "start_pose": "p1"}),
        (101, {"preset": "b", "start_pose": "p2"}),
        (101, {"preset": "b", "start_pose": "p3"}),
    ]
    # Every pose sees both presets, each with the same seed as every other pose.
    for pose in ("p1", "p2", "p3"):
        seen = sorted((opts["preset"], seed) for seed, opts in env.reset_calls if opts["start_pose"] == pose)
        assert seen == [("a", 100), ("b", 101)]
    assert {k: v["episodes"] for k, v in metrics["by_preset"].items()} == {"a": 3, "b": 3}
    assert {k: v["episodes"] for k, v in metrics["by_start_pose"].items()} == {"p1": 2, "p2": 2, "p3": 2}


def test_eval_env_buckets_aggregate_repeated_names():
    infos = [_ep_info(True, 2, False, _hw(0.1, 0, 0, 0, 0, 0, 0)) for _ in range(4)]
    infos[1]["credited_pins"] = 0
    env = _StubEnv(infos, rewards=[1.0, 2.0, 3.0, 4.0])
    metrics, _ = benchmark._eval_env(
        env, _StubActor(), None, None, episodes=4, seed=0, presets=("a",), start_poses=("p1", "p2"),
    )
    assert metrics["by_preset"]["a"]["episodes"] == 4
    assert metrics["by_preset"]["a"]["hit_rate"] == pytest.approx(0.75)
    assert metrics["by_start_pose"]["p1"]["episodes"] == 2
    assert metrics["by_start_pose"]["p1"]["mean_return"] == pytest.approx(2.0)
    assert metrics["by_start_pose"]["p2"]["mean_pins"] == pytest.approx(1.0)


def test_eval_env_unwrapped_peak_attribute_takes_precedence():
    infos = [_ep_info(False, 0, False, _hw(0.9, 0, 0, 0, 0, 0, 0))]
    env = _StubEnv(infos, rewards=[0.0], peak_attr=0.5)
    metrics, peak = benchmark._eval_env(env, _StubActor(), None, None, episodes=1, seed=0)
    assert peak == pytest.approx(0.5)
    assert metrics["hw_metrics"]["max_peak_tracking_err_rad"] == pytest.approx(0.9)


def test_eval_env_backward_compatible_without_hw_metrics():
    infos = [_ep_info(True, 1, False), _ep_info(False, 0, False, hw="not-a-dict"), _ep_info(True, 0, False, hw={})]
    env = _StubEnv(infos, rewards=[1.0, 0.0, 0.5])
    metrics, peak = benchmark._eval_env(env, _StubActor(), None, None, episodes=3, seed=7)

    assert env.reset_calls == [(7, None), (8, None), (9, None)]
    assert "hw_metrics" not in metrics
    assert metrics["by_preset"] == {} and metrics["by_start_pose"] == {}
    assert peak == 0.0
    assert metrics["legal_rate"] == pytest.approx(2 / 3)


def test_eval_env_partial_hw_dict_defaults_missing_keys_to_zero():
    infos = [_ep_info(False, 0, False, hw={"peak_tracking_err_rad": 0.2})]
    env = _StubEnv(infos, rewards=[0.0])
    metrics, peak = benchmark._eval_env(env, _StubActor(), None, None, episodes=1, seed=0)
    hw = metrics["hw_metrics"]
    assert set(hw) == HW_AGG_KEYS
    assert hw["mean_peak_tracking_err_rad"] == pytest.approx(0.2)
    assert all(v == 0.0 for k, v in hw.items() if "peak" not in k)
    assert peak == pytest.approx(0.2)


# ---------------------------------------------------------------------------------------
# benchmark.run_benchmark (start poses, LagStress presets + hw_metrics) and _format_markdown
# ---------------------------------------------------------------------------------------


def _save_tiny_ckpt(path: Path, ws: Path) -> None:
    env = SO101BowlingEnv(cfg=load_config(ws), dr=False)
    try:
        obs_dim = int(env.observation_space["actor"].shape[0])
        layout = int(env.obs_layout_version)
    finally:
        env.close()
    actor = Actor(obs_dim, 4, hidden=8)
    torch.save(
        {
            "algo": "ppo",
            "obs_layout_version": layout,
            "history_len": 1,
            "obs_dim": obs_dim,
            "act_dim": 4,
            "args": {"hidden": 8},
            "actor_state_dict": actor.state_dict(),
            "obs_mean": torch.zeros(obs_dim, dtype=torch.float32),
            "obs_std": torch.ones(obs_dim, dtype=torch.float32),
        },
        path,
    )


def _run_benchmark_spied(**kwargs: Any) -> tuple[dict[str, Any], list[tuple[str, int | None, dict | None]]]:
    """run_benchmark with every env reset recorded as (kind, seed, options)."""
    recorded: list[tuple[str, int | None, dict | None]] = []
    orig_reset = SO101BowlingEnv.reset

    def spy_reset(self, *, seed=None, options=None):
        if isinstance(self, (benchmark._PhysicalLaggedArmEnv, benchmark._LaggedArmEnv)):
            kind = "lag"
        elif options and "start_pose" in options:
            kind = "pose"
        else:
            kind = "dr" if self.dr_enabled else "nodr"
        recorded.append((kind, seed, options))
        return orig_reset(self, seed=seed, options=options)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SO101BowlingEnv, "reset", spy_reset)
        report = benchmark.run_benchmark(**kwargs)
    return report, recorded


@pytest.fixture(scope="module")
def bench6(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One real 6-pin benchmark run with eval_start_poses=True and a single lag tau."""
    root = tmp_path_factory.mktemp("bench6")
    ckpt = root / "tiny6.pt"
    _save_tiny_ckpt(ckpt, WS_6PIN)
    out_json = root / "bench_new.json"
    report, recorded = _run_benchmark_spied(
        checkpoints=[str(ckpt)],
        workspace_config=str(WS_6PIN),
        dr_episodes=2,
        nodr_episodes=2,
        lag_taus=[0.05],
        out_json=str(out_json),
        eval_start_poses=True,
    )
    return {"report": report, "recorded": recorded, "out_json": out_json, "cfg": load_config(WS_6PIN)}


def test_run_benchmark_start_poses_lag_presets_and_hw_metrics(bench6: dict[str, Any]):
    report, recorded, cfg = bench6["report"], bench6["recorded"], bench6["cfg"]
    presets = list(cfg.dr.scene_presets)
    poses = list(cfg.dr.start_pose_presets)
    assert len(poses) == 6 and len(presets) >= 6

    lag_opts = [opt for kind, _, opt in recorded if kind == "lag"]
    assert lag_opts == [{"preset": p} for p in presets[:2]]

    # nodr_episodes=2 < 6 poses -> one cycle: every pose with presets[0] on the same seed.
    pose_calls = [(seed, opt) for kind, seed, opt in recorded if kind == "pose"]
    assert pose_calls == [(50000, {"preset": presets[0], "start_pose": poses[i]}) for i in range(6)]

    (entry,) = report["results"]
    sp = entry["StartPoses"]
    assert sp["episodes"] == 6
    assert set(sp["by_start_pose"]) == set(poses)
    assert all(v["episodes"] == 1 for v in sp["by_start_pose"].values())
    assert set(sp["by_preset"]) == {presets[0]}

    lag = entry["LagStress"]["0.05"]
    assert lag["tau"] == pytest.approx(0.05)
    assert set(lag["hw_metrics"]) == HW_AGG_KEYS
    assert set(entry["DR_heldout"]["hw_metrics"]) == HW_AGG_KEYS
    assert set(entry["NoDR"]["hw_metrics"]) == HW_AGG_KEYS
    assert sum(v["episodes"] for v in entry["NoDR"]["by_preset"].values()) == 2
    for m in entry["DR_heldout"]["hw_metrics"].values():
        assert math.isfinite(m) and m >= 0.0

    on_disk = json.loads(bench6["out_json"].read_text(encoding="utf-8"))
    assert on_disk["results"][0]["StartPoses"]["by_start_pose"].keys() == sp["by_start_pose"].keys()


def test_run_benchmark_start_poses_round_up_to_full_cycles(tmp_path: Path):
    ckpt = tmp_path / "tiny6.pt"
    _save_tiny_ckpt(ckpt, WS_6PIN)
    cfg = load_config(WS_6PIN)
    presets = list(cfg.dr.scene_presets)
    poses = list(cfg.dr.start_pose_presets)
    assert len(poses) == 6 and len(presets) >= 2

    report, recorded = _run_benchmark_spied(
        checkpoints=[str(ckpt)],
        workspace_config=str(WS_6PIN),
        dr_episodes=1,
        nodr_episodes=7,
        lag_taus=[],
        eval_start_poses=True,
    )
    # 6 * ceil(7 / 6) = 12 episodes: two full cycles over the poses.
    pose_calls = [(seed, opt) for kind, seed, opt in recorded if kind == "pose"]
    assert len(pose_calls) == 12
    for pose in poses:
        seen = [(seed, opt["preset"]) for seed, opt in pose_calls if opt["start_pose"] == pose]
        assert seen == [(50000, presets[0]), (50001, presets[1])], pose

    sp = report["results"][0]["StartPoses"]
    assert sp["episodes"] == 12
    assert {k: v["episodes"] for k, v in sp["by_start_pose"].items()} == {p: 2 for p in poses}
    assert {k: v["episodes"] for k, v in sp["by_preset"].items()} == {presets[0]: 6, presets[1]: 6}


def test_run_benchmark_default_has_no_start_poses(tmp_path: Path):
    ckpt = tmp_path / "tiny3.pt"
    _save_tiny_ckpt(ckpt, WS_3PIN)
    report = benchmark.run_benchmark(
        [str(ckpt)], workspace_config=str(WS_3PIN), dr_episodes=1, nodr_episodes=1, lag_taus=[]
    )
    (entry,) = report["results"]
    assert "StartPoses" not in entry and "LagStress" not in entry
    assert set(entry["DR_heldout"]["hw_metrics"]) == HW_AGG_KEYS
    # 3-pin config has no scene presets; env still tags its default start pose.
    assert entry["NoDR"]["by_preset"] == {}
    assert sum(v["episodes"] for v in entry["NoDR"]["by_start_pose"].values()) == 1


def test_parse_args_eval_start_poses_flag():
    assert benchmark.parse_args(["--checkpoints", "a.pt"]).eval_start_poses is False
    assert benchmark.parse_args(["--checkpoints", "a.pt", "--eval-start-poses"]).eval_start_poses is True


def _legacy_result(name: str = "runs/legacy.pt", *, dr_strike: float = 0.4) -> dict[str, Any]:
    base = {
        "episodes": 4,
        "legal_rate": 0.5,
        "hit_rate": 0.5,
        "strike_rate": dr_strike,
        "mean_pins": 1.5,
        "mean_return": 2.0,
        "median_launch_speed": 1.2,
        "median_angle_deg": 3.0,
        "end_reasons": {"settled": 4},
    }
    return {
        "checkpoint": name,
        "algo": "ppo",
        "history_len": 1,
        "NoDR": dict(base, strike_rate=0.25),
        "DR_heldout": base,
        "LagStress": {
            "0.08": {"tau": 0.08, "strike": 0.1, "pins": 1.0, "legal": 0.5, "peak_tracking_err_rad": 0.123}
        },
    }


def test_format_markdown_new_and_legacy_tables(bench6: dict[str, Any]):
    new = bench6["report"]["results"][0]
    md = benchmark._format_markdown([new, _legacy_result()], [0.05, 0.08])

    assert md.startswith("| Checkpoint | Algo | H | NoDR Strike |")
    assert "| tiny6.pt | ppo | 1 |" in md and "| legacy.pt | ppo | 1 |" in md
    assert "| Checkpoint | tau (s) | Legal | Pins | Strike | Peak Track Err (rad) |" in md
    assert "| legacy.pt | 0.08 | 0.50 | 1.00 | 0.10 | 0.123 |" in md
    assert "| tiny6.pt | 0.05 |" in md

    hw_section = md.split("### Hardware Diagnostics (DR)")[1].split("### Start-Pose Breakdown")[0]
    assert "| tiny6.pt |" in hw_section and "legacy.pt" not in hw_section
    pose_section = md.split("### Start-Pose Breakdown")[1]
    assert "legacy.pt" not in pose_section
    for pose in bench6["cfg"].dr.start_pose_presets:
        assert f"| tiny6.pt | {pose} | 1 |" in pose_section

    legacy_md = benchmark._format_markdown([_legacy_result()], [0.08])
    assert "Hardware Diagnostics" not in legacy_md and "Start-Pose Breakdown" not in legacy_md
    assert "| legacy.pt | 0.08 |" in legacy_md


def test_format_markdown_partial_hw_metrics_defaults_missing_to_zero():
    partial = _legacy_result("runs/partial.pt")
    partial["DR_heldout"] = dict(
        partial["DR_heldout"],
        hw_metrics={"mean_peak_tracking_err_rad": 0.5, "mean_max_elbow_sag_rad": 0.042},
    )
    md = benchmark._format_markdown([partial], [0.08])  # must not raise KeyError
    hw_section = md.split("### Hardware Diagnostics (DR)")[1]
    assert "| partial.pt | 0.500 | 0.000 | 0.0 | 0.0000 | 0.0 | 0.042 | 0.000 |" in hw_section


# ---------------------------------------------------------------------------------------
# load_benchmark_reports / build_report / render_markdown / render_html / CLI main
# ---------------------------------------------------------------------------------------

ESC_CKPT = "runs/<b>&ckpt.pt"


def _write_legacy_bench(path: Path) -> Path:
    data = {
        "seed": 50000,
        "dr_episodes": 4,
        "nodr_episodes": 2,
        "lag_taus": [0.08],
        "workspace_config": "",
        "results": [_legacy_result(ESC_CKPT, dr_strike=0.9)],
    }
    return _write(path, json.dumps(data))


def test_load_benchmark_reports_legacy_and_new(tmp_path: Path, bench6: dict[str, Any]):
    legacy = _write_legacy_bench(tmp_path / "legacy.json")
    minimal = _write(tmp_path / "minimal.json", "{}")
    reports = rs.load_benchmark_reports([legacy, bench6["out_json"], minimal])

    assert [r["name"] for r in reports] == ["legacy.json", "bench_new.json", "minimal.json"]
    old, new, empty = reports
    assert old["lag_mode"] == "" and old["lag_taus"] == [0.08] and old["seed"] == 50000
    assert "hw_metrics" not in old["results"][0]["DR_heldout"]
    assert new["lag_mode"] == "physical" and new["lag_taus"] == [0.05]
    assert "StartPoses" in new["results"][0]
    assert empty == {
        "path": str(minimal),
        "name": "minimal.json",
        "seed": None,
        "dr_episodes": None,
        "nodr_episodes": None,
        "lag_taus": [],
        "lag_mode": "",
        "workspace_config": "",
        "results": [],
    }


def test_build_and_render_legacy_only_report(tmp_path: Path):
    report = rs.build_report(bench_jsons=[_write_legacy_bench(tmp_path / "legacy.json")])
    assert report["summary"]["best_benchmark"] == {
        "checkpoint": "<b>&ckpt.pt", "algo": "ppo", "dr_strike": 0.9, "dr_pins": 1.5,
    }
    md = rs.render_markdown(report)
    assert "## Simulation Benchmarks" in md and "### Lag Stress" in md
    assert "Hardware Diagnostics" not in md and "Start-Pose Breakdown" not in md
    assert "## Training Runs" not in md and "## Real-Robot Telemetry" not in md
    page = rs.render_html(report)
    assert "&lt;b&gt;&amp;ckpt.pt" in page and "<b>&ckpt" not in page


def test_render_html_escapes_script_injection_in_every_field(tmp_path: Path):
    xss = "<script>alert(1)</script>"
    # Path(...).name drops anything before a "/", so filename-derived fields get "<script>" without the closer.
    result = _legacy_result(f"runs/{xss.replace('/', '')}.pt")
    result["algo"] = xss
    result["history_len"] = xss
    bench = _write(tmp_path / "bench.json", json.dumps({"results": [result], "lag_taus": [0.08]}))
    arrs = _step_response_arrays()
    session = _save_npz(tmp_path / "<script>alert(1).npz", **arrs, fault=np.bool_(False))

    report = rs.build_report(bench_jsons=[bench], real_npz=[session])
    assert report["real_sessions"][0]["name"] == "<script>alert(1).npz"
    page = rs.render_html(report)
    assert "<script" not in page and "</script>" not in page
    assert "<td>&lt;script&gt;alert(1)&lt;/script&gt;</td>" in page  # algo and history_len cells
    assert page.count("<td>&lt;script&gt;alert(1)&lt;/script&gt;</td>") == 2
    assert "&lt;script&gt;alert(1)&lt;script&gt;.pt" in page  # checkpoint name
    assert "<td>&lt;script&gt;alert(1).npz</td>" in page  # session name


def test_render_empty_report():
    report = rs.build_report()
    assert report["summary"]["best_benchmark"] is None
    assert report["summary"]["max_real_peak_err_rad"] == 0.0
    md = rs.render_markdown(report)
    assert md.startswith("# Sim-to-Real Telemetry Report\n")
    assert "##" not in md.replace("# Sim-to-Real", "")
    page = rs.render_html(report)
    assert page.count("<svg") == 1 and "no data" in page


@pytest.fixture
def report_inputs(tmp_path: Path, bench6: dict[str, Any]) -> dict[str, Path]:
    logs = tmp_path / "logs"
    _write(logs / "ppo_run.log", PPO_LOG)
    _write(logs / "sac_run.TXT", SAC_LOG)
    _write(logs / "td3_run.LOG", TD3_LOG)
    _write(logs / "README.md", "step=1/2 eps=1 ret=0 touch=0 legal=0 pins=0 strike=0 sps=1\n")

    benches = tmp_path / "bench"
    _write_legacy_bench(benches / "a_legacy.json")
    _write(benches / "b_new.json", bench6["out_json"].read_text(encoding="utf-8"))
    _write(benches / "notes.csv", "not,json\n")
    (benches / "nested.json").mkdir()  # directories are skipped

    real = tmp_path / "real"
    arrs = _step_response_arrays()
    n = len(arrs["t"])
    _save_npz(
        real / "shadow_ok.npz", **arrs, **_pr30_extras(n), q_sim=arrs["q_real"],
        fault=np.bool_(False), interrupted=np.bool_(False),
    )
    _save_npz(
        real / "tandem_ok.npz", **arrs, obs_actor=np.zeros((n, 8), np.float32),
        legal_strike=np.bool_(True), credited_pins=np.int64(3),
    )
    _save_zero_tick_npz(real / "zz_aborted.npz")
    _write(real / "notes.txt", "ignored")
    return {"logs": logs, "bench": benches, "real": real, "out": tmp_path / "out"}


def test_cli_main_writes_md_json_html(report_inputs: dict[str, Path], capsys: pytest.CaptureFixture[str]):
    out = report_inputs["out"]
    md_path, json_path, html_path = out / "r.md", out / "nested" / "r.json", out / "r.html"
    rc = rs.main([
        "--train-logs", str(report_inputs["logs"]),
        "--bench-jsons", str(report_inputs["bench"]),
        "--real-npz", str(report_inputs["real"]),
        "--out-md", str(md_path),
        "--out-json", str(json_path),
        "--out-html", str(html_path),
    ])
    assert rc == 0
    assert capsys.readouterr().out == ""

    data = json.loads(json_path.read_text(encoding="utf-8"))
    summary = data["summary"]
    assert [r["name"] for r in data["train_runs"]] == ["ppo_run.log", "sac_run.TXT", "td3_run.LOG"]
    assert [r["algo_hint"] for r in data["train_runs"]] == ["ppo", "sac", "td3"]
    assert [b["name"] for b in data["benchmarks"]] == ["a_legacy.json", "b_new.json"]
    assert [s["name"] for s in data["real_sessions"]] == ["shadow_ok.npz", "tandem_ok.npz", "zz_aborted.npz"]
    assert [s["mode"] for s in data["real_sessions"]] == ["shadow", "tandem", "shadow"]
    assert summary["n_train_runs"] == 3
    assert summary["n_benchmarks"] == 2 and summary["n_benchmark_checkpoints"] == 2
    assert summary["n_real_sessions"] == 3 and summary["n_real_faults"] == 1
    assert summary["best_benchmark"]["checkpoint"] == "<b>&ckpt.pt"
    assert summary["max_real_peak_err_rad"] == pytest.approx(0.204)
    assert data["real_sessions"][0]["sim_vs_real_rms_rad"] == 0.0

    md = md_path.read_text(encoding="utf-8")
    for section in (
        "# Sim-to-Real Telemetry Report",
        "## Training Runs",
        "## Simulation Benchmarks",
        "### Lag Stress",
        "### Hardware Diagnostics (DR)",
        "### Start-Pose Breakdown",
        "## Real-Robot Telemetry",
        "### Loop Timing (ms)",
        "### Per-Joint Tracking & Step Response",
    ):
        assert section in md, section
    assert "| ppo_run.log | ppo | 1000 | 128 / 2.00 / 0.50 / 3.10 |" in md
    assert "| tandem_ok.npz | tandem |" in md and "| 1 / 3 |" in md
    assert "| zz_aborted.npz | shadow | 0 | 0.00 | YES |" in md
    assert "| shadow_ok.npz | dwell_ms | 30.00 | 30.00 | 30.00 |" in md
    assert "| shadow_ok.npz | elbow_flex |" in md

    page = html_path.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert page.count("<svg") >= 6
    assert "http://" not in page and "https://" not in page
    assert "<script" not in page and "<link" not in page
    assert "&lt;b&gt;&amp;ckpt.pt" in page and "<b>&ckpt" not in page
    assert "Real-Robot Sessions" in page and "Benchmark Summary" in page
    assert "DR Mean Max Elbow Sag" in page and "Lag Stress Strike Rate vs Tau" in page


def test_cli_main_stdout_markdown_without_out_flags(
    report_inputs: dict[str, Path], capsys: pytest.CaptureFixture[str]
):
    log_file = report_inputs["logs"] / "ppo_run.log"
    rc = rs.main(["--train-logs", str(log_file), "--real-npz", str(report_inputs["real"])])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith("# Sim-to-Real Telemetry Report")
    assert "| ppo_run.log | ppo |" in out
    assert "## Real-Robot Telemetry" in out
    assert "## Simulation Benchmarks" not in out
    assert not report_inputs["out"].exists()

"""Tests for ActorHistoryWrapper, train_ppo_history, benchmark, and colab_runner."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tarfile

import gymnasium as gym
import numpy as np
import pytest
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import benchmark
import colab_runner
import eval as eval_script
import train as train_ppo
import train_ppo_history
import train_sac
import train_td3
from so101_bowling import SO101BowlingEnv, load_config
from so101_bowling.env import ACTOR_OBS_DIM, CRITIC_OBS_DIM, OBS_LAYOUT_VERSION
from so101_bowling.policy import Actor, load_any_actor


def test_actor_history_wrapper_stacking_and_reset_padding():
    base_env = SO101BowlingEnv(dr=False)
    env = train_ppo_history.ActorHistoryWrapper(base_env, history_len=4)
    try:
        assert getattr(env, "obs_layout_version", None) == OBS_LAYOUT_VERSION
        assert env.observation_space["actor"].shape == (4 * ACTOR_OBS_DIM,)
        assert env.observation_space["critic"].shape == (CRITIC_OBS_DIM,)

        obs0, _ = env.reset(seed=0)
        actor0 = obs0["actor"]
        critic0 = obs0["critic"]
        assert actor0.shape == (4 * ACTOR_OBS_DIM,)
        assert critic0.shape == (CRITIC_OBS_DIM,)
        frames0 = actor0.reshape(4, ACTOR_OBS_DIM)
        for k in range(1, 4):
            np.testing.assert_allclose(frames0[k], frames0[0])

        obs1, _, _, _, _ = env.step(np.array([0.5, -0.3, 0.2, 0.1], dtype=np.float32))
        frames1 = obs1["actor"].reshape(4, ACTOR_OBS_DIM)
        np.testing.assert_allclose(frames1[0], frames0[0])
        np.testing.assert_allclose(frames1[2], frames0[0])
        assert not np.allclose(frames1[3], frames0[0])

        obs2, _, _, _, _ = env.step(np.array([-0.4, 0.4, -0.2, 0.3], dtype=np.float32))
        frames2 = obs2["actor"].reshape(4, ACTOR_OBS_DIM)
        np.testing.assert_allclose(frames2[2], frames1[3])
        assert obs2["critic"].shape == (CRITIC_OBS_DIM,)

        # Subsequent reset replaces entire history with copies of new initial frame.
        obs_re, _ = env.reset(seed=1)
        frames_re = obs_re["actor"].reshape(4, ACTOR_OBS_DIM)
        for k in range(1, 4):
            np.testing.assert_allclose(frames_re[k], frames_re[0])
    finally:
        env.close()


def test_lr_schedules():
    cfg_cos = train_ppo_history.PPOHistoryConfig(lr=1e-3, lr_schedule="cosine")
    cfg_lin = train_ppo_history.PPOHistoryConfig(lr=1e-3, lr_schedule="linear")
    cfg_con = train_ppo_history.PPOHistoryConfig(lr=1e-3, lr_schedule="constant")

    assert math.isclose(train_ppo_history._compute_lr(cfg_cos, 0, 10), 1e-3)
    assert math.isclose(train_ppo_history._compute_lr(cfg_cos, 5, 10), 5e-4, rel_tol=1e-6)
    assert math.isclose(train_ppo_history._compute_lr(cfg_cos, 10, 10), 0.0, abs_tol=1e-12)
    assert math.isclose(train_ppo_history._compute_lr(cfg_lin, 5, 10), 5e-4)
    assert math.isclose(train_ppo_history._compute_lr(cfg_con, 9, 10), 1e-3)


def test_train_ppo_history_smoke_and_resume(tmp_path: Path):
    out_ckpt = tmp_path / "ppo_hist.pt"
    train_ppo_history.main([
        "--total-steps", "64",
        "--rollout-steps", "64",
        "--batch-size", "32",
        "--epochs", "1",
        "--hidden", "16",
        "--history-len", "4",
        "--eval-every", "64",
        "--eval-episodes", "2",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--out", str(out_ckpt),
    ])

    assert out_ckpt.exists()
    latest_ckpt = tmp_path / "ppo_hist_latest.pt"
    best_ckpt = tmp_path / "ppo_hist_best.pt"
    assert latest_ckpt.exists()
    assert best_ckpt.exists()

    ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert ckpt["algo"] == "ppo_history"
    assert ckpt["history_len"] == 4
    assert ckpt["base_obs_dim"] == ACTOR_OBS_DIM
    assert ckpt["obs_dim"] == 4 * ACTOR_OBS_DIM
    assert ckpt["critic_obs_dim"] == CRITIC_OBS_DIM
    assert ckpt["obs_layout_version"] == OBS_LAYOUT_VERSION
    assert ckpt["workspace_config"] == ""
    assert ckpt["global_step"] == 64

    train_ppo_history.main([
        "--total-steps", "128",
        "--rollout-steps", "64",
        "--batch-size", "32",
        "--epochs", "1",
        "--hidden", "16",
        "--history-len", "4",
        "--eval-every", "64",
        "--eval-episodes", "2",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--resume", str(latest_ckpt),
        "--out", str(out_ckpt),
    ])
    resumed_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert resumed_ckpt["global_step"] == 128


def test_benchmark_end_to_end_and_lag_env(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    ppo_ckpt = tmp_path / "ppo.pt"
    hist_ckpt = tmp_path / "ppo_hist.pt"
    out_json = tmp_path / "bench.json"

    train_ppo.main([
        "--total-steps", "32",
        "--rollout-steps", "32",
        "--batch-size", "16",
        "--epochs", "1",
        "--hidden", "16",
        "--eval-every", "0",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--out", str(ppo_ckpt),
    ])
    train_ppo_history.main([
        "--total-steps", "32",
        "--rollout-steps", "32",
        "--batch-size", "16",
        "--epochs", "1",
        "--hidden", "16",
        "--history-len", "4",
        "--eval-every", "0",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--out", str(hist_ckpt),
    ])

    benchmark.main([
        "--checkpoints", str(ppo_ckpt), str(hist_ckpt),
        "--dr-episodes", "3",
        "--nodr-episodes", "2",
        "--seed", "50000",
        "--lag-taus", "0.05",
        "--out-json", str(out_json),
    ])
    captured = capsys.readouterr().out
    assert "| Checkpoint | Algo | H |" in captured
    assert "| Checkpoint | tau (s) | Legal | Pins | Strike | Peak Track Err (rad) |" in captured

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["results"]) == 2
    r_ppo, r_hist = data["results"]
    assert r_ppo["algo"] == "ppo"
    assert r_ppo["history_len"] == 1
    assert r_hist["algo"] == "ppo_history"
    assert r_hist["history_len"] == 4

    for r in (r_ppo, r_hist):
        for suite in ("NoDR", "DR_heldout"):
            m = r[suite]
            assert set(m.keys()) >= {
                "legal_rate",
                "hit_rate",
                "strike_rate",
                "mean_pins",
                "mean_return",
                "median_launch_speed",
                "median_angle_deg",
                "end_reasons",
            }
        lag = r["LagStress"]["0.05"]
        assert set(lag.keys()) >= {"strike", "pins", "legal", "peak_tracking_err_rad"}

    # Verify --lag-taus none skips LagStress cleanly.
    out_json_nolag = tmp_path / "bench_nolag.json"
    benchmark.main([
        "--checkpoints", str(hist_ckpt),
        "--dr-episodes", "1",
        "--nodr-episodes", "1",
        "--lag-taus", "none",
        "--out-json", str(out_json_nolag),
    ])
    nolag_data = json.loads(out_json_nolag.read_text(encoding="utf-8"))
    assert "LagStress" not in nolag_data["results"][0]

    # Verify _LaggedArmEnv tracks 1st-order lag + 12 deg cap.
    lag_env = benchmark._LaggedArmEnv(tau_s=0.10, max_relative_deg=12.0)
    try:
        lag_env.reset(seed=0)
        q_prev = lag_env.data.qpos[lag_env.ids.active_qpos_addrs].copy()
        lag_env.step(np.ones(4, dtype=np.float32))
        q_next = lag_env.data.qpos[lag_env.ids.active_qpos_addrs].copy()
        max_step = float(np.max(np.abs(q_next - q_prev)))
        assert max_step <= math.radians(12.0) + 1e-6
        assert lag_env.peak_tracking_err_rad > 0.0
    finally:
        lag_env.close()


def test_colab_runner_bundle_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    repo_root = Path(__file__).resolve().parents[1]
    bundle_path = tmp_path / "bundle.tar.gz"
    colab_runner.build_source_bundle(repo_root, bundle_path)
    assert bundle_path.exists()

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = tf.getnames()
    assert "pyproject.toml" in names
    assert "uv.lock" in names
    assert "README.md" in names
    assert any(n.startswith("src/so101_bowling/") for n in names)
    assert any(n.startswith("scripts/") for n in names)
    assert any(n.startswith("configs/") for n in names)
    assert any(n.startswith("assets/") for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    cfg_dir = tmp_path / "jobs"
    dl_dir = tmp_path / "downloads"
    with pytest.raises(SystemExit) as exc:
        colab_runner.main([
            "launch",
            "--name", "hist-run",
            "--gpu", "L4",
            "--high-mem",
            "--script", "scripts/train_ppo_history.py",
            "--args", "--config configs/ppo_history.yaml --num-envs auto --out checkpoints/ppo_hist.pt",
            "--download-dir", str(dl_dir),
            "--config-dir", str(cfg_dir),
            "--dry-run",
        ])
    assert exc.value.code == 0

    out = capsys.readouterr().out
    assert "--auth=oauth2" in out
    assert f"--config {cfg_dir / 'hist-run.json'}" in out
    assert "--timeout 0" in out
    assert "stop -s hist-run" in out
    assert "new -s hist-run --gpu L4\n" in out
    assert colab_runner._gpu_fallback_chain("G4") == ["G4", "L4", "T4", "none"]
    assert colab_runner._gpu_fallback_chain("L4") == ["L4", "G4", "T4", "none"]
    assert colab_runner._gpu_fallback_chain("A100") == ["A100", "L4", "G4", "T4", "none"]
    assert "--high-mem" in colab_runner._build_new_cmd("colab", cfg_dir / "g4.json", "g4", "G4", True)
    assert "--high-mem" not in colab_runner._build_new_cmd("colab", cfg_dir / "l4.json", "l4", "L4", True)
    assert (cfg_dir / "hist-run_bundle.tar.gz").exists()
    driver_text = (cfg_dir / "hist-run_remote.py").read_text(encoding="utf-8")
    assert "COLAB_JOB_OK" in driver_text
    assert "uv" in driver_text
    assert "sync" in driver_text


def test_colab_runner_gpu_fallback_and_always_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess

    cfg_dir = tmp_path / "jobs"
    dl_dir = tmp_path / "downloads"
    calls: list[tuple[list[str], float | None]] = []

    def fake_run_cmd(cmd, *, timeout=None, check=True):
        cmd_list = list(cmd)
        calls.append((cmd_list, timeout))
        if "new" in cmd_list and "L4" in cmd_list:
            raise subprocess.TimeoutExpired(cmd_list, timeout or colab_runner.PROVISION_TIMEOUT_S)
        if "download" in cmd_list and str(cmd_list[-2]).endswith("manifest.txt"):
            Path(cmd_list[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(cmd_list[-1]).write_text("/content/work/out/fb.log\n", encoding="utf-8")
        elif "download" in cmd_list:
            Path(cmd_list[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(cmd_list[-1]).write_text("ok\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd_list, 0)

    monkeypatch.setattr(colab_runner, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(colab_runner, "_run_streaming_capture", lambda cmd: "ok\nCOLAB_JOB_OK\n")

    with pytest.raises(SystemExit) as exc:
        colab_runner.main([
            "launch",
            "--name", "fb",
            "--gpu", "L4",
            "--script", "scripts/train_ppo_history.py",
            "--args", "--total-steps 64",
            "--download-dir", str(dl_dir),
            "--config-dir", str(cfg_dir),
        ])
    assert exc.value.code == 0

    new_calls = [(c, t) for c, t in calls if "new" in c]
    assert len(new_calls) == 2
    assert "L4" in new_calls[0][0] and new_calls[0][1] == 180
    assert "G4" in new_calls[1][0] and new_calls[1][1] == 180
    stop_calls = [c for c, _ in calls if "stop" in c]
    assert len(stop_calls) >= 2
    assert (dl_dir / "fb.log").exists()


def test_benchmark_sac_td3_dispatch_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys
    import types

    bad_ckpt = tmp_path / "bad_layout.pt"
    torch.save({"obs_layout_version": 999, "obs_dim": ACTOR_OBS_DIM, "act_dim": 4}, bad_ckpt)
    with pytest.raises(ValueError, match="obs_layout_version"):
        benchmark.run_benchmark([str(bad_ckpt)], dr_episodes=1, nodr_episodes=1, lag_taus=[])

    sac_ckpt = tmp_path / "sac.pt"
    torch.save({"algo": "sac", "obs_layout_version": OBS_LAYOUT_VERSION, "history_len": 1}, sac_ckpt)

    class _DummyActor:
        def act(self, obs, mean, std, *, deterministic=True):
            assert obs.shape == (ACTOR_OBS_DIM,)
            assert deterministic is True
            return np.zeros(4, dtype=np.float32)

    fake_algos = types.ModuleType("so101_bowling.algos")
    fake_algos.load_offpolicy_actor = lambda _p: (
        _DummyActor(),
        np.zeros(ACTOR_OBS_DIM, dtype=np.float32),
        np.ones(ACTOR_OBS_DIM, dtype=np.float32),
    )
    monkeypatch.setitem(sys.modules, "so101_bowling.algos", fake_algos)

    report = benchmark.run_benchmark([str(sac_ckpt)], dr_episodes=1, nodr_episodes=1, lag_taus=[])
    assert report["results"][0]["algo"] == "sac"


def test_ppo_v4_6pin_smoke_resume_and_eval(tmp_path: Path):
    ws6 = str(Path(__file__).resolve().parents[1] / "configs" / "workspace_hard_6pin.yaml")
    out_ckpt = tmp_path / "ppo_v4.pt"
    train_ppo.main([
        "--workspace-config", ws6,
        "--total-steps", "32",
        "--rollout-steps", "32",
        "--batch-size", "16",
        "--epochs", "1",
        "--hidden", "16",
        "--eval-every", "32",
        "--eval-episodes", "2",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--out", str(out_ckpt),
    ])

    payload = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert payload["obs_layout_version"] == 4
    assert payload["obs_dim"] == 53
    assert payload["critic_obs_dim"] == 132
    assert payload["global_step"] == 32

    train_ppo.main([
        "--workspace-config", ws6,
        "--total-steps", "64",
        "--rollout-steps", "32",
        "--batch-size", "16",
        "--epochs", "1",
        "--hidden", "16",
        "--eval-every", "0",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--resume", str(tmp_path / "ppo_v4_latest.pt"),
        "--out", str(out_ckpt),
    ])
    resumed = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert resumed["obs_layout_version"] == 4
    assert resumed["global_step"] == 64

    summary = eval_script.evaluate(
        eval_script.parse_args(["--workspace-config", ws6, "--checkpoint", str(out_ckpt), "--episodes", "2"])
    )
    assert summary["episodes"] == 2

    with pytest.raises(ValueError, match="obs_layout_version"):
        eval_script.evaluate(eval_script.parse_args(["--checkpoint", str(out_ckpt), "--episodes", "1"]))


def test_ppo_history_v4_6pin_smoke_resume_and_eval(tmp_path: Path):
    ws6 = str(Path(__file__).resolve().parents[1] / "configs" / "workspace_hard_6pin.yaml")
    out_ckpt = tmp_path / "ppo_hist_v4.pt"
    train_ppo_history.main([
        "--workspace-config", ws6,
        "--total-steps", "32",
        "--rollout-steps", "32",
        "--batch-size", "16",
        "--epochs", "1",
        "--hidden", "16",
        "--history-len", "4",
        "--eval-every", "32",
        "--eval-episodes", "2",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--out", str(out_ckpt),
    ])

    payload = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert payload["algo"] == "ppo_history"
    assert payload["obs_layout_version"] == 4
    assert payload["base_obs_dim"] == 53
    assert payload["obs_dim"] == 212
    assert payload["critic_obs_dim"] == 132

    train_ppo_history.main([
        "--workspace-config", ws6,
        "--total-steps", "64",
        "--rollout-steps", "32",
        "--batch-size", "16",
        "--epochs", "1",
        "--hidden", "16",
        "--history-len", "4",
        "--eval-every", "0",
        "--save-every", "0",
        "--num-envs", "1",
        "--device", "cpu",
        "--resume", str(tmp_path / "ppo_hist_v4_latest.pt"),
        "--out", str(out_ckpt),
    ])
    assert torch.load(out_ckpt, map_location="cpu", weights_only=True)["global_step"] == 64

    summary = eval_script.evaluate(
        eval_script.parse_args(["--workspace-config", ws6, "--checkpoint", str(out_ckpt), "--episodes", "2"])
    )
    assert summary["episodes"] == 2


def test_eval_and_load_any_actor_dispatch_sac_and_td3(tmp_path: Path):
    sac_ckpt = tmp_path / "sac_smoke.pt"
    td3_ckpt = tmp_path / "td3_smoke.pt"

    train_sac.main([
        "--total-steps", "32",
        "--num-envs", "1",
        "--learning-starts", "16",
        "--batch-size", "16",
        "--utd", "0.5",
        "--hidden", "16",
        "--eval-every", "0",
        "--save-every", "0",
        "--buffer-size", "256",
        "--device", "cpu",
        "--out", str(sac_ckpt),
    ])
    train_td3.main([
        "--total-steps", "32",
        "--num-envs", "1",
        "--learning-starts", "16",
        "--batch-size", "16",
        "--utd", "0.5",
        "--hidden", "16",
        "--eval-every", "0",
        "--save-every", "0",
        "--buffer-size", "256",
        "--device", "cpu",
        "--out", str(td3_ckpt),
    ])

    for algo_name, ckpt in (("sac", sac_ckpt), ("td3", td3_ckpt)):
        actor, mean, std, meta = load_any_actor(ckpt, expected_layout_version=OBS_LAYOUT_VERSION)
        assert meta["algo"] == algo_name
        assert meta["history_len"] == 1
        assert meta["obs_layout_version"] == OBS_LAYOUT_VERSION
        assert mean.shape == std.shape == (ACTOR_OBS_DIM,)
        assert actor.act(np.zeros(ACTOR_OBS_DIM, dtype=np.float32), mean, std).shape == (4,)

        summary = eval_script.evaluate(
            eval_script.parse_args(["--checkpoint", str(ckpt), "--episodes", "2"])
        )
        assert summary["episodes"] == 2


def test_v4_best_score_ranks_mean_pins_and_async_spawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws6 = str(Path(__file__).resolve().parents[1] / "configs" / "workspace_hard_6pin.yaml")
    out_ckpt = tmp_path / "ppo_v4_rank.pt"
    evals = iter([(-1.0, 1.0, 1.0, 1.0, 0.50), (15.0, 1.0, 1.0, 3.0, 0.20)])
    monkeypatch.setattr(train_ppo, "_evaluate_greedy", lambda *_a, **_kw: next(evals))

    cfg = train_ppo.PPOConfig(
        total_steps=64,
        rollout_steps=32,
        batch_size=16,
        epochs=1,
        hidden=16,
        eval_every=32,
        eval_episodes=2,
        save_every=0,
        num_envs=1,
        device="cpu",
        workspace_config=ws6,
        out=str(out_ckpt),
    )
    train_ppo.train(cfg)

    final = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert final["best_score"] == [3.0, 0.2, 15.0]
    best = torch.load(tmp_path / "ppo_v4_rank_best.pt", map_location="cpu", weights_only=True)
    assert best["global_step"] == 64

    envs = train_ppo._make_vector_env(train_ppo.PPOConfig(num_envs=2), 2)
    try:
        assert isinstance(envs, gym.vector.AsyncVectorEnv)
        obs, _ = envs.reset(seed=[0, 1])
        assert obs["actor"].shape == (2, ACTOR_OBS_DIM)
        envs.step(np.zeros((2, 4), dtype=np.float32))
    finally:
        envs.close()


def _save_tiny_ppo_ckpt(path: Path, obs_dim: int, layout_version: int) -> None:
    actor = Actor(obs_dim, 4, hidden=8)
    torch.save(
        {
            "algo": "ppo",
            "obs_layout_version": layout_version,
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


def test_on_coast_step_dt_determinism_and_eval_sync(monkeypatch: pytest.MonkeyPatch):
    base_cfg = load_config()
    cfg_rem = replace(base_cfg, delivery=replace(base_cfg.delivery, max_steps=1, quiet_dwell_s=0.11))
    cfg_exact = replace(base_cfg, delivery=replace(base_cfg.delivery, max_steps=1, quiet_dwell_s=0.10))

    coast_dts: list[float] = []
    env_none = SO101BowlingEnv(cfg=cfg_rem, dr=False, on_coast_step=None)
    env_cb = SO101BowlingEnv(cfg=cfg_rem, dr=False, on_coast_step=coast_dts.append)
    try:
        o1, _ = env_none.reset(seed=0)
        o2, _ = env_cb.reset(seed=0)
        np.testing.assert_array_equal(o1["actor"], o2["actor"])
        np.testing.assert_array_equal(o1["critic"], o2["critic"])

        act = np.zeros(4, dtype=np.float32)
        s1, r1, t1, tr1, i1 = env_none.step(act)
        s2, r2, t2, tr2, i2 = env_cb.step(act)
        assert t1 and not tr1
        assert coast_dts == pytest.approx([0.0, 0.05, 0.05, 0.01])
        assert sum(coast_dts) == pytest.approx(0.11)
        np.testing.assert_array_equal(s1["actor"], s2["actor"])
        np.testing.assert_array_equal(s1["critic"], s2["critic"])
        assert r1 == r2 and t1 == t2 and tr1 == tr2 and i1 == i2
    finally:
        env_none.close()
        env_cb.close()

    exact_dts: list[float] = []
    env_exact = SO101BowlingEnv(cfg=cfg_exact, dr=False, on_coast_step=exact_dts.append)
    try:
        env_exact.reset(seed=0)
        _, _, term, _, _ = env_exact.step(np.zeros(4, dtype=np.float32))
        assert term
        assert exact_dts == pytest.approx([0.0, 0.05, 0.05])
    finally:
        env_exact.close()

    # Verify eval.py skips duplicate post-step sync/sleep when coasting already synced.
    import mujoco.viewer

    sync_calls: list[str] = []
    sleep_calls: list[float] = []

    class _FakeViewer:
        def is_running(self) -> bool:
            return True

        def sync(self) -> None:
            sync_calls.append("sync")

        def close(self) -> None:
            sync_calls.append("close")

    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *_a, **_kw: _FakeViewer())
    monkeypatch.setattr(eval_script, "load_config", lambda *_a, **_kw: cfg_rem)
    monkeypatch.setattr(eval_script.time, "sleep", lambda dt: sleep_calls.append(float(dt)))

    summary = eval_script.evaluate(
        eval_script.parse_args(["--random", "--episodes", "1", "--gui", "--no-dr"])
    )
    assert summary["episodes"] == 1
    assert sync_calls.count("sync") == len(coast_dts)
    assert sleep_calls == pytest.approx([0.05, 0.05, 0.01])


def test_benchmark_lag_modes_3pin_and_6pin(tmp_path: Path):
    ws6_path = Path(__file__).resolve().parents[1] / "configs" / "workspace_hard_6pin.yaml"
    ws3_cfg = load_config()
    ws6_cfg = load_config(ws6_path)

    for cfg in (ws3_cfg, ws6_cfg):
        phys_env = benchmark._PhysicalLaggedArmEnv(cfg=cfg, tau_s=0.08)
        try:
            aids, dofs = phys_env.ids.active_actuator_ids, phys_env.ids.active_qvel_addrs
            np.testing.assert_allclose(phys_env.model.actuator_gainprm[aids, 0], 18.5)
            np.testing.assert_allclose(phys_env.model.actuator_biasprm[aids, 1], -18.5)
            np.testing.assert_allclose(phys_env.model.actuator_biasprm[aids, 2], -1.35)
            np.testing.assert_allclose(phys_env.model.dof_damping[dofs], 0.70)
            np.testing.assert_allclose(phys_env.model.dof_frictionloss[dofs], 0.18)
            np.testing.assert_allclose(
                phys_env.model.actuator_forcerange[aids], np.tile([-1.47, 1.47], (len(aids), 1))
            )
            phys_env.reset(seed=0)
            home_cmd = phys_env._cmd_target.copy()
            phys_env.step(np.ones(4, dtype=np.float32))
            # 1-tick action delay keeps step-0 ctrl target at home while _cmd_target advances.
            np.testing.assert_allclose(phys_env._step_ctrl_target, home_cmd)
            assert not np.allclose(phys_env._cmd_target, home_cmd)
            assert phys_env.peak_tracking_err_rad > 0.0
        finally:
            phys_env.close()

    ckpt3 = tmp_path / "ppo3.pt"
    ckpt6 = tmp_path / "ppo6.pt"
    _save_tiny_ppo_ckpt(ckpt3, ACTOR_OBS_DIM, OBS_LAYOUT_VERSION)
    _save_tiny_ppo_ckpt(ckpt6, 53, 4)

    for label, ckpt, ws_arg in (("3pin", ckpt3, None), ("6pin", ckpt6, str(ws6_path))):
        for mode in ("physical", "kinematic"):
            out_json = tmp_path / f"bench_{label}_{mode}.json"
            argv = [
                "--checkpoints", str(ckpt),
                "--dr-episodes", "1",
                "--nodr-episodes", "1",
                "--lag-taus", "0.05",
                "--lag-mode", mode,
                "--out-json", str(out_json),
            ]
            if ws_arg is not None:
                argv.extend(["--workspace-config", ws_arg])
            benchmark.main(argv)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            assert data["lag_mode"] == mode
            assert "0.05" in data["results"][0]["LagStress"]


def test_benchmark_v4_nodr_preset_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws6_path = Path(__file__).resolve().parents[1] / "configs" / "workspace_hard_6pin.yaml"
    ws6_cfg = load_config(ws6_path)
    ckpt6 = tmp_path / "ppo6.pt"
    _save_tiny_ppo_ckpt(ckpt6, 53, 4)

    recorded: list[tuple[bool, str | None, dict | None]] = []
    orig_reset = SO101BowlingEnv.reset

    def spy_reset(self, *, seed=None, options=None):
        out = orig_reset(self, seed=seed, options=options)
        recorded.append((self.dr_enabled, self._scene_preset, options))
        return out

    monkeypatch.setattr(SO101BowlingEnv, "reset", spy_reset)

    benchmark.run_benchmark(
        [str(ckpt6)],
        workspace_config=str(ws6_path),
        dr_episodes=1,
        nodr_episodes=5,
        seed=50000,
        lag_taus=[],
    )
    nodr_resets = [(p, opt) for dr_on, p, opt in recorded if not dr_on]
    assert len(nodr_resets) == 5
    expected = ws6_cfg.dr.scene_presets[:5]
    assert [p for p, _ in nodr_resets] == list(expected)
    assert [opt for _, opt in nodr_resets] == [{"preset": p} for p in expected]

    # Default 3-pin workspace (empty scene_presets) keeps NoDR completely unchanged.
    recorded.clear()
    ckpt3 = tmp_path / "ppo3.pt"
    _save_tiny_ppo_ckpt(ckpt3, ACTOR_OBS_DIM, OBS_LAYOUT_VERSION)
    benchmark.run_benchmark([str(ckpt3)], dr_episodes=1, nodr_episodes=2, seed=50000, lag_taus=[])
    nodr3 = [(p, opt) for dr_on, p, opt in recorded if not dr_on]
    assert nodr3 == [(None, None), (None, None)]


# --- PR: lean codebase + runner fixes -------------------------------------------------


def test_actor_history_wrapper_single_source_of_truth():
    import so101_bowling
    from so101_bowling import policy

    assert "ActorHistoryWrapper" in so101_bowling.__all__
    assert so101_bowling.ActorHistoryWrapper is policy.ActorHistoryWrapper
    assert train_ppo_history.ActorHistoryWrapper is policy.ActorHistoryWrapper
    assert benchmark.ActorHistoryWrapper is policy.ActorHistoryWrapper


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("scripts/train.py", "checkpoints/ppo.pt"),
        ("scripts/train_ppo_history.py", "checkpoints/ppo_hist.pt"),
        ("scripts/train_sac.py", "checkpoints/sac.pt"),
        ("scripts/train_td3.py", "checkpoints/td3.pt"),
    ],
)
def test_colab_resolve_out_arg_defaults_per_trainer(script: str, expected: str):
    assert colab_runner._resolve_out_arg(script, []) == expected
    assert colab_runner._resolve_out_arg(script, ["--total-steps", "8"]) == expected


@pytest.mark.parametrize("script", ["scripts/train.py", "scripts/train_sac.py", "scripts/train_td3.py"])
def test_colab_resolve_out_arg_overrides(tmp_path: Path, script: str):
    cfg_with_out = tmp_path / "with_out.yaml"
    cfg_with_out.write_text("out: runs/from_config.pt\ntotal_steps: 8\n", encoding="utf-8")
    cfg_without_out = tmp_path / "without_out.yaml"
    cfg_without_out.write_text("total_steps: 8\n", encoding="utf-8")
    default = colab_runner._resolve_out_arg(script, [])

    assert colab_runner._resolve_out_arg(script, ["--out", "runs/a.pt"]) == "runs/a.pt"
    assert colab_runner._resolve_out_arg(script, ["--out=runs/b.pt"]) == "runs/b.pt"
    assert colab_runner._resolve_out_arg(script, ["--config", str(cfg_with_out)]) == "runs/from_config.pt"
    assert colab_runner._resolve_out_arg(script, [f"--config={cfg_with_out}"]) == "runs/from_config.pt"
    assert colab_runner._resolve_out_arg(script, ["--config", str(cfg_with_out), "--out", "runs/c.pt"]) == "runs/c.pt"
    assert colab_runner._resolve_out_arg(script, ["--config", str(cfg_without_out)]) == default
    assert colab_runner._resolve_out_arg(script, ["--config", str(tmp_path / "missing.yaml")]) == default


def _save_actor_ckpt(
    path: Path,
    algo: str,
    *,
    obs_dim: int,
    act_dim: int = 4,
    history_len: int = 1,
    layout_version: int = OBS_LAYOUT_VERSION,
) -> None:
    from so101_bowling.algos import build_actor

    actor = build_actor(algo, obs_dim, act_dim, 8) if algo in ("sac", "td3") else Actor(obs_dim, act_dim, hidden=8)
    torch.save(
        {
            "algo": algo,
            "obs_layout_version": layout_version,
            "history_len": history_len,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "args": {"hidden": 8, "history_len": history_len},
            "actor_state_dict": actor.state_dict(),
            "obs_mean": torch.zeros(obs_dim, dtype=torch.float32),
            "obs_std": torch.ones(obs_dim, dtype=torch.float32),
        },
        path,
    )


@pytest.fixture(scope="module")
def bench_base_env():
    env = SO101BowlingEnv(dr=False)
    yield env
    env.close()


@pytest.mark.parametrize(
    ("algo", "history_len", "actor_cls_name"),
    [
        ("ppo", 1, "Actor"),
        ("ppo_history", 4, "Actor"),
        ("sac", 1, "SquashedActor"),
        ("td3", 1, "DeterministicActor"),
    ],
)
def test_benchmark_load_checkpoint_policy_via_load_any_actor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bench_base_env: SO101BowlingEnv,
    algo: str,
    history_len: int,
    actor_cls_name: str,
):
    obs_dim = ACTOR_OBS_DIM * history_len
    ckpt = tmp_path / f"{algo}.pt"
    _save_actor_ckpt(ckpt, algo, obs_dim=obs_dim, history_len=history_len)

    calls: list[tuple[Path, int | None]] = []

    def _spy(path, *, expected_layout_version=None):
        calls.append((Path(path), expected_layout_version))
        return load_any_actor(path, expected_layout_version=expected_layout_version)

    monkeypatch.setattr(benchmark, "load_any_actor", _spy)
    got_algo, got_hist, actor, mean, std = benchmark._load_checkpoint_policy(ckpt, bench_base_env)

    assert calls == [(ckpt, OBS_LAYOUT_VERSION)]
    assert (got_algo, got_hist) == (algo, history_len)
    assert type(actor).__name__ == actor_cls_name
    assert mean.dtype == std.dtype == np.float32
    assert mean.shape == std.shape == (obs_dim,)
    assert actor.act(np.zeros(obs_dim, dtype=np.float32), mean, std).shape == (4,)


@pytest.mark.parametrize("algo", ["ppo", "ppo_history", "sac", "td3"])
def test_benchmark_load_checkpoint_policy_rejects_mismatches(
    tmp_path: Path, bench_base_env: SO101BowlingEnv, algo: str
):
    history_len = 2 if algo == "ppo_history" else 1

    bad_obs = tmp_path / "bad_obs.pt"
    _save_actor_ckpt(bad_obs, algo, obs_dim=ACTOR_OBS_DIM * history_len + 1, history_len=history_len)
    with pytest.raises(ValueError, match="obs_mean/obs_std shape"):
        benchmark._load_checkpoint_policy(bad_obs, bench_base_env)

    bad_act = tmp_path / "bad_act.pt"
    _save_actor_ckpt(bad_act, algo, obs_dim=ACTOR_OBS_DIM * history_len, act_dim=3, history_len=history_len)
    with pytest.raises(ValueError, match=r"act_dim=3 != env 4"):
        benchmark._load_checkpoint_policy(bad_act, bench_base_env)

    bad_layout = tmp_path / "bad_layout.pt"
    _save_actor_ckpt(
        bad_layout, algo, obs_dim=ACTOR_OBS_DIM * history_len, history_len=history_len, layout_version=999
    )
    with pytest.raises(ValueError, match="obs_layout_version"):
        benchmark._load_checkpoint_policy(bad_layout, bench_base_env)


def test_benchmark_load_checkpoint_policy_rejects_history_len_obs_mismatch(
    tmp_path: Path, bench_base_env: SO101BowlingEnv
):
    # obs_dim matches a single frame but history_len=4 expects 4 stacked frames.
    ckpt = tmp_path / "hist_mismatch.pt"
    _save_actor_ckpt(ckpt, "ppo_history", obs_dim=ACTOR_OBS_DIM, history_len=4)
    with pytest.raises(ValueError, match="history_len=4"):
        benchmark._load_checkpoint_policy(ckpt, bench_base_env)


def test_so101_camera_mjcf_has_no_backlash_or_empty_equality():
    import xml.etree.ElementTree as ET

    import mujoco

    from so101_bowling.assets import build_scene_xml

    cfg = load_config()
    mjcf = Path(__file__).resolve().parents[1] / "assets" / "so101" / "so101_new_calib_camera.xml"
    assert cfg.robot.mjcf_path == "assets/so101/so101_new_calib_camera.xml"

    root = ET.parse(mjcf).getroot()
    assert [d for d in root.iter("default") if d.get("class") == "backlash"] == []
    assert root.find("equality") is None
    assert [e for e in root.iter() if e.get("class") == "backlash"] == []

    model = mujoco.MjModel.from_xml_string(build_scene_xml(cfg))
    assert model.neq == 0
    assert model.nu == 6
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()

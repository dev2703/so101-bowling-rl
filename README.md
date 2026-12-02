# so101-bowling-rl

A simple repo bridging gap between sim to real. 

The task is simple push a plastic bowling ball to knock 3-6 bowling pins. The repo is inspired by Ocbench evals on bowling task. And it extends on the basic Behavior cloning policies demonstrated by OCbecnch repo. The aim of this repo is to explore all the RL based algorithms PPO, SAC & a couple of others for training in sim and transferring to real world scenario

## Overview

- **Environment** (`src/so101_bowling/env.py`): state-based MuJoCo Gymnasium env (`SO101BowlingEnv`) for SO-101 3-pin tabletop bowling. 4-DOF continuous control with asymmetric `{"actor", "critic"}` observations (`ACTOR_OBS_DIM=37` real-robot-observable, `CRITIC_OBS_DIM=69` privileged incl. DR params) and optional domain randomization.
- **Scorer** (`scorer.py`): `DeliveryScorer` tracks the delivery phase (`APPROACH → PUSHING → RELEASED / INVALID`), shaping/contact rewards, and termination reasons.
- **Config** (`config.py`, `configs/`): `workspace.yaml` (scene, reward, DR), `ppo.yaml` (training), `so101_calibration.yaml` (servo calibration + sim↔hardware unit conversion).
- **PPO** (`policy.py`, `scripts/train.py`, `scripts/eval.py`): self-contained PyTorch actor-critic with a privileged critic and running obs normalization.
- **Hardware bridge** (`scripts/run_real.py`): safety-guarded LeRobot SO-101 bridge with `shadow`, `replay` and `tandem` modes, dry-run by default.

## Setup

```bash
uv sync --extra dev
# Optional: for live SO-101 hardware (LeRobot + Feetech)
uv sync --extra dev --extra hardware
```

## Testing

```bash
uv run pytest -m "not hardware"
```

On headless Linux (CI / Colab), set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU).

## Training & Evaluation

```bash
# Train PPO; every PPOConfig field is also a CLI flag that overrides the YAML
uv run python scripts/train.py --config configs/ppo.yaml --out checkpoints/ppo.pt
uv run python scripts/train.py --config configs/ppo.yaml --no-dr --num-envs 4

# Resume from a checkpoint
uv run python scripts/train.py --config configs/ppo.yaml --resume checkpoints/ppo_latest.pt

# Evaluate a checkpoint (deterministic by default; --stochastic samples actions)
uv run python scripts/eval.py --checkpoint checkpoints/ppo_best.pt --episodes 20

# Random-policy baseline, or watch in the viewer (use mjpython on macOS)
uv run python scripts/eval.py --random --episodes 10 --seed 0
uv run python scripts/eval.py --checkpoint checkpoints/ppo_best.pt --gui
```

Checkpoints are tied to `OBS_LAYOUT_VERSION`; checkpoints from an older observation layout will not load.

## Real-Robot Bridge

All modes run against a simulated dry-run arm unless `--live` is passed. Telemetry is saved as `.npz` under `--out-dir` (default `runs/real`).

```bash
# 1. Shadow: small ±0.15 rad steps per joint, compared against sim (confirm joint signs here)
uv run python scripts/run_real.py shadow
uv run python scripts/run_real.py shadow --live --port /dev/tty.usbmodemXXXX

# 2. Replay: roll out a dr=False policy in sim, then replay it open-loop on the arm
uv run python scripts/run_real.py replay --checkpoint checkpoints/ppo_best.pt \
  --live --port /dev/tty.usbmodemXXXX --joint-signs 1,1,1,1,1

# 3. Tandem: closed-loop policy in a sim twin kept in sync with the real arm
uv run python scripts/run_real.py tandem --checkpoint checkpoints/ppo_best.pt \
  --live --port /dev/tty.usbmodemXXXX --joint-signs 1,1,1,1,1
```

`--joint-signs` (5 comma-separated ±1 values) is required for live `replay`/`tandem`; determine them in `shadow` first. `--robot-id` selects the LeRobot calibration (default `aligned_follower`).

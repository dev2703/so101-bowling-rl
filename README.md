# so101-bowling-rl

A simple repo bridging gap between sim to real. 

The task is simple push a plastic bowling ball to knock 3-6 bowling pins. The repo is inspired by Ocbench evals on bowling task. And it extends on the basic Behavior cloning policies demonstrated by OCbecnch repo. The aim of this repo is to explore all the RL based algorithms PPO, SAC & a couple of others for training in sim and transferring to real world scenario

## Overview

- **Environment** (`src/so101_bowling/env.py`): state-based MuJoCo Gymnasium env (`SO101BowlingEnv`) for SO-101 tabletop bowling (`3` pins in legacy `v3` `37D/69D` layout or `1–6` pins + obstacle + hard DR in `v4` layout) with asymmetric `{"actor", "critic"}` observations.
- **Scorer** (`src/so101_bowling/scorer.py`): `DeliveryScorer` tracks the delivery phase (`APPROACH -> PUSHING -> RELEASED / INVALID`), shaping/contact rewards, and termination reasons.
- **Config** (`src/so101_bowling/config.py`, `configs/`): `workspace.yaml` (nominal/DR 3-pin v3), `workspace_hard_3pin.yaml` (hard STS3215 drivetrain/perception DR in v3 layout), `workspace_hard_6pin.yaml` (1–6 pin presets + lane obstacle + hard DR in v4 layout), `ppo.yaml`, `ppo_history.yaml`, `sac.yaml`, `td3.yaml`, and `so101_calibration.yaml`.
- **RL Trainers** (`policy.py`, `algos.py`, `scripts/train*.py`, `scripts/eval.py`, `scripts/benchmark.py`): Asymmetric `PPO`, History-Stacked `PPO-History`, Asymmetric `SAC`, and Asymmetric `TD3` with running obs normalization and cross-method lag-stress benchmarking.
- **Hardware bridge** (`scripts/run_real.py`): safety-guarded LeRobot SO-101 bridge with `shadow`, `replay`, and `tandem` modes supporting `PPO`, `PPO-History`, `SAC`, and `TD3` checkpoints, dry-run by default.

## Setup

```bash
uv sync --extra dev
# Optional cmd for plugging in real So101
uv sync --extra dev --extra hardware
```

## Testing

```bash
uv run pytest -m "not hardware"
```

On headless Linux (CI / Colab), set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU).

## Training, Evaluation & Benchmarking

```bash
# Train any of the 4 asymmetric RL methods (CLI flags override YAML)
uv run python scripts/train.py --config configs/ppo.yaml --out checkpoints/ppo.pt
uv run python scripts/train_ppo_history.py --config configs/ppo_history.yaml --out checkpoints/ppo_hist.pt
uv run python scripts/train_sac.py --config configs/sac.yaml --out checkpoints/sac.pt
uv run python scripts/train_td3.py --config configs/td3.yaml --out checkpoints/td3.pt

# Use --workspace-config configs/workspace_hard_3pin.yaml (deployable v3) or workspace_hard_6pin.yaml (v4)
uv run python scripts/train.py --config configs/ppo.yaml --workspace-config configs/workspace_hard_3pin.yaml --out checkpoints/ppo_hard3.pt

# Evaluate any checkpoint (deterministic by default; use .venv/bin/mjpython on macOS for --gui)
uv run python scripts/eval.py --checkpoint checkpoints/ppo_best.pt --episodes 20
.venv/bin/mjpython scripts/eval.py --checkpoint checkpoints/ppo_best.pt --gui --episodes 3 --reset-delay 0.5

# Benchmark multiple checkpoints across nominal, DR, and servo lag stress
uv run python scripts/benchmark.py --checkpoints checkpoints/ppo_best.pt checkpoints/sac_best.pt
```

## Home / Ready Pose (Physical Setup)

All policies start every episode from the **Policy Home / Ready Pose** below (`configs/workspace.yaml` `robot.home_qpos`), measured from the base center (`x = 0, y = 0, z = 0` on the tabletop):

```text
Side view (+X forward toward pins, +Z up), cm from base center:

                     (o) wrist (+7.3, z=+21.6)
                    /   \   wrist_flex = +60.2 deg (+1.05 rad)
        forearm    /     \
        elbow     /       \   closed gripper = pusher paddle
        =+60.2d  /         \===[+] paddle tip (+20.5, 0.0, +12.6)
                /                |
  elbow       (o)__              v  (~7.5 cm behind ball)
  (-4.3,+14.7)     ‾‾--__  upper_arm: backward, ~15 deg above horizontal
                         ‾‾(o) lift pivot (+6.9,+11.7)
                           /                  ball (r=4.85cm)       pins
                 +-------(o) pan base (+3.9,+6.2)    _---_            _   _
                 |     base    |                   /     \          | | | |
             +---+-------------+---+               |  O  |          | | | |
             |===== C-clamp =======|               \     /          |_| |_|
                                                    '---'           | | | |
  ===========+=====================+====[====================]=======+=====+=====
             x=0cm                      mousepad (x=8..42cm) x=28cm  x=62..72cm
```

| Joint | `home_qpos` (rad) | Degrees / LeRobot | Physical Pose |
|---|---:|---:|---|
| `shoulder_pan` | `0.00` | `0.0 deg` | Facing straight downrange toward `(x=62cm, y=0)` |
| `shoulder_lift` | `-1.55` | `-88.8 deg` | Upper arm points backward `~15 deg` above horizontal from lift pivot `(+6.9, +11.7) cm` to elbow `(-4.3, +14.7) cm` (`(+3.9, +6.2) cm` is the pan joint base) |
| `elbow_flex` | `+1.05` | `+60.2 deg` | Forearm angled up & forward (`wrist` peak at `x=+7.3 cm, z=21.6 cm`) |
| `wrist_flex` | `+1.05` | `+60.2 deg` | Closed gripper angled down/forward (`paddle` tip at `x=+20.5 cm, z=12.6 cm`) |
| `wrist_roll` | `0.00` | `0.0 deg` | Gripper jaw flat/horizontal across lane |
| `gripper` | `-0.152` | `1.2% open` | Jaws pinched nearly shut to form a solid pusher paddle |

**Relationship to neutral folded rest & LeRobot `0 deg` calibration:**
- **LeRobot calibration `0 deg` L-pose** (`all joints = 0.0 rad`) extends the forearm horizontally at shoulder height (`x = +39.1 cm, z = +22.6 cm`). That is **not** the bowling start pose.
- **Unpowered neutral folded rest** (arm slumped down with motors off) drops the forearm/gripper onto the table (`z_min ~ 0.0 cm`), which trips the hardware bridge's initial `1.85 cm` floor guard (`z_floor = pad_thickness + 1.5 cm`).
- **Before running `scripts/run_real.py`**: support or lift the forearm/gripper at least `> 3 cm` clear of the tabletop near the tucked-back ready pose above (`shoulder_lift` leaned back, `gripper` closed & off the pad), and `Runner` will smoothly ramp at `0.5 rad/s` to the exact `home_qpos` before running.
- Ruler-check at ready pose: highest joint (wrist) `~21.6 cm`, paddle tip `~12.6 cm` above desk and `~7.5 cm` behind the bowling ball (`x = 28 cm`).

## Real-Robot

Dry runs (default, no hardware):

```bash
uv run python scripts/run_real.py shadow
# Tandem against a lagging, sagging fake arm; --gui is best for inspecting a rollout here
.venv/bin/mjpython scripts/run_real.py tandem --checkpoint checkpoints/colab_wave2/ppo_hist_1m5_hard3_best.pt \
  --fake-dead-ticks 1 --fake-tau-s 0.085 --fake-elbow-sag 0.046 --gui --hold-gui-s 5
```

Live run order:

```bash
# 1. Shadow: small +-0.15 rad steps per joint vs sim (confirm gains, elbow sag, and joint signs)
uv run python scripts/run_real.py shadow --live --port /dev/tty.usbmodemXXXX --servo-p 32

# 2. Replay: open-loop dr=False rollout; place the ball within +-1 cm of (28, 0) cm, or measure it and pass --ball-xy
#    Optional smoothing / lag compensation: --interp-substeps 5 --lead-s 0.06
uv run python scripts/run_real.py replay --checkpoint checkpoints/colab_wave2/ppo_hist_1m5_hard3_best.pt \
  --live --port /dev/tty.usbmodemXXXX --joint-signs 1,1,1,1,1 --servo-p 32

# 3. Tandem: closed-loop policy in a sim twin synced with the real arm (headless preferred when live)
uv run python scripts/run_real.py tandem --checkpoint checkpoints/colab_wave2/ppo_hist_1m5_hard3_best.pt \
  --live --port /dev/tty.usbmodemXXXX --joint-signs 1,1,1,1,1 --servo-p 32
```

**The policy never sees the real ball or pins.** `tandem` closes the loop on the arm joints only; ball and pins are simulated, so `sim_legal_strike` / `sim_credited_pins` in the saved `.npz` are twin results, not real ones. Write down the real pin count yourself. `--ball-xy X,Y` (metres from the base centre, e.g. `0.30,-0.02`) puts the simulated ball where you measured the real one; positions outside the trained spawn range are rejected.

`--joint-signs` (5 comma-separated +-1 values) is required for live `replay`/`tandem`; determine them in `shadow` first. `--robot-id` selects the LeRobot calibration (default `aligned_follower`).

Optional flags:

- All modes: `--max-tracking-err` (default `0.60` rad for live STS3215 lag), `--servo-p` (default `16`, range `1..64`), `--workspace-config`, `--max-ticks`, and the dry-run arm model `--fake-tau-s`, `--fake-dead-ticks`, `--fake-elbow-sag` (rad shortfall when the elbow lifts).
- `replay`: `--interp-substeps` (commands per 50 ms policy step), `--lead-s` (velocity lead), `--elbow-ff` (rad, positive lifts the elbow). Every compensated waypoint is guard-checked before motion.
- `tandem`: `--episodes`, `--reset-delay`, `--gui`, `--hold-gui-s`.

Each run saves a `.npz` under `runs/real/` including `dwell_ms` (servo time between command and read), `ramp_*` telemetry, and `fault_reason` / `fault_traceback`.

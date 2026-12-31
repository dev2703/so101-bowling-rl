"""Workspace and joint-calibration configuration for SO-101 bowling."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

T = TypeVar("T")

ALL_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ACTIVE_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
)
HELD_JOINTS: tuple[str, ...] = ("wrist_roll", "gripper")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_WORKSPACE_YAML = _REPO_ROOT / "configs" / "workspace.yaml"
_DEFAULT_CALIBRATION_YAML = _REPO_ROOT / "configs" / "so101_calibration.yaml"


@dataclass(frozen=True)
class RobotConfig:
    mjcf_path: str = "assets/so101/so101_new_calib_camera.xml"
    base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    home_qpos: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 0.0,
            "shoulder_lift": -1.55,
            "elbow_flex": 1.05,
            "wrist_flex": 1.05,
            "wrist_roll": 0.0,
            "gripper": -0.17453297762778586,
        }
    )
    plastic_rgba: tuple[float, float, float, float] = (0.93, 0.92, 0.89, 1.0)
    servo_rgba: tuple[float, float, float, float] = (0.10, 0.10, 0.10, 1.0)
    control_hz: float = 20.0
    physics_dt: float = 0.002
    max_action_rad: float = 0.15
    action_ema_alpha: float = 0.5


@dataclass(frozen=True)
class BallConfig:
    radius: float = 0.0485
    mass: float = 0.065
    spawn_pos: tuple[float, float] = (0.28, 0.0)
    rgba: tuple[float, float, float, float] = (0.08, 0.34, 0.86, 1.0)


@dataclass(frozen=True)
class PinConfig:
    height: float = 0.1778
    belly_radius: float = 0.03435
    neck_radius: float = 0.01615
    base_radius: float = 0.0255
    foot_radius: float = 0.015
    mass: float = 0.022
    positions: tuple[tuple[float, float], ...] = (
        (0.62, 0.0),
        (0.724, -0.060),
        (0.724, 0.060),
    )
    body_rgba: tuple[float, float, float, float] = (0.96, 0.94, 0.88, 1.0)
    stripe_rgba: tuple[float, float, float, float] = (0.82, 0.12, 0.12, 1.0)
    mesh_dir: str = "assets/bowling"
    # Number of pin bodies built into the scene (1-6). Slots beyond the active pins are parked off-table.
    max_pins: int = 3


@dataclass(frozen=True)
class TableConfig:
    desk_x_range: tuple[float, float] = (-0.15, 0.80)
    desk_y_range: tuple[float, float] = (-0.35, 0.35)
    desk_thickness: float = 0.03
    desk_rgba: tuple[float, float, float, float] = (0.80, 0.73, 0.62, 1.0)
    pad_x_range: tuple[float, float] = (0.08, 0.42)
    pad_y_range: tuple[float, float] = (-0.18, 0.18)
    pad_thickness: float = 0.0035
    pad_rgba: tuple[float, float, float, float] = (0.16, 0.17, 0.19, 1.0)
    pad_ramp_length: float = 0.015
    pad_friction: tuple[float, float, float, float, float] = (0.50, 0.50, 0.005, 0.0025, 0.0025)
    desk_friction: tuple[float, float, float, float, float] = (0.28, 0.28, 0.003, 0.0008, 0.0008)
    pin_desk_friction: tuple[float, float, float] = (0.45, 0.005, 0.0005)


@dataclass(frozen=True)
class CameraConfig:
    wrist_pos: tuple[float, float, float] = (0.045, 0.0, -0.028)
    wrist_xyaxes: tuple[float, float, float, float, float, float] = (0.0, -1.0, 0.0, 0.990, 0.0, -0.140)
    wrist_fovy: float = 72.0
    tripod_pos: tuple[float, float, float] = (0.36, -0.58, 0.44)
    tripod_target: tuple[float, float, float] = (0.38, 0.0, 0.06)
    tripod_fovy: float = 48.0
    overview_pos: tuple[float, float, float] = (0.32, 0.0, 0.95)
    overview_target: tuple[float, float, float] = (0.35, 0.0, 0.05)
    overview_fovy: float = 55.0


@dataclass(frozen=True)
class DeliveryConfig:
    max_steps: int = 80
    staging_clearance_m: float = 0.055
    foul_line_x: float = 0.44
    release_line_x: float = 0.44
    min_push_disp_m: float = 0.025
    min_launch_speed_mps: float = 0.25
    target_launch_speed_mps: float = 0.95
    aim_sigma_rad: float = 0.14
    sep_dist_m: float = 0.015
    sep_duration_s: float = 0.025
    wobble_tilt_deg: float = 12.0
    full_fall_tilt_deg: float = 46.0
    wobble_duration_s: float = 0.02
    off_table_z_m: float = -0.05
    quiet_vel_mps: float = 0.02
    quiet_dwell_s: float = 0.25
    max_coast_s: float = 2.5


@dataclass(frozen=True)
class RewardConfig:
    gamma: float = 0.99
    w_stage_phi: float = 1.0
    w_push_phi: float = 1.5
    r_first_contact: float = 1.0
    w_contact_speed: float = 1.0
    w_launch_angle: float = 1.0
    w_ball_approach: float = 1.5
    ball_approach_sigma_m: float = 0.08
    w_partial_tilt: float = 1.0
    w_step_penalty: float = 0.01
    w_action_jerk: float = 0.005
    r_pin_credit: float = 5.0
    r_strike_bonus: float = 5.0
    r_illegal_penalty: float = -2.0
    r_soft_fault_penalty: float = -0.5
    r_timeout_penalty: float = -0.5
    # Score approach/aim against the nearest active pin; scale per-pin credit to a 3-pin return budget.
    use_nearest_pin_approach: bool = False
    normalize_pin_reward: bool = False
    # Per-step penalty on the servo target-vs-position error norm (0 disables).
    w_tracking_err: float = 0.0


@dataclass(frozen=True)
class DRConfig:
    """Per-episode physics and servo domain randomization ranges, plus joint-position reading noise."""

    enabled: bool = True
    ball_spawn_dx: float = 0.03
    ball_spawn_dy: float = 0.05
    ball_mass_range: tuple[float, float] = (0.030, 0.120)
    pin_mass_range: tuple[float, float] = (0.012, 0.038)
    rack_shift_x: float = 0.04
    rack_shift_y: float = 0.08
    pin_pos_jitter: float = 0.008
    pin_init_tilt_deg: float = 3.0
    pad_roll_friction_scale: tuple[float, float] = (0.6, 1.8)
    desk_roll_friction_scale: tuple[float, float] = (0.6, 1.8)
    slide_friction_scale: tuple[float, float] = (0.7, 1.4)
    action_delay_steps_range: tuple[int, int] = (0, 2)
    joint_kp_scale: tuple[float, float] = (0.7, 1.3)
    joint_damping_scale: tuple[float, float] = (0.7, 1.4)
    joint_qpos_noise_std: float = 0.005

    # --- SO-101 servo / drivetrain physics (all defaults are no-ops) ---
    joint_frictionloss_scale: tuple[float, float] = (1.0, 1.0)
    joint_armature_scale: tuple[float, float] = (1.0, 1.0)
    joint_forcerange_scale: tuple[float, float] = (1.0, 1.0)
    # Extra scale on the actuator velocity gain (biasprm[2]), on top of joint_damping_scale.
    joint_kv_scale: tuple[float, float] = (1.0, 1.0)
    # First-order lag time constant of the servo target, sampled per episode (0 disables).
    servo_tau_range_s: tuple[float, float] = (0.0, 0.0)
    # Per-step goal clamp relative to the present position, like lerobot max_relative_target (0 disables).
    max_relative_target_rad: float = 0.0
    joint_qpos_bias_std: float = 0.0
    joint_backlash_rad: float = 0.0
    # Per-joint gear lash sampled per episode (overrides joint_backlash_rad when hi > 0).
    joint_backlash_range_rad: tuple[float, float] = (0.0, 0.0)
    # Elbow droop under load: lifting targets stall by this much (sampled per episode).
    elbow_sag_range_rad: tuple[float, float] = (0.0, 0.0)
    # Quantize actor joint readings to 2*pi/4095 rad encoder steps.
    encoder_quantize: bool = False
    contact_solref_damping_scale: tuple[float, float] = (1.0, 1.0)

    # --- Scene variety and edge cases (all defaults are no-ops) ---
    use_pin_mask: bool = False
    table_tilt_deg: float = 0.0
    ball_radius_scale: tuple[float, float] = (1.0, 1.0)
    ball_init_vel_std: float = 0.0
    ball_spawn_edge_prob: float = 0.0
    scene_presets: tuple[str, ...] = ()
    # Randomized start arm pose: a START_POSE_PRESETS name per episode plus Gaussian joint noise.
    start_pose_presets: tuple[str, ...] = ()
    init_qpos_noise_std: float = 0.0
    obstacle_enabled: bool = False
    obstacle_prob: float = 0.0

    # --- Actor-only perception noise (the critic stays noiseless) ---
    obs_ball_pos_noise_std: float = 0.0
    obs_pin_pos_noise_std: float = 0.0
    obs_dropout_prob: float = 0.0
    obs_ball_delay_steps_range: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class WorkspaceConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    pin: PinConfig = field(default_factory=PinConfig)
    table: TableConfig = field(default_factory=TableConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    dr: DRConfig = field(default_factory=DRConfig)


def obs_layout_version(cfg: WorkspaceConfig) -> int:
    """3 for the legacy fixed 3-pin layout; 4 for the masked variable-pin + obstacle layout."""
    if cfg.pin.max_pins == 3 and not cfg.dr.obstacle_enabled and not cfg.dr.use_pin_mask:
        return 3
    return 4


@dataclass(frozen=True)
class JointCalibration:
    range_min: int
    range_max: int
    norm_mode: str
    mjcf_min: float
    mjcf_max: float
    drive_mode: int = 0
    homing_offset: int = 0


@dataclass(frozen=True)
class CalibrationMap:
    joints: dict[str, JointCalibration]
    safety_margin_rad: float = 0.02
    counts_per_rev: int = 4096


def _build_section(cls: type, raw: dict[str, Any] | None):
    if raw is None:  # a section header with no keys keeps all defaults
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{cls.__name__} section must be a YAML mapping")
    valid = {f.name for f in fields(cls)}
    unknown = sorted(map(str, set(raw) - valid))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {', '.join(unknown)}")
    kwargs = {}
    for k, v in raw.items():
        if isinstance(v, list):
            kwargs[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def _load_yaml_mapping(path: Path, kind: str, cls_name: str, valid_keys: set[str]) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{kind} not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{kind} must be a YAML mapping: {path}")
    unknown = sorted(map(str, set(raw) - valid_keys))
    if unknown:
        raise ValueError(f"Unknown {cls_name} keys in {path}: {', '.join(unknown)}")
    return raw


def _load_workspace_yaml(path: Path, parents: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read a workspace YAML, merging it key by key within each section over the files it ``extends``."""
    path = path.resolve()
    if path in parents:
        raise ValueError(f"Circular extends: {' -> '.join(p.name for p in (*parents, path))}")
    valid = {f.name for f in fields(WorkspaceConfig)} | {"extends"}
    raw = _load_yaml_mapping(path, "Workspace config", "WorkspaceConfig", valid)
    bases = raw.pop("extends", None) or []
    bases = [bases] if isinstance(bases, str) else bases
    layers = [_load_workspace_yaml(path.parent / base, (*parents, path)) for base in bases]
    merged: dict[str, Any] = {}
    for layer in (*layers, raw):
        for section, values in layer.items():
            if isinstance(values, dict):
                merged[section] = {**(merged.get(section) or {}), **values}
            elif values is not None or section not in merged:  # an empty section header overrides nothing
                merged[section] = values
    return merged


def load_config(path: str | Path | None = None) -> WorkspaceConfig:
    """Load WorkspaceConfig from YAML (following ``extends``), defaulting to configs/workspace.yaml."""
    raw = _load_workspace_yaml(Path(path) if path is not None else _DEFAULT_WORKSPACE_YAML)
    hints = get_type_hints(WorkspaceConfig)
    return WorkspaceConfig(**{name: _build_section(hints[name], raw.get(name, {})) for name in hints})


def load_calibration(yaml_path: str | Path | None = None) -> CalibrationMap:
    """Load joint calibration limits from configs/so101_calibration.yaml."""
    cal_path = Path(yaml_path) if yaml_path is not None else _DEFAULT_CALIBRATION_YAML
    if not cal_path.exists():
        raise FileNotFoundError(f"Calibration YAML not found: {cal_path}")
    raw = yaml.safe_load(cal_path.read_text()) or {}
    raw_joints: dict[str, dict[str, Any]] = raw.get("joints", {})
    joints = {
        name: JointCalibration(
            range_min=int(raw_joints[name]["range_min"]),
            range_max=int(raw_joints[name]["range_max"]),
            norm_mode=str(raw_joints[name]["norm_mode"]),
            mjcf_min=float(raw_joints[name]["mjcf_min"]),
            mjcf_max=float(raw_joints[name]["mjcf_max"]),
            drive_mode=int(raw_joints[name].get("drive_mode", 0)),
            homing_offset=int(raw_joints[name].get("homing_offset", 0)),
        )
        for name in ALL_JOINTS
    }
    return CalibrationMap(
        joints=joints,
        safety_margin_rad=float(raw.get("safety_margin_rad", 0.02)),
        counts_per_rev=int(raw.get("counts_per_rev", 4096)),
    )


def intersect_joint_limits(cal: CalibrationMap) -> dict[str, tuple[float, float]]:
    """Intersect hardware calibrated limits and MJCF joint limits with safety margin."""
    limits: dict[str, tuple[float, float]] = {}
    denom = float(cal.counts_per_rev - 1)
    margin = cal.safety_margin_rad
    for jname, jc in cal.joints.items():
        if jc.norm_mode == "degrees":
            mid = 0.5 * (jc.range_min + jc.range_max)
            hw_min_rad = math.radians((jc.range_min - mid) * 360.0 / denom)
            hw_max_rad = math.radians((jc.range_max - mid) * 360.0 / denom)
            lo = max(hw_min_rad, jc.mjcf_min) + margin
            hi = min(hw_max_rad, jc.mjcf_max) - margin
        elif jc.norm_mode == "range_0_100":
            lo = jc.mjcf_min + margin
            hi = jc.mjcf_max - margin
        else:
            raise ValueError(f"Unsupported norm_mode {jc.norm_mode!r} for {jname}")
        if lo >= hi:
            raise ValueError(f"Degenerate intersected limit for {jname}: [{lo}, {hi}]")
        limits[jname] = (lo, hi)
    return limits


def _validate_signs(signs: Mapping[str, float] | None) -> dict[str, float]:
    resolved = {name: 1.0 for name in ALL_JOINTS[:5]}
    if signs is None:
        return resolved
    for name, val in signs.items():
        if name == "gripper":
            raise ValueError("Gripper does not accept a sign override")
        if name not in resolved:
            raise ValueError(f"Unknown joint sign key: {name!r}")
        if isinstance(val, bool):
            raise ValueError(f"Sign for {name} must be +1 or -1, got {val!r}")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Sign for {name} must be +1 or -1, got {val!r}") from exc
        if fval not in (1.0, -1.0):
            raise ValueError(f"Sign for {name} must be +1 or -1, got {val!r}")
        resolved[name] = fval
    return resolved


def _require_finite_scalar(mapping: Mapping[str, float], key: str) -> float:
    raw = mapping[key]
    if isinstance(raw, bool):
        raise ValueError(f"Expected finite number for {key!r}, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Expected finite number for {key!r}, got {raw!r}")
    return val


def mjcf_to_hw(
    q: Mapping[str, float],
    cal: CalibrationMap,
    signs: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Convert MJCF joint radians (all 6 joints) to lerobot hardware units (.pos dict)."""
    resolved = _validate_signs(signs)
    out: dict[str, float] = {}
    for name in ALL_JOINTS:
        val = _require_finite_scalar(q, name)
        jc = cal.joints[name]
        if jc.norm_mode == "degrees":
            out[f"{name}.pos"] = resolved[name] * math.degrees(val)
        elif jc.norm_mode == "range_0_100":
            span = jc.mjcf_max - jc.mjcf_min
            if span <= 0.0:
                raise ValueError(f"Degenerate MJCF range for {name}: [{jc.mjcf_min}, {jc.mjcf_max}]")
            pct = 100.0 * (val - jc.mjcf_min) / span
            out[f"{name}.pos"] = max(0.0, min(100.0, pct))
        else:
            raise ValueError(f"Unsupported norm_mode {jc.norm_mode!r} for {name}")
    return out


def hw_to_mjcf(
    hw: Mapping[str, float],
    cal: CalibrationMap,
    signs: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Convert lerobot hardware observation dict (.pos keys) back to MJCF joint radians."""
    resolved = _validate_signs(signs)
    out: dict[str, float] = {}
    for name in ALL_JOINTS:
        val = _require_finite_scalar(hw, f"{name}.pos")
        jc = cal.joints[name]
        if jc.norm_mode == "degrees":
            out[name] = resolved[name] * math.radians(val)
        elif jc.norm_mode == "range_0_100":
            span = jc.mjcf_max - jc.mjcf_min
            if span <= 0.0:
                raise ValueError(f"Degenerate MJCF range for {name}: [{jc.mjcf_min}, {jc.mjcf_max}]")
            # Exact linear inverse of mjcf_to_hw on [0, 100].
            out[name] = jc.mjcf_min + (val / 100.0) * span
        else:
            raise ValueError(f"Unsupported norm_mode {jc.norm_mode!r} for {name}")
    return out


def _coerce_scalar(value: Any, typ: type) -> Any:
    if typ is bool:
        if isinstance(value, bool):
            return value
        raise TypeError(f"Expected bool, got {type(value).__name__}: {value!r}")
    if typ in (int, float, str):
        return typ(value)
    return value


def load_policy_config(
    cls: type[T],
    yaml_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> T:
    """Load a policy config dataclass: defaults -> YAML file -> CLI overrides."""
    hints = get_type_hints(cls)
    valid = {f.name for f in fields(cls)}
    merged: dict[str, Any] = {}

    if yaml_path is not None:
        merged.update(_load_yaml_mapping(Path(yaml_path), "Policy config", cls.__name__, valid))

    if overrides:
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} override keys: {', '.join(unknown)}")
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v

    coerced = {k: _coerce_scalar(v, hints[k]) for k, v in merged.items()}
    return cls(**coerced)


def parse_policy_cli(
    cls: type[T],
    argv: list[str] | None = None,
    *,
    description: str = "",
) -> T:
    """Parse --config <yaml> plus auto-generated CLI flags for every dataclass field."""
    hints = get_type_hints(cls)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None, help="Path to policy YAML config.")

    for f in fields(cls):
        flag = f"--{f.name.replace('_', '-')}"
        typ = hints[f.name]
        help_text = f"(default: {f.default})"
        if typ is bool:
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None, help=help_text)
        elif typ in (int, float, str):
            parser.add_argument(flag, dest=f.name, type=typ, default=None, help=help_text)
        else:
            raise TypeError(f"Unsupported CLI field type for {cls.__name__}.{f.name}: {typ}")

    ns = parser.parse_args(argv)
    overrides = {f.name: getattr(ns, f.name) for f in fields(cls) if getattr(ns, f.name) is not None}
    return load_policy_config(cls, yaml_path=ns.config, overrides=overrides)

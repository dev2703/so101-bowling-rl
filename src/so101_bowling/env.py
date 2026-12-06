"""State-based MuJoCo Gymnasium environment for SO-101 tabletop bowling (1-6 pins).

Two observation layouts exist, chosen from the config alone (never from the DR flag):

* v3 (``max_pins == 3`` without pin mask or obstacle): the legacy fixed 37D actor / 69D critic layout.
* v4 (anything else): variable pin count with an active-pin mask and a lane obstacle, sized from ``P``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
import inspect
import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from so101_bowling.assets import (
    OBSTACLE_HALF_HEIGHT,
    PARK_Z,
    build_scene_xml,
    get_scene_entity_ids,
    pin_park_xy,
)
from so101_bowling.config import (
    ACTIVE_JOINTS,
    ALL_JOINTS,
    HELD_JOINTS,
    CalibrationMap,
    WorkspaceConfig,
    intersect_joint_limits,
    load_calibration,
    load_config,
    obs_layout_version,
)
from so101_bowling.scorer import (
    DeliveryPhase,
    DeliveryScorer,
    ScorerConfig,
    SubstepSnapshot,
)

# Legacy (v3) layout constants. Variable-pin (v4) dims come from actor_obs_dim()/critic_obs_dim().
OBS_LAYOUT_VERSION = 3
ACTOR_OBS_DIM = 37  # only what a real robot can supply
CRITIC_OBS_DIM = 69  # noiseless privileged state, including the sampled DR parameters

MAX_PINS = 6
ENCODER_STEP_RAD = 2.0 * math.pi / 4095.0
# Extra v4 critic DR parameters: frictionloss(4), armature(4), forcerange(4), kv(4), servo tau,
# contact solref damping, table tilt roll/pitch (rad), ball radius scale, joint bias(4), ball obs delay.
N_DR_EXTRA = 26
_NOM_DR_EXTRA = np.array([1.0] * 16 + [0.0, 1.0, 0.0, 0.0, 1.0] + [0.0] * 5)

# Rack geometry: nominal absolute pin xy, frontmost first. Capped at max_pins by taking a prefix.
SCENE_PRESETS: dict[str, tuple[tuple[float, float], ...] | None] = {
    "triangle_3": ((0.62, 0.0), (0.724, -0.06), (0.724, 0.06)),
    "triangle_6": ((0.57, 0.0), (0.66, -0.05), (0.66, 0.05), (0.75, -0.10), (0.75, 0.0), (0.75, 0.10)),
    "diamond_4": ((0.58, 0.0), (0.66, -0.06), (0.66, 0.06), (0.74, 0.0)),
    "split_2": ((0.70, -0.12), (0.70, 0.12)),
    "split_4": ((0.66, -0.15), (0.66, 0.15), (0.74, -0.12), (0.74, 0.12)),
    "line_diagonal": ((0.56, -0.12), (0.62, -0.06), (0.68, 0.0), (0.74, 0.06)),
    "sparse_random": None,  # SPARSE_RANDOM_PINS pins sampled uniformly with rejection
    "single_spare": ((0.66, 0.10),),
    "wide_rack": ((0.60, -0.20), (0.60, 0.0), (0.60, 0.20), (0.72, -0.10), (0.72, 0.10)),
    "tight_cluster": (
        (0.60, 0.0), (0.672, -0.042), (0.672, 0.042), (0.744, -0.084), (0.744, 0.0), (0.744, 0.084),
    ),
}
SPARSE_RANDOM_PINS = 4
# Start-arm configurations as active-joint offsets (pan, lift, elbow, wrist) from home_qpos. All stay >= 0.02 m
# above the pad and within joint limits; ball clearance holds over the DR spawn range except the closest corner
# for elbow_sagged, so reset() re-checks floor and ball gaps and shrinks a pose toward home when needed.
START_POSE_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "nominal": (0.0, 0.0, 0.0, 0.0),
    "tucked_high": (0.0, -0.10, -0.15, -0.10),
    "pan_left": (0.20, 0.0, 0.0, 0.0),
    "pan_right": (-0.20, 0.0, 0.0, 0.0),
    "elbow_sagged": (0.0, 0.0, 0.10, 0.0),
    "retracted": (0.0, -0.15, 0.0, 0.0),
}
_ELBOW = ACTIVE_JOINTS.index("elbow_flex")
_START_CLEARANCE_Z = 0.02  # lowest arm point above the pad surface
_START_CLEARANCE_BALL = 0.01  # arm-to-ball surface gap
_TRACK_STALL_ERR, _TRACK_STALL_MOVE = 0.02, 0.002  # rad: stiction = commanded but not moving
_SPARSE_Y_MAX = 0.22
_OBSTACLE_R_RANGE = (0.015, 0.03)
_OBSTACLE_X_RANGE = (0.46, 0.57)
_OBSTACLE_ABS_Y_RANGE = (0.07, 0.16)
_BALL_INIT_SPEED_MAX = 0.03  # m/s; rolling drift before first touch stays a few mm (< 0.015 m foul)
_EDGE_DX = (0.035, 0.05)
_EDGE_DY = (0.08, 0.11)


def actor_obs_dim(n_pins: int, version: int) -> int:
    """Actor observation size for a layout version and pin-slot count."""
    return ACTOR_OBS_DIM if version == 3 else 35 + 3 * n_pins


def critic_obs_dim(n_pins: int, version: int) -> int:
    """Critic observation size for a layout version and pin-slot count."""
    # 21 robot/ball + 7P pins + 6 rack/obstacle + (6 + 2P) scorer + (13 + P) core DR + extra DR
    return CRITIC_OBS_DIM if version == 3 else 46 + 10 * n_pins + N_DR_EXTRA


def _is_finite_real(v: object) -> bool:
    return (
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v))
    )


def _is_int(v: object) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _check_pair(name: str, pair: object, *, min_lo: float = 0.0, strict: bool = True) -> None:
    ok = (
        isinstance(pair, tuple)
        and len(pair) == 2
        and all(_is_finite_real(v) for v in pair)
        and (float(pair[0]) > min_lo if strict else float(pair[0]) >= min_lo)
        and float(pair[0]) <= float(pair[1])
    )
    if not ok:
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be two finite numbers with lo {op} {min_lo} and lo <= hi, got {pair!r}")


def _check_scalar(name: str, v: object, *, lo: float = 0.0, hi: float = math.inf) -> None:
    if not (_is_finite_real(v) and lo <= float(v) <= hi):
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}], got {v!r}")


def _check_int_range(name: str, pair: object) -> None:
    if not (
        isinstance(pair, tuple)
        and len(pair) == 2
        and all(_is_int(v) for v in pair)
        and 0 <= pair[0] <= pair[1]
    ):
        raise ValueError(f"{name} must be ints with 0 <= lo <= hi, got {pair!r}")


def _min_pair_dist(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return math.inf
    diffs = xy[:, None, :] - xy[None, :, :]
    dists = np.hypot(diffs[..., 0], diffs[..., 1]) + np.eye(len(xy)) * 1e9
    return float(dists.min())


@dataclass
class _SceneLayout:
    """Per-episode scene placement, sampled before mj_setConst and applied after mj_resetData."""

    ball_xy: np.ndarray  # (2,) absolute spawn xy
    pin_xy: np.ndarray  # (P, 2) absolute xy of active pins (parked slots ignored)
    active: np.ndarray  # (P,) bool
    obstacle: np.ndarray  # (4,) [x, y, radius, active_flag]
    preset: str | None = None


class SO101BowlingEnv(gym.Env):
    """4-DOF continuous-control MuJoCo environment with float32 {"actor", "critic"} observations."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: WorkspaceConfig | None = None,
        cal: CalibrationMap | None = None,
        scorer_cfg: ScorerConfig | None = None,
        seed: int | None = None,
        dr: bool | None = None,
        on_coast_step: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else load_config()
        self.cal = cal if cal is not None else load_calibration()
        self.dr_enabled = self.cfg.dr.enabled if dr is None else dr
        self._initial_seed = seed
        self._on_coast_step = self._wrap_coast_cb(on_coast_step)
        self._needs_reset = True

        alpha = self.cfg.robot.action_ema_alpha
        if not (_is_finite_real(alpha) and 0.0 < float(alpha) <= 1.0):
            raise ValueError(f"action_ema_alpha must be a finite number in (0, 1], got {alpha!r}")
        self.action_ema_alpha = float(alpha)
        self._validate_config()

        self.model = mujoco.MjModel.from_xml_string(build_scene_xml(self.cfg))
        self.data = mujoco.MjData(self.model)
        self.ids = ids = get_scene_entity_ids(self.model)
        self.n_pins = n_pins = len(ids.pin_body_ids)
        self._v4 = self.obs_layout_version == 4

        limits = intersect_joint_limits(self.cal)
        self.q_min, self.q_max = np.asarray([limits[name] for name in ACTIVE_JOINTS]).T
        self.max_action_rad = self.cfg.robot.max_action_rad
        self._home = np.asarray([self.cfg.robot.home_qpos[name] for name in ALL_JOINTS])
        self._active_home = np.clip(self._home[: len(ACTIVE_JOINTS)], self.q_min, self.q_max)
        self._held_home = np.asarray([self.cfg.robot.home_qpos[name] for name in HELD_JOINTS])
        self._all_qpos_addrs = self.model.jnt_qposadr[ids.all_joint_ids]

        self._arm_geoms = np.array(sorted(ids.arm_geom_ids), dtype=np.intp)
        arm_aabb = self.model.geom_aabb[self._arm_geoms].reshape(-1, 2, 3)
        self._arm_aabb_c = arm_aabb[:, 0].copy()
        self._arm_aabb_h = arm_aabb[:, 1].copy()
        lift_body = int(self.model.jnt_bodyid[ids.all_joint_ids[1]])

        def _swings(body: int) -> bool:  # on or below the shoulder_lift link, so it can reach the pad
            while body > 0 and body != lift_body:
                body = int(self.model.body_parentid[body])
            return body == lift_body

        swing = [i for i, g in enumerate(self._arm_geoms) if _swings(int(self.model.geom_bodyid[g]))]
        self._swing_geoms = self._arm_geoms[swing]
        self._swing_aabb_c, self._swing_aabb_h = self._arm_aabb_c[swing], self._arm_aabb_h[swing]
        self._pusher_set = frozenset(ids.pusher_geom_ids)
        self._arm_set = frozenset(ids.arm_geom_ids)
        self._table_set = frozenset(ids.table_geom_ids)
        self._pin_geom_map = {g: pin for pin, geoms in enumerate(ids.pin_geom_ids) for g in geoms}
        self._pin_geom_arrays = [np.array(sorted(g), dtype=np.intp) for g in ids.pin_geom_ids]
        self._pin_qvel_addrs = tuple(int(a) for a in ids.pin_joint_qvel_addrs)
        self._obstacle_geom = -1 if ids.obstacle_geom_id is None else int(ids.obstacle_geom_id)
        self._empty_pin_pin = np.zeros((n_pins, n_pins), dtype=bool)
        self._empty_pin_pin.setflags(write=False)
        self._ft = np.zeros(6)

        geom_id = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self._pad_geoms = np.array([geom_id("mousepad"), geom_id("pad_ramp")], dtype=np.intp)
        self._desk_geoms = np.array(
            [geom_id(f"desk_{side}") for side in ("back", "front", "left", "right")], dtype=np.intp
        )
        self._contact_dr_geoms = np.array(
            sorted({ids.ball_geom_id} | set(self._pin_geom_map)), dtype=np.intp
        )
        m = self.model
        self._nom_body_mass = m.body_mass.copy()
        self._nom_body_inertia = m.body_inertia.copy()
        self._nom_pair_friction = m.pair_friction.copy()
        self._nom_geom_friction = m.geom_friction.copy()
        self._nom_actuator_gainprm = m.actuator_gainprm.copy()
        self._nom_actuator_biasprm = m.actuator_biasprm.copy()
        self._nom_dof_damping = m.dof_damping.copy()
        self._nom_dof_frictionloss = m.dof_frictionloss.copy()
        self._nom_dof_armature = m.dof_armature.copy()
        self._nom_actuator_forcerange = m.actuator_forcerange.copy()
        self._nom_gravity = m.opt.gravity.copy()
        self._nom_geom_size = m.geom_size.copy()
        self._nom_geom_rbound = m.geom_rbound.copy()
        self._nom_geom_aabb = m.geom_aabb.copy()
        self._nom_geom_solref = m.geom_solref.copy()
        self._nom_geom_contype = m.geom_contype.copy()
        self._nom_geom_conaffinity = m.geom_conaffinity.copy()
        self._nom_body_pos = m.body_pos.copy()

        # Core DR params: ball mass, P pin masses, 3 friction scales, 4 kp, 4 damping, action delay.
        self._i_fric = 1 + n_pins
        self._i_kp = 4 + n_pins
        self._i_damp = 8 + n_pins
        self._i_delay = 12 + n_pins
        self._nom_dr_params = np.concatenate(
            (self._nom_body_mass[[ids.ball_body_id, *ids.pin_body_ids]], np.ones(11), np.zeros(1))
        )
        self._dr_params = self._nom_dr_params.copy()
        self._dr_extra = _NOM_DR_EXTRA.copy()

        n_cfg = len(self.cfg.pin.positions)
        self._nominal_active = np.arange(n_pins) < n_cfg
        self._qpos0_ball_xy = m.qpos0[ids.ball_joint_qpos_addr : ids.ball_joint_qpos_addr + 2].copy()
        self._qpos0_pin_xy = np.array([m.qpos0[a : a + 2] for a in ids.pin_joint_qpos_addrs])
        self._ball_radius = float(self.cfg.ball.radius)
        self._min_pin_sep = (
            2.0 * self.cfg.pin.belly_radius
            + 2.0 * 0.068 * np.sin(np.radians(self.cfg.dr.pin_init_tilt_deg))
            + 0.003
        )
        self._rack_x_bounds = (
            float(self.cfg.delivery.foul_line_x) + 0.10,
            float(self.cfg.table.desk_x_range[1]) - 0.05,
        )
        self._rack_y_max = float(min(-self.cfg.table.desk_y_range[0], self.cfg.table.desk_y_range[1])) - 0.05
        self._validate_presets()

        self.substeps = round(1.0 / (self.cfg.robot.control_hz * self.cfg.robot.physics_dt))
        self._control_dt = self.substeps * self.cfg.robot.physics_dt
        self.delivery_timeout_s = self.cfg.delivery.max_steps * self._control_dt

        if scorer_cfg is None:
            valid = {f.name for f in fields(ScorerConfig)}
            merged = {
                k: v
                for k, v in (asdict(self.cfg.delivery) | asdict(self.cfg.reward)).items()
                if k in valid
            }
            scorer_cfg = ScorerConfig(
                **merged,
                sim_dt=self.cfg.robot.physics_dt,
                ball_radius=self.cfg.ball.radius,
                pin_belly_radius=self.cfg.pin.belly_radius,
                min_wobble_substeps=max(2, round(self.cfg.delivery.wobble_duration_s / self.cfg.robot.physics_dt)),
            )
        self.scorer = DeliveryScorer(replace(scorer_cfg, sim_dt=self.cfg.robot.physics_dt))
        self._nom_scorer_ball_radius = float(self.scorer.config.ball_radius)

        # Per-episode state that reset() overwrites; nominal values keep a fresh env self-consistent.
        self._pin_active = self._nominal_active.copy()
        self._scene_preset: str | None = None
        self._obstacle_obs = np.zeros(4)
        self._servo_alpha = 0.0
        self._qpos_bias = np.zeros(len(ACTIVE_JOINTS))
        self._ball_obs_delay = 0
        self._backlash_b = np.zeros(len(ACTIVE_JOINTS))
        self._elbow_sag = 0.0
        self._start_pose_name = "nominal"
        dr = self.cfg.dr
        self._has_servo_stage = (
            dr.max_relative_target_rad > 0.0
            or dr.joint_backlash_rad > 0.0
            or dr.joint_backlash_range_rad[1] > 0.0
            or dr.elbow_sag_range_rad[1] > 0.0
        )

        self.action_space = spaces.Box(-1.0, 1.0, shape=(len(ACTIVE_JOINTS),), dtype=np.float32)
        self.actor_obs_dim = actor_obs_dim(n_pins, self.obs_layout_version)
        self.critic_obs_dim = critic_obs_dim(n_pins, self.obs_layout_version)
        self.observation_space = spaces.Dict({
            "actor": spaces.Box(-np.inf, np.inf, shape=(self.actor_obs_dim,), dtype=np.float32),
            "critic": spaces.Box(-np.inf, np.inf, shape=(self.critic_obs_dim,), dtype=np.float32),
        })

    @staticmethod
    def _wrap_coast_cb(cb: Callable[..., None] | None) -> Callable[[float], None] | None:
        if cb is None:
            return None
        try:
            params = inspect.signature(cb).parameters.values()
            accepts_arg = any(
                p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
                for p in params
            )
        except (ValueError, TypeError):
            accepts_arg = True
        return cb if accepts_arg else (lambda _dt_s: cb())

    @property
    def obs_layout_version(self) -> int:
        return obs_layout_version(self.cfg)

    # ------------------------------------------------------------------ validation

    def _validate_config(self) -> None:
        dr, pin = self.cfg.dr, self.cfg.pin
        _check_int_range("action_delay_steps_range", dr.action_delay_steps_range)
        for name in ("joint_kp_scale", "joint_damping_scale"):
            _check_pair(name, getattr(dr, name))
        std = dr.joint_qpos_noise_std
        if not (_is_finite_real(std) and float(std) >= 0.0):
            raise ValueError(f"joint_qpos_noise_std must be a finite number >= 0, got {std!r}")

        max_pins = pin.max_pins
        if not (_is_int(max_pins) and 1 <= max_pins <= MAX_PINS):
            raise ValueError(f"max_pins must be an int in [1, {MAX_PINS}], got {max_pins!r}")
        positions = pin.positions
        if not (
            isinstance(positions, tuple)
            and 1 <= len(positions) <= max_pins
            and all(
                isinstance(p, tuple) and len(p) == 2 and all(_is_finite_real(v) for v in p) for p in positions
            )
        ):
            raise ValueError(
                f"pin positions must be 1..max_pins ({max_pins}) finite (x, y) pairs, got {positions!r}"
            )
        for name in ("use_pin_mask", "obstacle_enabled", "encoder_quantize"):
            if not isinstance(getattr(dr, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(dr, name)!r}")
        version = obs_layout_version(self.cfg)
        if version == 3 and len(positions) != 3:
            raise ValueError("pin positions must list exactly 3 pins in the v3 layout; set use_pin_mask for fewer")

        for name in (
            "joint_frictionloss_scale",
            "joint_armature_scale",
            "joint_forcerange_scale",
            "joint_kv_scale",
            "contact_solref_damping_scale",
            "ball_radius_scale",
        ):
            _check_pair(name, getattr(dr, name))
        lo, hi = dr.ball_radius_scale
        if not (0.5 <= lo and hi <= 1.5):
            raise ValueError(f"ball_radius_scale must lie within [0.5, 1.5], got {dr.ball_radius_scale!r}")
        _check_pair("servo_tau_range_s", dr.servo_tau_range_s, strict=False)
        _check_int_range("obs_ball_delay_steps_range", dr.obs_ball_delay_steps_range)
        for name in ("joint_backlash_range_rad", "elbow_sag_range_rad"):
            _check_pair(name, getattr(dr, name), strict=False)
        for name in (
            "max_relative_target_rad",
            "joint_qpos_bias_std",
            "joint_backlash_rad",
            "init_qpos_noise_std",
            "ball_init_vel_std",
            "obs_ball_pos_noise_std",
            "obs_pin_pos_noise_std",
        ):
            _check_scalar(name, getattr(dr, name))
        _check_scalar("table_tilt_deg", dr.table_tilt_deg, hi=5.0)
        for name in ("ball_spawn_edge_prob", "obstacle_prob", "obs_dropout_prob"):
            _check_scalar(name, getattr(dr, name), hi=1.0)
        if dr.obstacle_prob > 0.0 and not dr.obstacle_enabled:
            raise ValueError("obstacle_prob > 0 requires obstacle_enabled: true")
        poses = dr.start_pose_presets
        if not (isinstance(poses, tuple) and all(isinstance(p, str) for p in poses)):
            raise ValueError(f"start_pose_presets must be a tuple of pose names, got {poses!r}")
        if unknown_poses := sorted(set(poses) - set(START_POSE_PRESETS)):
            raise ValueError(
                f"Unknown start_pose_presets: {', '.join(unknown_poses)} (known: {', '.join(START_POSE_PRESETS)})"
            )
        rew = self.cfg.reward
        for name in ("use_nearest_pin_approach", "normalize_pin_reward"):
            if not isinstance(getattr(rew, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(rew, name)!r}")
        _check_scalar("w_tracking_err", rew.w_tracking_err)

        presets = dr.scene_presets
        if not (isinstance(presets, tuple) and all(isinstance(p, str) for p in presets)):
            raise ValueError(f"scene_presets must be a tuple of preset names, got {presets!r}")
        unknown = sorted(set(presets) - set(SCENE_PRESETS))
        if unknown:
            raise ValueError(f"Unknown scene_presets: {', '.join(unknown)} (known: {', '.join(SCENE_PRESETS)})")
        if version == 3:
            short = [p for p in presets if self._preset_count(p, max_pins) < max_pins]
            if short:
                raise ValueError(
                    f"scene_presets {short} deactivate pins, which the v3 layout cannot express; "
                    "set use_pin_mask: true"
                )

    @staticmethod
    def _preset_count(name: str, max_pins: int) -> int:
        geom = SCENE_PRESETS[name]
        n = SPARSE_RANDOM_PINS if geom is None else len(geom)
        return min(n, max_pins)

    def _validate_presets(self) -> None:
        """Every preset's unshifted, unjittered layout must fit the desk and keep pins apart."""
        (x_lo, x_hi), y_hi = self._rack_x_bounds, self._rack_y_max
        for name in self.cfg.dr.scene_presets:
            geom = SCENE_PRESETS[name]
            if geom is None:
                continue
            xy = np.asarray(geom[: self.n_pins], dtype=float)
            fits = (xy[:, 0] >= x_lo - 1e-9).all() and (xy[:, 0] <= x_hi + 1e-9).all()
            fits = fits and (np.abs(xy[:, 1]) <= y_hi + 1e-9).all()
            if not fits or _min_pair_dist(xy) < self._min_pin_sep:
                raise ValueError(
                    f"scene preset {name!r} does not fit this desk/pin geometry "
                    f"(x in [{x_lo:.3f}, {x_hi:.3f}], |y| <= {y_hi:.3f}, min_sep {self._min_pin_sep:.4f})"
                )

    # ------------------------------------------------------------------ reset

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        options = options if isinstance(options, dict) else {}
        preset, start_pose = options.get("preset"), options.get("start_pose")
        if preset is not None:
            self._check_preset(preset)
        if start_pose is not None and start_pose not in START_POSE_PRESETS:
            raise ValueError(f"Unknown start pose {start_pose!r} (known: {', '.join(START_POSE_PRESETS)})")
        super().reset(seed=self._initial_seed if seed is None else seed)
        self._initial_seed = None
        self._restore_nominal_model()
        if self.dr_enabled:
            self._randomize_model()
            layout = self._sample_layout(preset)
        else:
            layout = self._nominal_layout(preset=preset)
        self._apply_layout_to_model(layout)
        # mj_setConst overwrites data.qpos, so it must run before the state is initialized.
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._all_qpos_addrs] = self._home
        self._hold(self._active_home)
        self._apply_layout_to_state(layout)
        start_q = self._choose_start_pose(start_pose)
        if start_q is not self._active_home:
            self.data.qpos[self.ids.active_qpos_addrs] = start_q
            self._hold(start_q)
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=20)
        if self.dr_enabled:
            self._tilt_pins()
        self._park_inactive_pins()
        if self.dr_enabled and self.cfg.dr.ball_init_vel_std > 0.0:
            self._kick_ball()
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._last_snapshot = snap = self._snapshot()
        self.scorer.reset(
            snap.ball_pos,
            snap.pin_positions,
            snap.pin_up_vectors,
            paddle_init_pos=snap.paddle_pos,
            pin_active_mask=self._pin_active if self._v4 else None,
        )
        self._head_idx = self.scorer.head_pin_index
        self._step_count = 0
        self._cmd_target = start_q.copy()
        self._smooth_action = np.zeros(len(ACTIVE_JOINTS), dtype=np.float64)
        self._prev_delta = np.zeros(len(ACTIVE_JOINTS), dtype=np.float64)
        lo, hi = self.cfg.dr.action_delay_steps_range
        self._action_delay = int(self.np_random.integers(lo, hi + 1)) if self.dr_enabled else 0
        self._dr_params[self._i_delay] = float(self._action_delay)
        self._target_queue = deque(self._cmd_target.copy() for _ in range(self._action_delay))
        self._sample_episode_sensing()
        self._backlash_out = self._cmd_target.copy()
        self._lag_ctrl = self._cmd_target.copy()
        self._reset_hw_metrics()
        self._needs_reset = False
        q_actor = self._read_actor_qpos()
        self._prev_q_obs = q_actor.copy()
        qd_actor = np.zeros(len(ACTIVE_JOINTS), dtype=np.float64)
        self._ball_hist: deque[np.ndarray] = deque(maxlen=self._ball_obs_delay + 1)
        self._dropped_last = False
        self._perceive(snap, fresh=True)
        self._init_ball_xy = self._perc_ball[:2].copy()
        self._prev_ball_pos = self._perc_ball.copy()
        self._last_ball_vel_actor = np.zeros(3, dtype=np.float64)
        return self._observation(q_actor, qd_actor), {}

    def _check_preset(self, preset: str) -> None:
        if preset not in SCENE_PRESETS:
            raise ValueError(f"Unknown scene preset {preset!r} (known: {', '.join(SCENE_PRESETS)})")
        if not self._v4 and self._preset_count(preset, self.n_pins) < self.n_pins:
            raise ValueError(f"Scene preset {preset!r} deactivates pins, which requires the v4 layout")

    def _choose_start_pose(self, option: str | None) -> np.ndarray:
        """Active-joint start configuration; ``self._active_home`` itself when it is the plain home pose.

        An explicit ``option`` replaces the random preset pick. Noise is added only under DR; a pose that would
        touch the pad or ball (e.g. a close ball spawn) is shrunk toward home rather than rejected.
        """
        dr, rng = self.cfg.dr, self.np_random
        name = option
        if name is None and self.dr_enabled and dr.start_pose_presets:
            name = dr.start_pose_presets[int(rng.integers(len(dr.start_pose_presets)))]
        name = name or "nominal"
        offset = np.asarray(START_POSE_PRESETS[name])
        if self.dr_enabled and dr.init_qpos_noise_std > 0.0:
            offset = offset + rng.normal(0.0, dr.init_qpos_noise_std, size=len(ACTIVE_JOINTS))
        self._start_pose_name = name
        goal = np.clip(self._active_home + offset, self.q_min, self.q_max)
        if np.array_equal(goal, self._active_home):
            return self._active_home
        for frac in (1.0, 0.5):
            q = self._active_home + frac * (goal - self._active_home)
            if self._start_pose_clear(q):
                return q
        self._start_pose_name = "nominal"
        return self._active_home

    def _start_pose_clear(self, q: np.ndarray) -> bool:
        """True when the arm at ``q`` sits above the pad and clear of the (already placed) ball."""
        data, model, addrs = self.data, self.model, self.ids.active_qpos_addrs
        saved = data.qpos[addrs].copy()
        data.qpos[addrs] = q
        mujoco.mj_kinematics(model, data)
        zrow = data.geom_xmat[self._swing_geoms, 6:9]
        low = data.geom_xpos[self._swing_geoms, 2] + (zrow * self._swing_aabb_c).sum(1) - (
            np.abs(zrow) * self._swing_aabb_h
        ).sum(1)
        ball = self.ids.ball_geom_id
        gap = min(mujoco.mj_geomDistance(model, data, int(g), ball, 1.0, None) for g in self._arm_geoms)
        data.qpos[addrs] = saved
        floor_ok = low.min() >= float(self.cfg.table.pad_thickness) + _START_CLEARANCE_Z
        return bool(floor_ok and gap >= _START_CLEARANCE_BALL)

    def _restore_nominal_model(self) -> None:
        m = self.model
        m.body_mass[:] = self._nom_body_mass
        m.body_inertia[:] = self._nom_body_inertia
        m.pair_friction[:] = self._nom_pair_friction
        m.geom_friction[:] = self._nom_geom_friction
        m.actuator_gainprm[:] = self._nom_actuator_gainprm
        m.actuator_biasprm[:] = self._nom_actuator_biasprm
        m.dof_damping[:] = self._nom_dof_damping
        m.dof_frictionloss[:] = self._nom_dof_frictionloss
        m.dof_armature[:] = self._nom_dof_armature
        m.actuator_forcerange[:] = self._nom_actuator_forcerange
        m.opt.gravity[:] = self._nom_gravity
        m.geom_size[:] = self._nom_geom_size
        m.geom_rbound[:] = self._nom_geom_rbound
        m.geom_aabb[:] = self._nom_geom_aabb
        m.geom_solref[:] = self._nom_geom_solref
        m.geom_contype[:] = self._nom_geom_contype
        m.geom_conaffinity[:] = self._nom_geom_conaffinity
        m.body_pos[:] = self._nom_body_pos
        self._dr_params = self._nom_dr_params.copy()
        self._dr_extra = _NOM_DR_EXTRA.copy()
        self._ball_radius = float(self.cfg.ball.radius)
        self.scorer.config.ball_radius = self._nom_scorer_ball_radius
        self._servo_alpha = 0.0

    def _randomize_model(self) -> None:
        """Sample masses, friction, servo dynamics, contact softness, table tilt, and ball size."""
        model, dr, ids, rng = self.model, self.cfg.dr, self.ids, self.np_random
        P = self.n_pins
        mass_ranges = [dr.ball_mass_range] + [dr.pin_mass_range] * P
        for i, (bid, mass_range) in enumerate(zip((ids.ball_body_id, *ids.pin_body_ids), mass_ranges)):
            mass = self._dr_params[i] = float(rng.uniform(*mass_range))
            model.body_mass[bid] = mass
            model.body_inertia[bid] *= mass / self._nom_body_mass[bid]

        slide_s = float(rng.uniform(*dr.slide_friction_scale))
        pad_roll_s = float(rng.uniform(*dr.pad_roll_friction_scale))
        desk_roll_s = float(rng.uniform(*dr.desk_roll_friction_scale))
        self._dr_params[self._i_fric : self._i_fric + 3] = slide_s, pad_roll_s, desk_roll_s
        for pair_ids, roll_s in ((ids.pad_pair_ids, pad_roll_s), (ids.desk_pair_ids, desk_roll_s)):
            model.pair_friction[pair_ids, 0:2] *= slide_s
            model.pair_friction[pair_ids, 3:5] *= roll_s
        model.geom_friction[self._pad_geoms, 0] *= slide_s
        model.geom_friction[self._pad_geoms, 2] *= pad_roll_s
        model.geom_friction[self._desk_geoms, 0] *= slide_s
        model.geom_friction[self._desk_geoms, 2] *= desk_roll_s

        for i, (aid, dof) in enumerate(zip(ids.active_actuator_ids, ids.active_qvel_addrs)):
            kp_s = self._dr_params[self._i_kp + i] = float(rng.uniform(*dr.joint_kp_scale))
            damp_s = self._dr_params[self._i_damp + i] = float(rng.uniform(*dr.joint_damping_scale))
            model.actuator_gainprm[aid, 0] *= kp_s
            # Position bias must mirror the gain, or the servo settles away from its target.
            model.actuator_biasprm[aid, 1] *= kp_s
            model.actuator_biasprm[aid, 2] *= damp_s
            model.dof_damping[dof] *= damp_s

        # Everything below draws only when its knob is non-default, so default episodes keep the
        # legacy random stream bit-for-bit.
        aids, dofs = ids.active_actuator_ids, ids.active_qvel_addrs
        extra = self._dr_extra

        def joint_scales(k: int, pair: tuple[float, float]) -> np.ndarray | None:
            if tuple(pair) == (1.0, 1.0):
                return None
            scales = extra[4 * k : 4 * k + 4] = rng.uniform(pair[0], pair[1], size=len(aids))
            return scales

        if (s := joint_scales(0, dr.joint_frictionloss_scale)) is not None:
            model.dof_frictionloss[dofs] *= s
        if (s := joint_scales(1, dr.joint_armature_scale)) is not None:
            model.dof_armature[dofs] *= s
        if (s := joint_scales(2, dr.joint_forcerange_scale)) is not None:
            model.actuator_forcerange[aids] *= s[:, None]
        if (s := joint_scales(3, dr.joint_kv_scale)) is not None:
            # Velocity gain on top of joint_damping_scale (both multiply biasprm[2]).
            model.actuator_biasprm[aids, 2] *= s

        tau_lo, tau_hi = dr.servo_tau_range_s
        if tau_hi > 0.0:
            tau = float(rng.uniform(tau_lo, tau_hi))
            extra[16] = tau
            self._servo_alpha = 1.0 - math.exp(-self.cfg.robot.physics_dt / tau) if tau > 0.0 else 0.0

        if tuple(dr.contact_solref_damping_scale) != (1.0, 1.0):
            s = float(rng.uniform(*dr.contact_solref_damping_scale))
            model.geom_solref[self._contact_dr_geoms, 1] *= s
            extra[17] = s

        if dr.table_tilt_deg > 0.0:
            t = math.radians(dr.table_tilt_deg)
            roll, pitch = (float(v) for v in rng.uniform(-t, t, size=2))
            g = float(np.linalg.norm(self._nom_gravity))
            model.opt.gravity[:] = g * np.array(
                (-math.sin(pitch), math.cos(pitch) * math.sin(roll), -math.cos(pitch) * math.cos(roll))
            )
            extra[18:20] = roll, pitch

        if tuple(dr.ball_radius_scale) != (1.0, 1.0):
            s = float(rng.uniform(*dr.ball_radius_scale))
            r = self._ball_radius = float(self.cfg.ball.radius) * s
            g, b = ids.ball_geom_id, ids.ball_body_id
            model.geom_size[g, 0] = r
            model.geom_rbound[g] = r
            model.geom_aabb[g, 3:6] = r
            model.body_inertia[b] = (2.0 / 3.0) * model.body_mass[b] * r * r
            self.scorer.config.ball_radius = self._nom_scorer_ball_radius * s
            extra[20] = s

    # ------------------------------------------------------------------ scene layout

    def _nominal_layout(self, preset: str | None = None) -> _SceneLayout:
        if preset is None:
            return _SceneLayout(
                ball_xy=self._qpos0_ball_xy.copy(),
                pin_xy=self._qpos0_pin_xy.copy(),
                active=self._nominal_active.copy(),
                obstacle=np.zeros(4),
            )
        geom = SCENE_PRESETS[preset]
        base = (
            self._sample_sparse(min(SPARSE_RANDOM_PINS, self.n_pins))
            if geom is None
            else np.asarray(geom[: self.n_pins], dtype=float)
        )
        n = len(base)
        pin_xy = self._qpos0_pin_xy.copy()
        pin_xy[:n] = base
        return _SceneLayout(self._qpos0_ball_xy.copy(), pin_xy, np.arange(self.n_pins) < n, np.zeros(4), preset)

    def _sample_ball_xy(self) -> np.ndarray:
        dr, rng = self.cfg.dr, self.np_random
        dx = rng.uniform(-dr.ball_spawn_dx, dr.ball_spawn_dx)
        dy = rng.uniform(-dr.ball_spawn_dy, dr.ball_spawn_dy)
        if dr.ball_spawn_edge_prob > 0.0 and rng.random() < dr.ball_spawn_edge_prob:
            sx, sy = (1.0 if v else -1.0 for v in rng.random(2) < 0.5)
            dx = sx * rng.uniform(*_EDGE_DX)
            dy = sy * rng.uniform(*_EDGE_DY)
        ball_xy = self._qpos0_ball_xy + np.array((dx, dy))
        if dr.ball_spawn_edge_prob > 0.0:
            (px0, px1), (py0, py1) = self.cfg.table.pad_x_range, self.cfg.table.pad_y_range
            margin = self._ball_radius + 0.005
            ball_xy = np.clip(ball_xy, (px0 + margin, py0 + margin), (px1 - margin, py1 - margin))
        return ball_xy

    def _sample_layout(self, preset: str | None = None) -> _SceneLayout:
        dr, rng, P = self.cfg.dr, self.np_random, self.n_pins
        ball_xy = self._sample_ball_xy()
        if not self._v4 and not dr.scene_presets and preset is None:
            # Legacy v3 path: identical draws and arithmetic to the original environment.
            shift = (
                rng.uniform(-dr.rack_shift_x, dr.rack_shift_x),
                rng.uniform(-dr.rack_shift_y, dr.rack_shift_y),
            )
            base_xy = self._qpos0_pin_xy
            jitters = np.zeros_like(base_xy)
            for _ in range(64):
                cand = rng.uniform(-dr.pin_pos_jitter, dr.pin_pos_jitter, size=base_xy.shape)
                pos = base_xy + cand
                diffs = pos[:, None, :] - pos[None, :, :]
                dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1]) + np.eye(P)
                if np.all(dists >= self._min_pin_sep):
                    jitters = cand
                    break
            pin_xy = base_xy + (shift + jitters)
            layout = _SceneLayout(ball_xy, pin_xy, np.ones(P, dtype=bool), np.zeros(4))
        else:
            layout = self._sample_scene(ball_xy, preset)
        if dr.obstacle_enabled and self.ids.obstacle_body_id is not None and dr.obstacle_prob > 0.0:
            if rng.random() < dr.obstacle_prob:
                layout.obstacle = self._sample_obstacle(layout)
        return layout

    def _sample_scene(self, ball_xy: np.ndarray, preset: str | None = None) -> _SceneLayout:
        """Pick a rack (given or random preset, random subset, or configured), shift it to fit, jitter each pin."""
        dr, rng, P = self.cfg.dr, self.np_random, self.n_pins
        jitter_rack = True
        if preset is None and dr.scene_presets:
            preset = dr.scene_presets[int(rng.integers(len(dr.scene_presets)))]
        if preset is not None:
            geom = SCENE_PRESETS[preset]
            if geom is None:
                base = self._sample_sparse(min(SPARSE_RANDOM_PINS, P))
                jitter_rack = False
            else:
                base = np.asarray(geom[:P], dtype=float)
        else:
            cfg_xy = self._qpos0_pin_xy[self._nominal_active]
            if dr.use_pin_mask:
                n = int(rng.integers(1, len(cfg_xy) + 1))
                keep = np.sort(rng.choice(len(cfg_xy), size=n, replace=False))
                base = cfg_xy[keep]
            else:
                base = cfg_xy
        n = len(base)
        pos = base.copy()
        if jitter_rack:
            (x_lo, x_hi), y_hi = self._rack_x_bounds, self._rack_y_max
            shift = np.array((
                rng.uniform(-dr.rack_shift_x, dr.rack_shift_x),
                rng.uniform(-dr.rack_shift_y, dr.rack_shift_y),
            ))
            # Clamp the whole-rack shift (never single pins) so spacing is preserved.
            s_lo = np.array((x_lo - base[:, 0].min(), -y_hi - base[:, 1].min()))
            s_hi = np.array((x_hi - base[:, 0].max(), y_hi - base[:, 1].max()))
            shift = np.clip(shift, np.minimum(s_lo, 0.0), np.maximum(s_hi, 0.0))
            pos = base + shift
            for _ in range(64):
                cand = pos + rng.uniform(-dr.pin_pos_jitter, dr.pin_pos_jitter, size=pos.shape)
                cand[:, 0] = np.clip(cand[:, 0], min(x_lo, pos[:, 0].min()), max(x_hi, pos[:, 0].max()))
                cand[:, 1] = np.clip(cand[:, 1], min(-y_hi, pos[:, 1].min()), max(y_hi, pos[:, 1].max()))
                if _min_pair_dist(cand) >= self._min_pin_sep:
                    pos = cand
                    break
        pin_xy = self._qpos0_pin_xy.copy()
        pin_xy[:n] = pos
        active = np.arange(P) < n
        return _SceneLayout(ball_xy, pin_xy, active, np.zeros(4), preset)

    def _sample_sparse(self, n: int) -> np.ndarray:
        rng = self.np_random
        (x_lo, x_hi) = self._rack_x_bounds
        y_hi = min(_SPARSE_Y_MAX, self._rack_y_max)
        pts: list[np.ndarray] = []
        for _ in range(n):
            for _ in range(200):
                cand = np.array((rng.uniform(x_lo, x_hi), rng.uniform(-y_hi, y_hi)))
                if all(np.hypot(*(cand - p)) >= self._min_pin_sep for p in pts):
                    pts.append(cand)
                    break
            else:
                break
        if len(pts) < n:  # practically unreachable; fall back to a known-good rack
            return np.asarray(SCENE_PRESETS["triangle_6"][:n], dtype=float)
        pts.sort(key=lambda p: float(p[0]))
        return np.asarray(pts)

    def _sample_obstacle(self, layout: _SceneLayout) -> np.ndarray:
        """Low cylinder beside the lane, clear of the straight ball path and every active pin."""
        rng = self.np_random
        pins = layout.pin_xy[layout.active]
        a = layout.ball_xy
        b = pins.mean(axis=0)
        ab = b - a
        denom = float(ab @ ab) or 1.0
        for _ in range(32):
            r = float(rng.uniform(*_OBSTACLE_R_RANGE))
            x = float(rng.uniform(*_OBSTACLE_X_RANGE))
            y = float(rng.uniform(*_OBSTACLE_ABS_Y_RANGE)) * (1.0 if rng.random() < 0.5 else -1.0)
            c = np.array((x, y))
            t = float(np.clip((c - a) @ ab / denom, 0.0, 1.0))
            path_gap = float(np.hypot(*(c - (a + t * ab))))
            pin_gap = float(np.min(np.hypot(*(pins - c).T)))
            if path_gap >= self._ball_radius + r + 0.005 and pin_gap >= self.cfg.pin.belly_radius + r + 0.02:
                return np.array((x, y, r, 1.0))
        return np.zeros(4)

    def _apply_layout_to_model(self, layout: _SceneLayout) -> None:
        model = self.model
        self._pin_active = layout.active.copy()
        self._scene_preset = layout.preset
        for slot in np.flatnonzero(~layout.active):
            geoms = self._pin_geom_arrays[slot]
            model.geom_contype[geoms] = 0
            model.geom_conaffinity[geoms] = 0
        self._obstacle_obs = layout.obstacle.copy()
        if self.ids.obstacle_body_id is None:
            return
        bid, gid = self.ids.obstacle_body_id, self.ids.obstacle_geom_id
        if layout.obstacle[3] > 0.0:
            x, y, r, _ = layout.obstacle
            model.body_pos[bid] = (x, y, OBSTACLE_HALF_HEIGHT)
            model.geom_size[gid, 0] = r
            model.geom_rbound[gid] = math.hypot(r, OBSTACLE_HALF_HEIGHT)
            model.geom_aabb[gid, 3:6] = (r, r, OBSTACLE_HALF_HEIGHT)
        else:
            model.geom_contype[gid] = 0
            model.geom_conaffinity[gid] = 0

    def _apply_layout_to_state(self, layout: _SceneLayout) -> None:
        qpos, ids = self.data.qpos, self.ids
        ball = ids.ball_joint_qpos_addr
        qpos[ball : ball + 2] = layout.ball_xy
        if self._ball_radius != float(self.cfg.ball.radius):
            qpos[ball + 2] = float(self.cfg.table.pad_thickness) + self._ball_radius
        for slot, addr in enumerate(ids.pin_joint_qpos_addrs):
            if layout.active[slot]:
                qpos[addr : addr + 2] = layout.pin_xy[slot]
        self._park_inactive_pins()

    def _park_inactive_pins(self) -> None:
        """Hold inactive pin slots motionless far below the desk with gravity cancelled."""
        data, ids, model = self.data, self.ids, self.model
        for slot in np.flatnonzero(~self._pin_active):
            addr, dof, bid = ids.pin_joint_qpos_addrs[slot], ids.pin_joint_qvel_addrs[slot], ids.pin_body_ids[slot]
            data.qpos[addr : addr + 3] = (*pin_park_xy(int(slot)), PARK_Z)
            data.qpos[addr + 3 : addr + 7] = (1.0, 0.0, 0.0, 0.0)
            data.qvel[dof : dof + 6] = 0.0
            data.xfrc_applied[bid, :3] = -model.body_mass[bid] * model.opt.gravity
            data.xfrc_applied[bid, 3:] = 0.0

    def _tilt_pins(self) -> None:
        """Give each settled active pin a slight random lean, lifted so its foot clears the desk."""
        data, ids, rng = self.data, self.ids, self.np_random
        for slot, (addr, dof) in enumerate(zip(ids.pin_joint_qpos_addrs, ids.pin_joint_qvel_addrs)):
            if not self._pin_active[slot]:
                continue
            tilt = float(np.radians(rng.uniform(0.0, self.cfg.dr.pin_init_tilt_deg)))
            az = float(rng.uniform(0.0, 2.0 * np.pi))
            s = np.sin(0.5 * tilt)
            data.qpos[addr + 3 : addr + 7] = [np.cos(0.5 * tilt), -np.sin(az) * s, np.cos(az) * s, 0.0]
            data.qpos[addr + 2] += self.cfg.pin.foot_radius * np.sin(tilt)
            data.qvel[dof : dof + 6] = 0.0

    def _kick_ball(self) -> None:
        """Small rolling initial ball velocity, capped so pre-touch drift stays a few millimetres."""
        ids, data = self.ids, self.data
        v = self.np_random.normal(0.0, self.cfg.dr.ball_init_vel_std, size=2)
        speed = float(np.hypot(*v))
        if speed > _BALL_INIT_SPEED_MAX:
            v *= _BALL_INIT_SPEED_MAX / speed
        r = self._ball_radius
        dof = ids.ball_joint_qvel_addr
        omega_world = np.array((v[1] / r, -v[0] / r, 0.0))
        rot = data.xmat[ids.ball_body_id].reshape(3, 3)
        data.qvel[dof : dof + 2] = v
        data.qvel[dof + 3 : dof + 6] = rot.T @ omega_world

    def _sample_episode_sensing(self) -> None:
        """Per-episode joint reading bias and perceived-ball delay (drawn only when enabled)."""
        dr, rng = self.cfg.dr, self.np_random
        self._qpos_bias = np.zeros(len(ACTIVE_JOINTS))
        self._ball_obs_delay = 0
        self._backlash_b = np.zeros(len(ACTIVE_JOINTS))
        self._elbow_sag = 0.0
        if not self.dr_enabled:
            return
        if dr.joint_qpos_bias_std > 0.0:
            self._qpos_bias = rng.normal(0.0, dr.joint_qpos_bias_std, size=len(ACTIVE_JOINTS))
            self._dr_extra[21:25] = self._qpos_bias
        lo, hi = dr.obs_ball_delay_steps_range
        if hi > 0:
            self._ball_obs_delay = int(rng.integers(lo, hi + 1))
            self._dr_extra[25] = float(self._ball_obs_delay)
        # Drivetrain lash and elbow droop: per-joint range overrides the scalar backlash when hi > 0.
        if dr.joint_backlash_range_rad[1] > 0.0:
            self._backlash_b = rng.uniform(*dr.joint_backlash_range_rad, size=len(ACTIVE_JOINTS))
        else:
            self._backlash_b[:] = dr.joint_backlash_rad
        if dr.elbow_sag_range_rad[1] > 0.0:
            self._elbow_sag = float(rng.uniform(*dr.elbow_sag_range_rad))

    # ------------------------------------------------------------------ stepping

    def _hold(self, target: np.ndarray) -> None:
        self.data.ctrl[self.ids.active_actuator_ids] = target
        self.data.ctrl[self.ids.held_actuator_ids] = self._held_home

    def _servo_target(self, target: np.ndarray) -> np.ndarray:
        """Apply the relative-goal clamp, per-joint gear backlash and elbow sag (all disabled by default)."""
        dr, hw = self.cfg.dr, self._hw
        q = self.data.qpos[self.ids.active_qpos_addrs]
        if dr.max_relative_target_rad > 0.0:
            m = dr.max_relative_target_rad
            target = q + np.clip(target - q, -m, m)
        b = self._backlash_b
        if b.any():
            gap = target - self._backlash_out
            out = np.where(np.abs(gap) > b, target - b * np.sign(gap), self._backlash_out)
            hw["deadband_ticks"] += bool(((np.abs(gap) <= b) & (gap != 0.0)).any())
            hw["lost_motion"] += float(np.abs((target - hw["lash_in"]) - (out - self._backlash_out)).sum())
            hw["lash_in"] = target
            self._backlash_out = out
            target = out.copy()
        if self._elbow_sag > 0.0 and target[_ELBOW] < q[_ELBOW]:
            # Lifting against gravity: the elbow stalls short of the commanded lift by the droop.
            sagged = min(float(self.q_max[_ELBOW]), float(target[_ELBOW] + self._elbow_sag))
            hw["max_sag"] = max(hw["max_sag"], float(sagged - target[_ELBOW]))
            target = target.copy()
            target[_ELBOW] = sagged
        return target

    def _reset_hw_metrics(self) -> None:
        """Per-episode real-hardware diagnostics, reported as ``info["hw_metrics"]`` when the episode ends."""
        self._hw = dict(
            peak_err=0.0, sq_err=0.0, steps=0, stall_ticks=0, saturated=0, deadband_ticks=0, lost_motion=0.0,
            max_sag=0.0, lash_in=self._backlash_out.copy(),
        )

    def _hw_metrics(self) -> dict:
        hw, dofs = self._hw, self.ids.active_qvel_addrs
        n = max(1, hw["steps"])
        return dict(
            peak_tracking_err_rad=hw["peak_err"],
            rms_tracking_err_rad=math.sqrt(hw["sq_err"] / (n * len(ACTIVE_JOINTS))),
            backlash_deadband_ticks=hw["deadband_ticks"],
            backlash_lost_motion_rad=hw["lost_motion"],
            stiction_stall_ticks=hw["stall_ticks"],
            max_elbow_sag_rad=hw["max_sag"],
            action_saturation_rate=hw["saturated"] / (n * len(ACTIVE_JOINTS)),
            start_pose=self._start_pose_name,
            preset=self._scene_preset,
            active_pins=self.scorer.n_active,
            servo_tau_s=float(self._dr_extra[16]),
            action_delay_steps=self._action_delay,
            mean_frictionloss=float(self.model.dof_frictionloss[dofs].mean()),
            mean_backlash_rad=float(self._backlash_b.mean()),
        )

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Expected 4 finite action values")

        raw_act = np.clip(action, -1.0, 1.0)
        self._hw["saturated"] += int(np.count_nonzero(np.abs(raw_act) >= 0.99))
        alpha = self.action_ema_alpha
        self._smooth_action = alpha * raw_act + (1.0 - alpha) * self._smooth_action
        scale = self.max_action_rad
        next_target = np.clip(self._cmd_target + self._smooth_action * scale, self.q_min, self.q_max)
        applied_delta = next_target - self._cmd_target
        self._cmd_target = next_target

        self._target_queue.append(next_target.copy())
        ctrl_target = self._target_queue.popleft()
        if self.dr_enabled and self._has_servo_stage:
            ctrl_target = self._servo_target(ctrl_target)
        lag = self._servo_alpha if self.dr_enabled else 0.0
        if lag <= 0.0:
            self._hold(ctrl_target)

        q_prev = self.data.qpos[self.ids.active_qpos_addrs].copy()
        for _ in range(self.substeps):
            if lag > 0.0:
                self._lag_ctrl += lag * (ctrl_target - self._lag_ctrl)
                self._hold(self._lag_ctrl)
            snap = self._advance()
            if self.scorer.phase == DeliveryPhase.INVALID:
                break

        self._step_count += 1
        done, reason = self.scorer.should_end_delivery(
            self._step_count * self._control_dt, self.delivery_timeout_s
        )
        reward = self.scorer.step_control_reward(
            snap.paddle_pos, applied_delta / scale, self._prev_delta / scale
        )
        q_now = self.data.qpos[self.ids.active_qpos_addrs]
        cmd_err = self._cmd_target - q_now
        ctrl_err = ctrl_target - q_now
        hw = self._hw
        hw["steps"] += 1
        hw["peak_err"] = max(hw["peak_err"], float(np.abs(cmd_err).max()))
        hw["sq_err"] += float(cmd_err @ cmd_err)
        hw["stall_ticks"] += int(bool(np.any(
            (np.abs(ctrl_err) > _TRACK_STALL_ERR) & (np.abs(q_now - q_prev) < _TRACK_STALL_MOVE)
        )))
        if self.cfg.reward.w_tracking_err > 0.0:
            track_cost = self.cfg.reward.w_tracking_err * float(np.linalg.norm(cmd_err))
            reward -= track_cost
            self.scorer.record_cost_penalty(track_cost)
        self._prev_delta = applied_delta

        info: dict = {}
        if done:
            unresolved = False
            if self.scorer.phase != DeliveryPhase.INVALID:
                self._hold(self.data.qpos[self.ids.active_qpos_addrs])
                coast_steps = 0
                settled, unresolved = self.scorer.is_coast_settled(0.0)
                if self._on_coast_step is not None:
                    self._on_coast_step(0.0)
                while not settled:
                    snap = self._advance()
                    coast_steps += 1
                    if self._on_coast_step is not None and coast_steps % self.substeps == 0:
                        self._on_coast_step(self._control_dt)
                    settled, unresolved = self.scorer.is_coast_settled(
                        coast_steps * self.scorer.config.sim_dt
                    )
                if self._on_coast_step is not None and (rem := coast_steps % self.substeps) != 0:
                    self._on_coast_step(rem * self.cfg.robot.physics_dt)
            outcome = self.scorer.finalize_episode(snap, unresolved)
            reward += outcome.total_terminal_reward
            info.update(
                outcome=asdict(outcome),
                end_reason=reason,
                credited_pins=outcome.credited_pins,
                legal_strike=outcome.legal_strike,
                legal_delivery=outcome.legal_delivery,
                touched_ball=outcome.touched_ball,
                active_pins=self.scorer.n_active,
                hw_metrics=self._hw_metrics(),
            )

        mujoco.mj_forward(self.model, self.data)
        self._last_snapshot = self._snapshot()
        self._needs_reset = done
        q_actor = self._read_actor_qpos()
        qd_actor = (q_actor - self._prev_q_obs) / self._control_dt
        self._prev_q_obs = q_actor.copy()
        self._perceive(self._last_snapshot)
        ball_pos = self._perc_ball
        self._last_ball_vel_actor = (ball_pos - self._prev_ball_pos) / self._control_dt
        self._prev_ball_pos = ball_pos.copy()
        return self._observation(q_actor, qd_actor), float(reward), done, False, info

    def _advance(self) -> SubstepSnapshot:
        mujoco.mj_step(self.model, self.data)
        snap = self._snapshot(need_surface_dist=(self.scorer.phase == DeliveryPhase.PUSHING))
        self.scorer.update_substep(snap)
        return snap

    def _snapshot(self, need_surface_dist: bool = False) -> SubstepSnapshot:
        data, ids = self.data, self.ids
        paddle = data.site_xpos[ids.gripper_site_id]
        x_axes = data.geom_xmat[self._arm_geoms, :3]
        max_x = data.geom_xpos[self._arm_geoms, 0] + np.sum(
            x_axes * self._arm_aabb_c + np.abs(x_axes) * self._arm_aabb_h, axis=1
        )

        pusher_ball = other_ball = arm_pin = arm_obstacle = table_slam = False
        ball_pin = [False] * self.n_pins
        pin_pin = self._empty_pin_pin
        ball = ids.ball_geom_id
        obstacle = self._obstacle_geom
        pusher_set, arm_set, table_set = self._pusher_set, self._arm_set, self._table_set
        pin_map = self._pin_geom_map
        ncon = int(data.ncon)
        for ci, (g1, g2) in enumerate(data.contact.geom[:ncon].tolist()):
            if g1 == ball or g2 == ball:
                other = g2 if g1 == ball else g1
                if other in pusher_set:
                    pusher_ball = True
                elif other in arm_set:
                    other_ball = True
                if other in pin_map:
                    ball_pin[pin_map[other]] = True
                continue
            if g1 in arm_set or g2 in arm_set:
                arm_other = g2 if g1 in arm_set else g1
                if arm_other in pin_map:
                    arm_pin = True
                elif arm_other == obstacle:
                    arm_obstacle = True
                if not table_slam and arm_other in table_set:
                    mujoco.mj_contactForce(self.model, data, ci, self._ft)
                    table_slam = bool(self._ft[0] > 8.0)
            if g1 in pin_map and g2 in pin_map:
                if pin_pin is self._empty_pin_pin:
                    pin_pin = np.zeros((self.n_pins, self.n_pins), dtype=bool)
                i, j = pin_map[g1], pin_map[g2]
                pin_pin[i, j] = pin_pin[j, i] = True

        pin_speeds = []
        for addr in self._pin_qvel_addrs:
            vx, vy, vz = data.qvel[addr : addr + 3].tolist()
            pin_speeds.append(math.sqrt(vx * vx + vy * vy + vz * vz))

        # The surface gap is only read while pushing without contact, and is costly to compute.
        if need_surface_dist and not pusher_ball:
            surface_dist = min(
                mujoco.mj_geomDistance(self.model, data, geom, ball, 0.5, None)
                for geom in ids.pusher_geom_ids
            )
        else:
            surface_dist = 0.0 if pusher_ball else float("inf")

        return SubstepSnapshot(
            t=data.time,
            paddle_pos=paddle.copy(),
            ball_pos=data.xpos[ids.ball_body_id].copy(),
            ball_vel=data.qvel[ids.ball_joint_qvel_addr : ids.ball_joint_qvel_addr + 3].copy(),
            pin_positions=data.xpos[ids.pin_body_ids],
            pin_up_vectors=data.xmat[ids.pin_body_ids, 2::3],
            pin_speeds=np.array(pin_speeds),
            max_arm_x=max(float(max_x.max()), float(paddle[0])),
            pusher_ball_contact=pusher_ball,
            other_arm_ball_contact=other_ball,
            arm_pin_contact=arm_pin,
            table_slam=table_slam,
            ball_pin_contacts=tuple(ball_pin),
            pin_pin_contacts=pin_pin,
            paddle_ball_surface_dist=surface_dist,
            arm_obstacle_contact=arm_obstacle,
        )

    # ------------------------------------------------------------------ sensing

    def _read_actor_qpos(self) -> np.ndarray:
        """Active joint positions as the actor senses them (biased, noisy and quantized under DR)."""
        q = self.data.qpos[self.ids.active_qpos_addrs].copy()
        if not self.dr_enabled:
            return q
        dr = self.cfg.dr
        if dr.joint_qpos_bias_std > 0:
            q += self._qpos_bias
        if dr.joint_qpos_noise_std > 0:
            q += self.np_random.normal(0.0, dr.joint_qpos_noise_std, size=q.shape)
        if dr.encoder_quantize:
            q = np.round(q / ENCODER_STEP_RAD) * ENCODER_STEP_RAD
        return q

    def _perceive(self, snap: SubstepSnapshot, fresh: bool = False) -> None:
        """Update the actor's perceived ball and pin positions: delay, dropout, then noise."""
        self._ball_hist.append(snap.ball_pos.copy())
        dr = self.cfg.dr
        if not self.dr_enabled:
            self._perc_ball = snap.ball_pos.copy()
            self._perc_pins_xy = snap.pin_positions[:, :2].copy()
            return
        rng = self.np_random
        if (
            not fresh
            and dr.obs_dropout_prob > 0.0
            and not self._dropped_last
            and rng.random() < dr.obs_dropout_prob
        ):
            # Occluded frame: the tracker repeats its previous estimate for one step.
            self._dropped_last = True
            return
        self._dropped_last = False
        ball = self._ball_hist[0].copy()
        pins_xy = snap.pin_positions[:, :2].copy()
        if dr.obs_ball_pos_noise_std > 0.0:
            ball += rng.normal(0.0, dr.obs_ball_pos_noise_std, size=3)
        if dr.obs_pin_pos_noise_std > 0.0:
            pins_xy += rng.normal(0.0, dr.obs_pin_pos_noise_std, size=pins_xy.shape)
        self._perc_ball = ball
        self._perc_pins_xy = pins_xy

    def _observation(self, q_actor: np.ndarray, qd_actor: np.ndarray) -> dict[str, np.ndarray]:
        snap, ids = self._last_snapshot, self.ids
        prev_delta = self._prev_delta / self.max_action_rad
        remaining = max(0.0, 1.0 - self._step_count * self._control_dt / self.delivery_timeout_s)
        ball, pins_xy = self._perc_ball, self._perc_pins_xy
        if self._v4:
            return self._observation_v4(q_actor, qd_actor, prev_delta, remaining)
        rack_to_ball = snap.pin_positions[:, :2].mean(axis=0) - snap.ball_pos[:2]
        actor = np.concatenate((
            q_actor,
            qd_actor,
            prev_delta,
            snap.paddle_pos,
            ball,
            self._last_ball_vel_actor,
            ball[:2] - self._init_ball_xy,
            ball - snap.paddle_pos,
            pins_xy.ravel(),
            pins_xy[0] - ball[:2],
            pins_xy.mean(axis=0) - ball[:2],
            (remaining,),
        )).astype(np.float32)
        critic = np.concatenate((
            self.data.qpos[ids.active_qpos_addrs],
            self.data.qvel[ids.active_qvel_addrs],
            prev_delta,
            snap.paddle_pos,
            snap.ball_pos,
            snap.ball_vel,
            snap.pin_positions.ravel(),
            snap.pin_up_vectors.ravel(),
            rack_to_ball,
            self.scorer.critic_state(remaining),
            self._dr_params,
        )).astype(np.float32)
        return {"actor": actor, "critic": critic}

    def _observation_v4(
        self, q_actor: np.ndarray, qd_actor: np.ndarray, prev_delta: np.ndarray, remaining: float
    ) -> dict[str, np.ndarray]:
        snap, ids = self._last_snapshot, self.ids
        active = self._pin_active
        mask = active.astype(np.float64)
        ball, pins_xy = self._perc_ball, self._perc_pins_xy
        actor = np.concatenate((
            q_actor,
            qd_actor,
            prev_delta,
            snap.paddle_pos,
            ball,
            self._last_ball_vel_actor,
            ball[:2] - self._init_ball_xy,
            ball - snap.paddle_pos,
            np.where(active[:, None], pins_xy, 0.0).ravel(),
            mask,
            pins_xy[self._head_idx] - ball[:2],
            pins_xy[active].mean(axis=0) - ball[:2],
            self._obstacle_obs,
            (remaining,),
        )).astype(np.float32)
        critic = np.concatenate((
            self.data.qpos[ids.active_qpos_addrs],
            self.data.qvel[ids.active_qvel_addrs],
            prev_delta,
            snap.paddle_pos,
            snap.ball_pos,
            snap.ball_vel,
            np.where(active[:, None], snap.pin_positions, 0.0).ravel(),
            np.where(active[:, None], snap.pin_up_vectors, 0.0).ravel(),
            mask,
            snap.pin_positions[active, :2].mean(axis=0) - snap.ball_pos[:2],
            self._obstacle_obs,
            self.scorer.critic_state(remaining),
            self._dr_params,
            self._dr_extra,
        )).astype(np.float32)
        return {"actor": actor, "critic": critic}

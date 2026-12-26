"""Microduck continuous in-place vertical jump environment (Mjlab-VerticalJump-Flat-MicroDuck).

Virtual jump-rope task — continuous two-footed vertical jumping strictly on the
spawn spot, pushing toward Microduck's maximum jump height and two-foot ground
clearance without arms. Registered both as ``Mjlab-VerticalJump-Flat-MicroDuck``
(``robot_walk.xml``) and its ±1° serial-play backlash twin
``Mjlab-VerticalJump-Flat-Backlash-MicroDuck`` (``robot_walk_backlash.xml``),
preserving the shared 61D actor observation and 14D action contract for real
hardware ONNX deployment.

Physics-grounded design (measured from ``robot_walk.xml`` + BAM M6 XL330):
  - **50 mm leg stroke + dynamic ankle snap**: at HOME, hip-to-ankle is 76.6 mm
    vs 86.8 mm at full extension (only 10 mm upward stroke from standing) and
    36.9 mm in deep crouch. Wide sagittal pose tolerances (``hip_pitch``,
    ``knee``, ``ankle``) unlock the full ~50 mm countermovement stroke plus
    ~15–20 mm toe-off leverage from the 34 mm forefoot.
  - **280 g (38%) head+neck as shock absorber & arm-swing substitute**:
    ``ALLOW_SOFT_NECK_PITCH=True`` keeps ``head_yaw`` / ``head_roll`` tightly
    locked (std 0.08 rad + ``head_lateral_vel`` cost) while giving
    ``neck_pitch`` (0.45 rad) and ``head_pitch`` (0.30 rad) soft compliance so
    the heavy head cushions landing shock and boosts takeoff GRF without
    pitching over the 34 mm toe edge.
  - **Voltage-sag preservation**: tight ``hip_yaw``/``hip_roll`` and bilateral
    PPO mirror loss (``ENABLE_SYMMETRY=True``) minimize off-axis torque waste
    so battery voltage (``V_drop = gain * sum(|tau|)``) stays concentrated on
    the six sagittal leg servos.
  - **Strict spawn-spot anchoring**: ``record_vertical_jump_anchor`` saves each
    episode's spawn ``(x0, y0, yaw0)`` immediately after ``reset_base`` (from
    fresh ``qpos``). Every jump reward is multiplied by a Gaussian anchor gate
    tightened from 8 cm -> 4.5 cm -> 3.0 cm across the curriculum, paired with
    additive XY/yaw drift costs and a 15 cm out-of-bounds termination.
  - **5-stage discover-first curriculum (0 -> 8000 iter)**:
      Stage 1 (0–1000):    Two-foot takeoff & continuous jumping discovery
                           (superlinear air_time=10 [flat_bonus=0.25], jump_height=18,
                           takeoff_vel=3 above 0.112 m; light action_rate=-0.005;
                           posture/anchor gates OFF).
      Stage 2 (1000–2200): Clean posture correction & micro-jitter cutoff
                           (head_backtilt, foot_tilt, head_lateral_vel, posture gates;
                           air_time flat_bonus=0, threshold_min=0.04 s; min_lift=6 mm;
                           jump_height=20; action_rate=-0.008).
      Stage 3 (2200–3800): In-place lock & tiptoe-vibration elimination -> deep crouch
                           (air_time threshold_min=0.07 s; min_lift=12 mm; jump_height=24;
                           feet_clearance=6 [min_clearance=12 mm]; base_xy_vel=-3.0;
                           25 cm anchor gate; xy_pos_drift=-1.0; termination=-160;
                           landing_impact=-0.10; action_rate=-0.012).
      Stage 4 (3800–5500): High vertical jump & clearance ramp + full ±5 mm CoM DR
                           (air_time threshold_min=0.10 s; min_lift=16 mm; jump_height=30;
                           feet_clearance=10 [min_clearance=16 mm]; base_xy_vel=-5.0;
                           20 cm anchor gate; xy_pos_drift=-1.5; action_rate=-0.015).
      Stage 5 (5500–8000): Peak height & clearance with zero Stage-5 fall cliff
                           (air_time threshold_min=0.12 s; min_lift=20 mm; jump_height=36;
                           feet_clearance=14 [min_clearance=20 mm]; base_xy_vel=-6.5;
                           18 cm anchor gate; xy_pos_drift=-2.0; landing_impact=-0.15;
                           action_rate=-0.015).
"""

import math
from copy import deepcopy

NUM_STEPS_PER_ENV = 24
STAND_Z = 0.115  # Empirically measured Microduck standing trunk height on flat ground (m)

# Five-stage discover-first curriculum iteration boundaries (env steps = iter * 24).
STAGE_2_ITER = 1000  # Clean posture correction (anti-arch head & flat soles)
STAGE_3_ITER = 2200  # In-place jump-rope lock (6 cm anchor + landing softening)
STAGE_4_ITER = 3800  # Strict 3.5 cm anchor + height & clearance ramp + full CoM DR
STAGE_5_ITER = 5500  # Strict 3.0 cm anchor + peak vertical height & clearance push

# Hard horizontal drift boundary (m): generous enough not to kill early takeoff
# exploration; tight 3 cm in-place precision is enforced by Stage 3–5 anchor gates.
MAX_XY_DRIFT_M = 0.40

# Head/neck posture toggle:
#   True (default) -> allow natural inertial forward head nod / landing shock absorption
#                     while head_backtilt cost + posture gate strictly block backward arching
#                     and head_yaw/head_roll stay tightly locked (0.08 rad).
#   False          -> tighter sagittal tracking for ablation.
ALLOW_SOFT_NECK_PITCH = True
HEAD_POSE_STD = (
    (0.35, 0.25, 0.08, 0.08) if ALLOW_SOFT_NECK_PITCH else (0.15, 0.12, 0.08, 0.08)
)

# Stationary task — zero turn-in-place fraction.
TURN_IN_PLACE_FRACTION = 0.0

# Symmetry — two-footed vertical jumping is bilaterally symmetric; PPO mirror
# loss enforces simultaneous bilateral push-off/landing and saves off-axis power.
ENABLE_SYMMETRY = True

# Domain randomization toggles (sim2real parity with velocity/jump/run)
ENABLE_COM_RANDOMIZATION = True
ENABLE_HEAD_COM_RANDOMIZATION = True
ENABLE_KP_RANDOMIZATION = False
ENABLE_KD_RANDOMIZATION = False
ENABLE_MASS_INERTIA_RANDOMIZATION = True
ENABLE_JOINT_FRICTION_RANDOMIZATION = True  # Scales BAM friction budget per env
ENABLE_JOINT_DAMPING_RANDOMIZATION = False
ENABLE_ARMATURE_RANDOMIZATION = True  # Reflected rotor inertia (affects BAM)
ENABLE_VELOCITY_PUSHES = False  # Disabled: mid-flight horizontal kicks break vertical landing
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS = True
ENABLE_BASE_ORIENTATION_RANDOMIZATION = False

# Head/body pose command resampling intervals (kept alive for 61D runtime obs parity).
HEAD_POSE_CMD_RESAMPLE_S = (2.0, 5.0)
BODY_POSE_CMD_RESAMPLE_S = (2.0, 5.0)

# Observation configuration
USE_PROJECTED_GRAVITY = True

# Domain randomization ranges
COM_RANDOMIZATION_RANGE = 0.003  # ±3 mm initial, ramped to ±5 mm in Stage 5
HEAD_COM_RANDOMIZATION_RANGE = 0.003  # ±3 mm initial, ramped to ±5 mm in Stage 5
HEAD_BODY_NAMES = (
    "neck",
    "neck_pitch",
    "yaw_roll_motion",
    "(bottom_head_shell|jaw_soft)",
    "bearing_roll",
)
MASS_INERTIA_RANDOMIZATION_RANGE = (0.98, 1.02)
KP_RANDOMIZATION_RANGE = (0.85, 1.15)
KD_RANDOMIZATION_RANGE = (0.9, 1.1)
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.95, 1.05)
JOINT_DAMPING_RANDOMIZATION_RANGE = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE = (0.95, 1.05)
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)
VELOCITY_PUSH_RANGE = (-0.3, 0.3)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 3.0
ENCODER_BIAS_RANGE = (-0.005, 0.005)
BASE_ORIENTATION_MAX_PITCH_DEG = 10.0
BASE_ORIENTATION_MAX_ROLL_DEG = 5.0

import mujoco as _mujoco
import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
)
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


MICRODUCK_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    sub_terrains={
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
        "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.0, 0.015),
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.30,
            grid_width=0.45,
            grid_height_range=(0.0, 0.010),
            platform_width=1.5,
        ),
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.03, 0.10),
            platform_width=2.0,
            vertical_scale=0.001,
        ),
    },
    add_lights=False,
)


def _soften_terrain_contacts(spec: _mujoco.MjSpec) -> None:
    """Soften terrain box geom contacts to reduce edge-contact NaN instability."""
    body = spec.body("terrain")
    count = 0
    for geom in body.geoms:
        geom.solref = [0.04, 1.0]
        geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]
        count += 1
    print(f"[rough terrain] spec_fn: softened {count} terrain geoms (solref=0.04)")


def make_microduck_vertical_jump_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck 5-stage continuous vertical jump environment configuration."""

    std_standing = {
        # Tight off-axis anchoring prevents yaw/roll drift and avoids wasting
        # battery voltage budget (V_drop = gain * sum(|tau|)).
        r".*hip_yaw.*": 0.06,
        r".*hip_roll.*": 0.04,
        # Sagittal tolerances unlock the full ~50 mm knee/hip countermovement
        # stroke and dynamic toe-off ankle push while foot_tilt deadzone blocks
        # extreme backward leg-folding (>35°).
        r".*hip_pitch.*": 0.80,
        r".*knee.*": 0.95,
        r".*ankle.*": 0.70,
    }
    std_walking = std_standing

    site_names = ["left_foot", "right_foot"]

    # Contact sensor for feet - LEFT, RIGHT order
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    # Per-foot terrain-height ray sensor driving critic foot_height obs.
    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    foot_frictions_geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )

    # Base configuration
    cfg = make_velocity_env_cfg()
    # 8 s episodes cover ~12–20 consecutive jump-rope cycles in place.
    cfg.episode_length_s = 8.0

    # Robot setup (walk model — parity with Jump/Run tasks and fast Backlash training)
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
    cfg.scene.sensors = (
        feet_ground_cfg,
        self_collision_cfg,
        foot_height_scan_cfg,
    )
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance = 1.0

    # Action configuration
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # === REWARDS ===
    # Pose regularization: locks hip_yaw/hip_roll while leaving sagittal joints free.
    cfg.rewards["pose"].params["std_standing"] = std_standing
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",)
    )
    cfg.rewards["pose"].params["walking_threshold"] = 10.0
    cfg.rewards["pose"].weight = 0.2

    # Upright orientation: kept modest (0.5) matching Jump so standing annuity stays minimal.
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 0.5
    cfg.rewards["upright"].params["std"] = math.sqrt(0.15)

    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)

    # Keep foot_slip active at zero velocity command to suppress ground shuffling.
    cfg.rewards["foot_slip"].weight = -0.2
    cfg.rewards["foot_slip"].params["command_threshold"] = -1.0

    cfg.rewards.pop("soft_landing", None)

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # Simultaneous two-foot flight duration (thresholded + superlinear): light flat_bonus
    # (0.25) aids Stage-1 liftoff discovery, then drops to 0.0 in Stage 2+ while
    # threshold_min ramps 0.00 -> 0.04 -> 0.07 -> 0.10 -> 0.12 s so 6 Hz tiptoe vibration
    # earns ~0 and genuine deep-crouch vertical leaps earn >20x more.
    cfg.rewards["air_time"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_anchored_air_time,
        weight=10.0,
        params={
            "sensor_name": feet_ground_cfg.name,
            "threshold_min": 0.0,
            "threshold_max": 0.50,
            "flat_bonus": 0.25,
            "ref_air": 0.08,
            "quad_scale": 1.5,
            "min_com_z": 0.100,
            "xy_std": 0.0,
            "yaw_std": 0.0,
            "head_back_std": 0.0,
            "foot_tilt_std": 0.0,
        },
    )

    # Airborne trunk height lift above STAND_Z + min_lift (superlinear): stronger than
    # air_time from step 0 (18 -> 20 -> 24 -> 30 -> 36) while min_lift ramps
    # 0 -> 6 -> 12 -> 16 -> 20 mm to eliminate tiptoe-elevation farming.
    cfg.rewards["jump_height"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_anchored_height,
        weight=18.0,
        params={
            "sensor_name": feet_ground_cfg.name,
            "stand_height": STAND_Z,
            "min_lift": 0.0,
            "ref_lift": 0.03,
            "max_lift": 0.12,
            "quad_scale": 1.5,
            "xy_std": 0.0,
            "yaw_std": 0.0,
            "head_back_std": 0.0,
            "foot_tilt_std": 0.0,
        },
    )

    # Virtual jump-rope metric: thresholded superlinear minimum ground clearance across
    # BOTH foot sites while airborne and soles stay flat (Stage 3+: 6 -> 10 -> 14,
    # min_clearance 12 -> 16 -> 20 mm so tiptoe heel-lift earns strictly 0).
    cfg.rewards["feet_clearance"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_feet_clearance,
        weight=0.0,  # Ramps: 0 -> 6 (Stage 3) -> 10 (Stage 4) -> 14 (Stage 5)
        params={
            "sensor_name": feet_ground_cfg.name,
            "min_com_z": 0.105,
            "min_clearance": 0.0,
            "ref_clearance": 0.03,
            "max_clearance": 0.15,
            "quad_scale": 1.5,
            "xy_std": 0.0,
            "yaw_std": 0.0,
            "head_back_std": 0.0,
            "foot_tilt_std": 0.0,
            "asset_cfg": SceneEntityCfg("robot", site_names=tuple(site_names)),
        },
    )

    # Upward takeoff velocity bootstrap strictly above 0.112 m (just below HOME standing
    # extension 0.114 m so grounded knee-bobbing earns strictly 0.0).
    cfg.rewards["base_lin_vel_z"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_takeoff_velocity,
        weight=3.0,
        params={
            "min_height": 0.112,
            "max_height": 0.22,
            "max_vz": 1.5,
            "xy_std": 0.0,
            "yaw_std": 0.0,
            "head_back_std": 0.0,
        },
    )

    # Asymmetric foot-air cost: light (-0.3) in Stage 1 so 1-step liftoff stagger does not
    # suppress takeoff discovery, then tightens to -1.5 (Stage 2) -> -2.0 (Stage 3+).
    cfg.rewards["single_foot_air"] = RewardTermCfg(
        func=microduck_mdp.single_foot_air_cost,
        weight=-0.3,
        params={"sensor_name": feet_ground_cfg.name},
    )

    # Spawn-spot position & heading anchors: kept moderate so blind 61D policies
    # never prefer falling to reset over staying upright and jumping in place.
    cfg.rewards["xy_pos_drift"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_xy_pos_drift_cost,
        weight=-0.5,  # Ramps: -0.5 -> -1.2 (Stage 3) -> -2.0 (Stage 4) -> -2.5 (Stage 5)
    )
    cfg.rewards["yaw_drift"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_yaw_drift_cost,
        weight=-0.2,  # Ramps: -0.2 -> -0.8 (Stage 3) -> -1.2 (Stage 4) -> -1.5 (Stage 5)
    )

    # Primary in-place driver (fully observable via IMU/proprioception): ramps from
    # -1.0 (Stage 1–2) -> -3.5 (Stage 3) -> -6.0 (Stage 4) -> -8.0 (Stage 5).
    cfg.rewards["base_xy_vel_penalty"] = RewardTermCfg(
        func=microduck_mdp.base_xy_velocity_penalty,
        weight=-1.0,
    )

    # Downward-only landing impact cost: introduced in Stage 3 after jumping is established.
    cfg.rewards["landing_impact"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_landing_impact_cost,
        weight=0.0,  # Ramps: 0 -> -0.10 (Stage 3) -> -0.25 (Stage 5)
        params={
            "sensor_name": feet_ground_cfg.name,
            "force_threshold": 22.0,
        },
    )

    # Anti-back-arch head cost (backward arching only) & deadzoned sole-tilt cost (>35°):
    # introduced in Stage 2 after takeoff is established so early exploration is untaxed.
    cfg.rewards["head_backtilt"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_head_backtilt_cost,
        weight=0.0,  # Ramps: 0 -> -2.0 (Stage 2+)
    )
    cfg.rewards["foot_tilt"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_foot_tilt_cost,
        weight=0.0,  # Ramps: 0 -> -1.5 (Stage 2+)
    )

    # Terminal fall/collapse/out-of-bounds/body-ground-touch penalty prevents kamikaze leaps
    # without making takeoff exploration prohibitively risky.
    cfg.rewards["termination_penalty"] = RewardTermCfg(
        func=mdp.is_terminated,
        weight=-80.0,
    )

    # Keep angular-rate regularizers light so sagittal takeoff/tuck is never blocked.
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.01

    # Velocity tracking rewards (disabled/minimal since horizontal motion is penalized above).
    cfg.rewards["track_linear_velocity"].weight = 0.0
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.2)
    cfg.rewards["track_angular_velocity"].weight = 0.05
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)

    # Action smoothness kept light (-0.005 -> -0.015) so explosive deep-crouch-to-jump
    # sagittal strokes are never out-taxed by action_rate_l2 (previously -0.06 ate 55%
    # of positive task reward and forced straight-knee tiptoe vibration).
    cfg.rewards["action_rate_l2"].weight = -0.005

    # Disable walking-specific swing-foot terms.
    cfg.rewards["foot_clearance"].weight = 0.0
    cfg.rewards["foot_swing_height"].weight = 0.0

    # === EVENTS ===
    # BAM writes per-env dof_frictionloss/dof_damping every step; register expansion.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )

    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )

    # Record spawn (x0, y0, yaw0) AFTER reset_base (insertion order guarantees execution after).
    cfg.events["record_vertical_jump_anchor"] = EventTermCfg(
        func=microduck_mdp.record_vertical_jump_anchor,
        mode="reset",
    )

    cfg.events["foot_friction"].params[
        "asset_cfg"
    ].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)

    # === TERMINATIONS ===
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name,)},
    )
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(45.0)
    # Deep countermovement reaches ~0.075–0.085 m trunk z; 0.060 m allows full crouch
    # while catching trunk collapse on robot_walk.xml.
    cfg.terminations["base_too_low"] = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        time_out=False,
        params={"minimum_height": 0.060},
    )
    # Hard jump-rope ring boundary: terminate if robot wanders > 15 cm from spawn spot.
    cfg.terminations["out_of_jump_bounds"] = TerminationTermCfg(
        func=microduck_mdp.vertical_jump_out_of_bounds,
        time_out=False,
        params={"max_xy_drift": MAX_XY_DRIFT_M},
    )

    cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)

    # Remove upstream quadruped velocity push event when disabled.
    if ENABLE_VELOCITY_PUSHES:
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=interval,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": VELOCITY_PUSH_RANGE,
                },
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
    else:
        cfg.events.pop("push_robot", None)

    # Domain randomization — non-accumulating per-episode resets via mjlab 1.3.0 dr.* ops.
    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_JOINT_DAMPING_RANDOMIZATION:
        cfg.events["randomize_joint_damping"] = EventTermCfg(
            func=microduck_mdp.randomize_dof_field_scaled,
            mode="reset",
            domain_randomization=True,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "field": "dof_damping",
                "scale_range": JOINT_DAMPING_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_BASE_ORIENTATION_RANDOMIZATION:
        cfg.events["randomize_base_orientation"] = EventTermCfg(
            func=microduck_mdp.randomize_base_orientation,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "max_pitch_deg": BASE_ORIENTATION_MAX_PITCH_DEG,
                "max_roll_deg": BASE_ORIENTATION_MAX_ROLL_DEG,
            },
        )

    # === OBSERVATIONS (shared 61D actor / 76D critic layout for ONNX hot-swap) ===
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel,
        scale=1.0,
    )

    gravity_term_name = "projected_gravity" if USE_PROJECTED_GRAVITY else "raw_accelerometer"

    if not USE_PROJECTED_GRAVITY:
        del cfg.observations["actor"].terms["projected_gravity"]
        cfg.observations["actor"].terms["raw_accelerometer"] = ObservationTermCfg(
            func=microduck_mdp.raw_accelerometer,
            scale=1.0,
        )

    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64

    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    # Sanitize sensor-derived critic terms against transient MuJoCo NaNs.
    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_height", microduck_mdp.foot_height_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe

    # Observation noise
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    # IMU mounting-misalignment DR (actor only)
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        if USE_PROJECTED_GRAVITY:
            g = cfg.observations["actor"].terms[gravity_term_name]
            g.func = microduck_mdp.projected_gravity_imu_misaligned
            g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # 1-ctrl-step lag on joint_vel matching Dynamixel present_velocity windowing.
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Exclude passive_* joints so joint_pos/vel obs match the 14 actuated servos.
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    # Per-env constant encoder bias on actor joint_pos only.
    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # === COMMANDS (50% exact zero idle + 50% tiny noise for live normalizer std) ===
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    command.heading_command = False
    command.ranges.heading = None
    command.rel_standing_envs = 0.5
    command.rel_heading_envs = 0.0
    command.rel_forward_envs = -1.0
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.02, 0.02)
    command.debug_vis = False
    command.viz.z_offset = 0.0
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))
    cfg.commands["twist"].rel_turn_in_place_envs = 0.0
    cfg.commands["twist"].debug_vis = False

    cfg.commands["head_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
        zero_command_prob=0.5,
        ranges=(
            (-0.03, 0.03),    # neck_pitch
            (-0.03, 0.03),    # head_pitch
            (-0.03, 0.03),    # head_yaw
            (-0.015, 0.015),  # head_roll
        ),
    )
    cfg.commands["body_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
        zero_command_prob=0.5,
        ranges=(
            (-0.005, 0.005),  # x (m)
            (-0.005, 0.005),  # y (m)
            (-0.005, 0.005),  # z (m)
            (-0.05, 0.05),    # roll (rad)
            (-0.05, 0.05),    # pitch (rad)
            (-0.05, 0.05),    # yaw (rad)
        ),
    )

    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "head_pose"},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "body_pose"},
        )

    # === HEAD / NECK STABILITY REWARDS ===
    # Keep positive head_pose_tracking small (0.20, matching Jump) so standing still cannot
    # farm a large annuity; backward head arching & lateral head shake are damped from Stage 2.
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking,
        weight=0.2,
        params={"command_name": "head_pose", "std": HEAD_POSE_STD},
    )
    cfg.rewards["head_lateral_vel"] = RewardTermCfg(
        func=microduck_mdp.head_lateral_vel_l2,
        weight=0.0,  # Introduced in Stage 2: 0.0 -> -0.08
    )
    cfg.rewards["body_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.body_pose_tracking_6d,
        weight=0.0,
        params={
            "command_name": "body_pose",
            "nominal_height": 0.095,
            "xy_std": 0.05,
            "z_std": 0.02,
            "angle_std": math.radians(15),
        },
    )

    # === TERRAIN ===
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG
        cfg.scene.spec_fn = _soften_terrain_contacts
        cfg.sim.nconmax = 200
        cfg.sim.mujoco.iterations = 30
        cfg.sim.mujoco.ls_iterations = 50
        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # === 5-STAGE DISCOVER-FIRST CURRICULUM ===
    s2 = STAGE_2_ITER * NUM_STEPS_PER_ENV
    s3 = STAGE_3_ITER * NUM_STEPS_PER_ENV
    s4 = STAGE_4_ITER * NUM_STEPS_PER_ENV
    s5 = STAGE_5_ITER * NUM_STEPS_PER_ENV

    # Progressive simultaneous flight threshold & flat_bonus decay across Stages 1–5:
    # flat_bonus (0.25 -> 0.0 at Stage 2) + threshold_min (0 -> 0.04 -> 0.07 -> 0.10 -> 0.12 s)
    # systematically eliminates 6 Hz tiptoe micro-bounces while keeping deep leaps high-paying.
    cfg.curriculum["air_time_threshold"] = CurriculumTermCfg(
        func=microduck_mdp.reward_param_curriculum,
        params={
            "reward_name": "air_time",
            "param_name": "threshold_min",
            "stages": [
                {"step": 0,  "value": 0.00},
                {"step": s2, "value": 0.04},
                {"step": s3, "value": 0.07},
                {"step": s4, "value": 0.10},
                {"step": s5, "value": 0.12},
            ],
        },
    )
    cfg.curriculum["air_time_flat_bonus"] = CurriculumTermCfg(
        func=microduck_mdp.reward_param_curriculum,
        params={
            "reward_name": "air_time",
            "param_name": "flat_bonus",
            "stages": [
                {"step": 0,  "value": 0.25},
                {"step": s2, "value": 0.00},
            ],
        },
    )

    # Trunk jump height lift: strong superlinear signal from step 0 (18 -> 36) paired with
    # rising min_lift cutoff (0 -> 6 -> 12 -> 16 -> 20 mm) to kill tiptoe height farming.
    cfg.curriculum["jump_height_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "jump_height",
            "weight_stages": [
                {"step": 0,  "weight": 18.0},
                {"step": s2, "weight": 20.0},
                {"step": s3, "weight": 24.0},
                {"step": s4, "weight": 30.0},
                {"step": s5, "weight": 36.0},
            ],
        },
    )
    cfg.curriculum["jump_height_min_lift"] = CurriculumTermCfg(
        func=microduck_mdp.reward_param_curriculum,
        params={
            "reward_name": "jump_height",
            "param_name": "min_lift",
            "stages": [
                {"step": 0,  "value": 0.000},
                {"step": s2, "value": 0.006},
                {"step": s3, "value": 0.012},
                {"step": s4, "value": 0.016},
                {"step": s5, "value": 0.020},
            ],
        },
    )

    # Virtual jump-rope two-foot clearance: introduced in Stage 3 with matching cutoff
    # (12 -> 16 -> 20 mm) so heel-lift tiptoeing earns 0 and real clearance surges.
    cfg.curriculum["feet_clearance_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "feet_clearance",
            "weight_stages": [
                {"step": 0,  "weight": 0.0},
                {"step": s3, "weight": 6.0},
                {"step": s4, "weight": 10.0},
                {"step": s5, "weight": 14.0},
            ],
        },
    )
    cfg.curriculum["feet_clearance_min_clearance"] = CurriculumTermCfg(
        func=microduck_mdp.reward_param_curriculum,
        params={
            "reward_name": "feet_clearance",
            "param_name": "min_clearance",
            "stages": [
                {"step": 0,  "value": 0.000},
                {"step": s3, "value": 0.012},
                {"step": s4, "value": 0.016},
                {"step": s5, "value": 0.020},
            ],
        },
    )

    # Stage 2 posture correction & simultaneous bilateral takeoff tightening (post-discovery).
    cfg.curriculum["single_foot_air_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "single_foot_air",
            "weight_stages": [
                {"step": 0,  "weight": -0.3},
                {"step": s2, "weight": -1.5},
                {"step": s3, "weight": -2.0},
            ],
        },
    )
    cfg.curriculum["head_backtilt_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "head_backtilt",
            "weight_stages": [
                {"step": 0,  "weight": 0.0},
                {"step": s2, "weight": -2.0},
            ],
        },
    )
    cfg.curriculum["foot_tilt_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "foot_tilt",
            "weight_stages": [
                {"step": 0,  "weight": 0.0},
                {"step": s2, "weight": -1.5},
            ],
        },
    )
    cfg.curriculum["head_lateral_vel_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "head_lateral_vel",
            "weight_stages": [
                {"step": 0,  "weight": 0.0},
                {"step": s2, "weight": -0.08},
            ],
        },
    )

    # Multiplicative posture gates (OFF in Stage 1, enabled in Stage 2, tightened in Stage 4).
    _anchored_terms = ("air_time", "jump_height", "feet_clearance", "base_lin_vel_z")
    _aerial_terms = ("air_time", "jump_height", "feet_clearance")
    cfg.curriculum["posture_head_back_std"] = CurriculumTermCfg(
        func=microduck_mdp.vertical_jump_multi_param_curriculum,
        params={
            "reward_names": _anchored_terms,
            "param_name": "head_back_std",
            "stages": [
                {"step": 0,  "value": 0.0},
                {"step": s2, "value": 0.20},
                {"step": s4, "value": 0.12},
            ],
        },
    )
    cfg.curriculum["posture_foot_tilt_std"] = CurriculumTermCfg(
        func=microduck_mdp.vertical_jump_multi_param_curriculum,
        params={
            "reward_names": _aerial_terms,
            "param_name": "foot_tilt_std",
            "stages": [
                {"step": 0,  "value": 0.0},
                {"step": s2, "value": 0.35},
                {"step": s4, "value": 0.30},
            ],
        },
    )

    # Multiplicative XY/yaw anchor gates (OFF in Stages 1–2 -> 25 cm -> 20 cm -> 18 cm).
    # Smooth enough through Stage 5 to avoid the Step-5.5k reward cliff / fall resurgence
    # under 61D blind proprioception while keeping drift tightly bounded.
    cfg.curriculum["anchor_xy_std"] = CurriculumTermCfg(
        func=microduck_mdp.vertical_jump_multi_param_curriculum,
        params={
            "reward_names": _anchored_terms,
            "param_name": "xy_std",
            "stages": [
                {"step": 0,  "value": 0.0},
                {"step": s3, "value": 0.25},
                {"step": s4, "value": 0.20},
                {"step": s5, "value": 0.18},
            ],
        },
    )
    cfg.curriculum["anchor_yaw_std"] = CurriculumTermCfg(
        func=microduck_mdp.vertical_jump_multi_param_curriculum,
        params={
            "reward_names": _anchored_terms,
            "param_name": "yaw_std",
            "stages": [
                {"step": 0,  "value": 0.0},
                {"step": s3, "value": 0.60},
                {"step": s4, "value": 0.40},
                {"step": s5, "value": 0.30},
            ],
        },
    )

    # Primary in-place driver: penalize horizontal takeoff/flight velocity directly
    # (observable via IMU/proprioception) instead of punishing blind XY accumulation.
    cfg.curriculum["base_xy_vel_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "base_xy_vel_penalty",
            "weight_stages": [
                {"step": 0,  "weight": -1.0},
                {"step": s3, "weight": -3.0},
                {"step": s4, "weight": -5.0},
                {"step": s5, "weight": -6.5},
            ],
        },
    )

    # Moderate additive XY/yaw drift costs (kept well below suicide-reset threshold).
    cfg.curriculum["xy_pos_drift_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "xy_pos_drift",
            "weight_stages": [
                {"step": 0,  "weight": -0.5},
                {"step": s3, "weight": -1.0},
                {"step": s4, "weight": -1.5},
                {"step": s5, "weight": -2.0},
            ],
        },
    )
    cfg.curriculum["yaw_drift_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "yaw_drift",
            "weight_stages": [
                {"step": 0,  "weight": -0.2},
                {"step": s3, "weight": -0.8},
                {"step": s4, "weight": -1.2},
                {"step": s5, "weight": -1.5},
            ],
        },
    )

    # Double termination penalty from Stage 3 onward to completely block fall-to-reset exploits.
    cfg.curriculum["termination_penalty_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "termination_penalty",
            "weight_stages": [
                {"step": 0,  "weight": -80.0},
                {"step": s3, "weight": -160.0},
            ],
        },
    )

    # Post-discovery landing shock softening & light action smoothness schedules
    # (action_rate_l2 capped at -0.015 so explosive deep-crouch leaps stay strongly profitable).
    cfg.curriculum["landing_impact_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "landing_impact",
            "weight_stages": [
                {"step": 0,  "weight": 0.0},
                {"step": s3, "weight": -0.10},
                {"step": s5, "weight": -0.15},
            ],
        },
    )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0,  "weight": -0.005},
                {"step": s2, "weight": -0.008},
                {"step": s3, "weight": -0.012},
                {"step": s4, "weight": -0.015},
            ],
        },
    )

    # CoM randomization range curricula (tight early -> full ±5 mm in Stage 4+).
    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0,  "range": 0.003},
                    {"step": s4, "range": 0.005},
                ],
            },
        )
    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0,  "range": 0.003},
                    {"step": s4, "range": 0.005},
                ],
            },
        )

    # Disable default velocity curricula
    if not rough:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    if play:
        cfg.commands["twist"].debug_vis = False
        cfg.commands["twist"].rel_standing_envs = 1.0
        cfg.commands["twist"].ranges.lin_vel_x = (0.0, 0.0)
        cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
        cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
        cfg.commands["body_pose"].ranges = ((0.0, 0.0),) * 6
        # Spawn cleanly at origin facing +X in play/viewer mode.
        cfg.events["reset_base"].params["pose_range"]["x"] = (0.0, 0.0)
        cfg.events["reset_base"].params["pose_range"]["y"] = (0.0, 0.0)
        cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
        # Evaluate checkpoints at Stage 5 final targets.
        cfg.rewards["air_time"].weight = 10.0
        cfg.rewards["air_time"].params["threshold_min"] = 0.12
        cfg.rewards["air_time"].params["flat_bonus"] = 0.0
        cfg.rewards["jump_height"].weight = 36.0
        cfg.rewards["jump_height"].params["min_lift"] = 0.020
        cfg.rewards["feet_clearance"].weight = 14.0
        cfg.rewards["feet_clearance"].params["min_clearance"] = 0.020
        cfg.rewards["base_lin_vel_z"].weight = 3.0
        cfg.rewards["single_foot_air"].weight = -2.0
        cfg.rewards["head_backtilt"].weight = -2.0
        cfg.rewards["foot_tilt"].weight = -1.5
        cfg.rewards["head_lateral_vel"].weight = -0.08
        cfg.rewards["base_xy_vel_penalty"].weight = -6.5
        cfg.rewards["xy_pos_drift"].weight = -2.0
        cfg.rewards["yaw_drift"].weight = -1.5
        cfg.rewards["termination_penalty"].weight = -160.0
        cfg.rewards["landing_impact"].weight = -0.15
        cfg.rewards["action_rate_l2"].weight = -0.015
        for _name in _anchored_terms:
            cfg.rewards[_name].params["xy_std"] = 0.18
            cfg.rewards[_name].params["yaw_std"] = 0.30
            cfg.rewards[_name].params["head_back_std"] = 0.12
        for _name in _aerial_terms:
            cfg.rewards[_name].params["foot_tilt_std"] = 0.30
        for _cur_name in (
            "air_time_threshold",
            "air_time_flat_bonus",
            "jump_height_weight",
            "jump_height_min_lift",
            "feet_clearance_weight",
            "feet_clearance_min_clearance",
            "single_foot_air_weight",
            "head_backtilt_weight",
            "foot_tilt_weight",
            "head_lateral_vel_weight",
            "posture_head_back_std",
            "posture_foot_tilt_std",
            "anchor_xy_std",
            "anchor_yaw_std",
            "base_xy_vel_weight",
            "xy_pos_drift_weight",
            "yaw_drift_weight",
            "termination_penalty_weight",
            "landing_impact_weight",
            "action_rate_weight",
        ):
            cfg.curriculum.pop(_cur_name, None)

    return cfg


MicroduckVerticalJumpRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="vertical_jump",
    run_name="vertical_jump",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)

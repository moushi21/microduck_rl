"""Microduck continuous in-place vertical jump environment (Mjlab-VerticalJump-Flat-MicroDuck).

Virtual jump-rope task — continuous two-footed vertical jumping strictly on the
spawn spot, pushing toward Microduck's maximum jump height and two-foot ground
clearance without arms. Registered both as ``Mjlab-VerticalJump-Flat-MicroDuck``
(``robot_groundcontact.xml``) and its ±1° serial-play backlash twin
``Mjlab-VerticalJump-Flat-Backlash-MicroDuck`` (``robot_groundcontact_backlash.xml``),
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
  - **5-stage curriculum (0 -> 6000+ iter)**:
      Stage 1 (0–400):     Upright stationary hold on spawn anchor.
      Stage 2 (400–1000):  In-place shallow ankle+knee vertical bounce (18 mm).
      Stage 3 (1000–1800): Deep countermovement (32 mm) + upward takeoff -> first liftoff.
      Stage 4 (1800–3500): Free-cadence low continuous jumping strictly on spawn spot.
      Stage 5 (3500+):     Maximum trunk lift + two-foot minimum ground clearance
                           under tight 3 cm anchor gating, landing impact softening,
                           action smoothness, and CoM DR ramp.
"""

import math
from copy import deepcopy

NUM_STEPS_PER_ENV = 24
STAND_Z = 0.115  # Empirically measured Microduck standing trunk height on flat ground (m)

# Five-stage curriculum iteration boundaries (env steps = iter * 24).
STAGE_2_ITER = 300    # Shallow in-place bounce (ankle + knee)
STAGE_3_ITER = 800    # Deep countermovement extension -> first liftoff
STAGE_4_ITER = 1500   # Free-cadence low continuous in-place jumping
STAGE_5A_ITER = 3500  # Height & clearance pursuit + strict 3 cm anchor
STAGE_5B_ITER = 4800  # Peak vertical height & clearance push

# Maximum allowed horizontal drift from spawn XY anchor before termination (m).
MAX_XY_DRIFT_M = 0.15

# Head/neck posture toggle:
#   False (default) -> keep head near HOME with small shock-absorbing give;
#                      backward arching is blocked via negative cost + posture gate
#                      (keeping positive standing annuity low so jumping always wins).
#   True            -> slightly wider sagittal pitch compliance for ablation.
ALLOW_SOFT_NECK_PITCH = False
HEAD_POSE_STD = (
    (0.25, 0.18, 0.08, 0.08) if ALLOW_SOFT_NECK_PITCH else (0.18, 0.14, 0.08, 0.08)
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

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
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

    # Non-foot body ground contact sensor (robot_groundcontact.xml): detects
    # trunk or head touchdown so belly/head landings terminate immediately
    # instead of sinking into the floor (shins excluded so deep crouch never trips it).
    body_ground_cfg = ContactSensorCfg(
        name="body_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=r"^(trunk_base|jaw_soft)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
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

    # Robot setup (groundcontact model: real floor collisions on legs/trunk/head)
    cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
    cfg.scene.sensors = (
        feet_ground_cfg,
        self_collision_cfg,
        body_ground_cfg,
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
    cfg.rewards["pose"].weight = 0.25

    # Upright orientation: kept modest (0.6) so standing still cannot farm a large
    # positive annuity that suppresses takeoff exploration.
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 0.6
    cfg.rewards["upright"].params["std"] = math.sqrt(0.12)

    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)

    # Keep foot_slip active at zero velocity command to suppress ground shuffling.
    cfg.rewards["foot_slip"].weight = -0.25
    cfg.rewards["foot_slip"].params["command_threshold"] = -1.0

    cfg.rewards.pop("soft_landing", None)

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # Stages 1–3 guide: stationary upright (amp=0) -> shallow bounce (18 mm) ->
    # deep countermovement (32 mm), annealed to 0 in Stage 4 for free jump cadence.
    cfg.rewards["bounce_target"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_bounce_target,
        weight=1.5,
        params={
            "stand_height": STAND_Z,
            "amplitude": 0.0,
            "freq_hz": 1.8,
            "z_std": 0.015,
            "xy_std": 0.08,
            "yaw_std": 0.40,
        },
    )

    # Simultaneous two-foot flight duration gated by upright + XY/yaw anchor + head/foot posture.
    cfg.rewards["air_time"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_anchored_air_time,
        weight=2.0,  # Ramps: 2 -> 10 (Stage 3) -> 12 (Stage 4+)
        params={
            "sensor_name": feet_ground_cfg.name,
            "threshold_min": 0.0,
            "threshold_max": 0.50,
            "min_com_z": 0.100,
            "xy_std": 0.08,
            "yaw_std": 0.40,
        },
    )

    # Airborne trunk height lift above STAND_Z (0.115 m), gated by anchor & posture.
    cfg.rewards["jump_height"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_anchored_height,
        weight=0.0,  # Ramps: 0 -> 8 (Stage 3) -> 12 (Stage 4) -> 18 -> 24 (Stage 5)
        params={
            "sensor_name": feet_ground_cfg.name,
            "stand_height": STAND_Z,
            "ref_lift": 0.03,
            "max_lift": 0.12,
            "xy_std": 0.08,
            "yaw_std": 0.40,
        },
    )

    # Virtual jump-rope metric: minimum ground clearance across BOTH foot sites while
    # airborne and soles stay flat (weight capped at 8.0 to prevent backward leg-fold hacks).
    cfg.rewards["feet_clearance"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_feet_clearance,
        weight=0.0,  # Ramps: 0 -> 3 (Stage 4) -> 5 -> 8 (Stage 5)
        params={
            "sensor_name": feet_ground_cfg.name,
            "min_com_z": 0.105,
            "ref_clearance": 0.04,
            "max_clearance": 0.15,
            "xy_std": 0.08,
            "yaw_std": 0.40,
            "asset_cfg": SceneEntityCfg("robot", site_names=tuple(site_names)),
        },
    )

    # Anchored upward velocity bootstrap strictly above 0.105 m (eliminates floor knee-bobbing).
    cfg.rewards["base_lin_vel_z"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_takeoff_velocity,
        weight=0.5,  # Ramps: 0.5 -> 1.5 (Stage 2) -> 3.5 (Stage 3) -> 3.0 (Stage 4+)
        params={
            "min_height": 0.105,
            "max_height": 0.22,
            "max_vz": 1.5,
            "xy_std": 0.08,
            "yaw_std": 0.40,
        },
    )

    # Asymmetric foot-air cost: enforces simultaneous two-foot takeoff and landing.
    cfg.rewards["single_foot_air"] = RewardTermCfg(
        func=microduck_mdp.single_foot_air_cost,
        weight=-2.0,
        params={"sensor_name": feet_ground_cfg.name},
    )

    # Strict spawn-spot position & heading anchors (intensified via curriculum).
    cfg.rewards["xy_pos_drift"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_xy_pos_drift_cost,
        weight=-4.0,  # Tightens: -4 -> -8 (Stage 4) -> -12 (Stage 5)
    )
    cfg.rewards["yaw_drift"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_yaw_drift_cost,
        weight=-1.0,  # Tightens: -1 -> -2.5 (Stage 4) -> -4.0 (Stage 5)
    )

    # Horizontal velocity penalty complements the position anchor to damp sway.
    cfg.rewards["base_xy_vel_penalty"] = RewardTermCfg(
        func=microduck_mdp.base_xy_velocity_penalty,
        weight=-1.2,
    )

    # Downward-only landing impact cost: softens harsh landing spikes without taxing push-off.
    cfg.rewards["landing_impact"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_landing_impact_cost,
        weight=0.0,  # Introduced post-discovery: 0 -> -0.10 (Stage 4) -> -0.25 (Stage 5)
        params={
            "sensor_name": feet_ground_cfg.name,
            "force_threshold": 22.0,
        },
    )

    # Deadzoned anti-back-arch head cost (0 within ±12°) & anti-fold sole cost (0 within 35°):
    # zero penalty during normal stance/toe-off, strong penalty against backward arching.
    cfg.rewards["head_backtilt"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_head_backtilt_cost,
        weight=-2.0,
    )
    cfg.rewards["foot_tilt"] = RewardTermCfg(
        func=microduck_mdp.vertical_jump_foot_tilt_cost,
        weight=-1.5,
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

    # Action smoothness starts light during skill discovery and tightens in Stages 4–5.
    cfg.rewards["action_rate_l2"].weight = -0.01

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
        params={"sensor_names": (feet_ground_cfg.name, body_ground_cfg.name)},
    )
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(45.0)
    # Deep countermovement reaches ~0.075–0.085 m trunk z; 0.060 m allows full crouch
    # while catching trunk collapse.
    cfg.terminations["base_too_low"] = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        time_out=False,
        params={"minimum_height": 0.060},
    )
    # Terminate immediately if trunk, hips, shins, or head touch the ground.
    cfg.terminations["body_ground_touch"] = TerminationTermCfg(
        func=microduck_mdp.vertical_jump_body_ground_touch,
        time_out=False,
        params={"sensor_name": body_ground_cfg.name},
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
    # Keep positive head_pose_tracking small (0.30) so standing still cannot farm a
    # large annuity; backward head arching is prevented by head_backtilt cost + posture gate.
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking,
        weight=0.30,
        params={"command_name": "head_pose", "std": HEAD_POSE_STD},
    )
    cfg.rewards["head_lateral_vel"] = RewardTermCfg(
        func=microduck_mdp.head_lateral_vel_l2,
        weight=-0.08,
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

    # === 5-STAGE CURRICULUM ===
    s2 = STAGE_2_ITER * NUM_STEPS_PER_ENV
    s3 = STAGE_3_ITER * NUM_STEPS_PER_ENV
    s4 = STAGE_4_ITER * NUM_STEPS_PER_ENV
    s5a = STAGE_5A_ITER * NUM_STEPS_PER_ENV
    s5b = STAGE_5B_ITER * NUM_STEPS_PER_ENV

    # Stage 1 -> 2 -> 3: stationary upright (0 mm) -> shallow bounce (18 mm) -> deep crouch (32 mm)
    cfg.curriculum["bounce_amplitude"] = CurriculumTermCfg(
        func=microduck_mdp.reward_param_curriculum,
        params={
            "reward_name": "bounce_target",
            "param_name": "amplitude",
            "stages": [
                {"step": 0,  "value": 0.000},
                {"step": s2, "value": 0.018},
                {"step": s3, "value": 0.032},
            ],
        },
    )
    # Anneal bounce_target out at Stage 4 so RL discovers its optimal free jump cadence.
    cfg.curriculum["bounce_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "bounce_target",
            "weight_stages": [
                {"step": 0,  "weight": 1.5},
                {"step": s3, "weight": 0.8},
                {"step": s4, "weight": 0.0},
            ],
        },
    )

    # Takeoff velocity bootstrap: gentle in Stage 1, ramps through bounce -> first liftoff.
    cfg.curriculum["takeoff_vel_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "base_lin_vel_z",
            "weight_stages": [
                {"step": 0,  "weight": 0.5},
                {"step": s2, "weight": 1.5},
                {"step": s3, "weight": 3.5},
                {"step": s4, "weight": 3.0},
            ],
        },
    )

    # Simultaneous two-foot air-time weight and minimum flight bonus threshold.
    cfg.curriculum["air_time_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "air_time",
            "weight_stages": [
                {"step": 0,  "weight": 2.0},
                {"step": s3, "weight": 10.0},
                {"step": s4, "weight": 12.0},
            ],
        },
    )
    cfg.curriculum["air_time_threshold"] = CurriculumTermCfg(
        func=microduck_mdp.reward_param_curriculum,
        params={
            "reward_name": "air_time",
            "param_name": "threshold_min",
            "stages": [
                {"step": 0,   "value": 0.00},
                {"step": s4,  "value": 0.05},
                {"step": s5a, "value": 0.10},
                {"step": s5b, "value": 0.14},
            ],
        },
    )

    # Trunk jump height lift (Stage 3 discovery -> Stage 4 steady -> Stage 5 peak height).
    cfg.curriculum["jump_height_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "jump_height",
            "weight_stages": [
                {"step": 0,   "weight": 0.0},
                {"step": s3,  "weight": 8.0},
                {"step": s4,  "weight": 12.0},
                {"step": s5a, "weight": 18.0},
                {"step": s5b, "weight": 24.0},
            ],
        },
    )

    # Virtual jump-rope minimum two-foot clearance (capped at 8.0 so flat-sole vertical
    # extension beats backward leg-folding).
    cfg.curriculum["feet_clearance_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "feet_clearance",
            "weight_stages": [
                {"step": 0,   "weight": 0.0},
                {"step": s4,  "weight": 3.0},
                {"step": s5a, "weight": 5.0},
                {"step": s5b, "weight": 8.0},
            ],
        },
    )

    # Synchronized multiplicative XY/yaw anchor gate tightening across all jump rewards:
    # 8 cm (discovery) -> 4.5 cm (Stage 4 steady) -> 3.0 cm (Stage 5 strict jump-rope spot).
    _anchored_terms = ("air_time", "jump_height", "feet_clearance", "base_lin_vel_z")
    cfg.curriculum["anchor_xy_std"] = CurriculumTermCfg(
        func=microduck_mdp.vertical_jump_multi_param_curriculum,
        params={
            "reward_names": _anchored_terms,
            "param_name": "xy_std",
            "stages": [
                {"step": 0,   "value": 0.080},
                {"step": s4,  "value": 0.045},
                {"step": s5a, "value": 0.030},
            ],
        },
    )
    cfg.curriculum["anchor_yaw_std"] = CurriculumTermCfg(
        func=microduck_mdp.vertical_jump_multi_param_curriculum,
        params={
            "reward_names": _anchored_terms,
            "param_name": "yaw_std",
            "stages": [
                {"step": 0,   "value": 0.40},
                {"step": s4,  "value": 0.25},
                {"step": s5a, "value": 0.18},
            ],
        },
    )

    # Additive XY/yaw drift penalties tighten alongside the multiplicative anchor gate.
    cfg.curriculum["xy_pos_drift_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "xy_pos_drift",
            "weight_stages": [
                {"step": 0,   "weight": -4.0},
                {"step": s4,  "weight": -8.0},
                {"step": s5a, "weight": -12.0},
            ],
        },
    )
    cfg.curriculum["yaw_drift_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "yaw_drift",
            "weight_stages": [
                {"step": 0,   "weight": -1.0},
                {"step": s4,  "weight": -2.5},
                {"step": s5a, "weight": -4.0},
            ],
        },
    )

    # Post-discovery landing shock softening & action smoothness schedules.
    cfg.curriculum["landing_impact_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "landing_impact",
            "weight_stages": [
                {"step": 0,   "weight": 0.0},
                {"step": s4,  "weight": -0.10},
                {"step": s5a, "weight": -0.25},
            ],
        },
    )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0,   "weight": -0.01},
                {"step": s3,  "weight": -0.02},
                {"step": s4,  "weight": -0.04},
                {"step": s5a, "weight": -0.06},
            ],
        },
    )

    # CoM randomization range curricula (tight early -> full ±5 mm in Stage 5).
    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0,   "range": 0.003},
                    {"step": s5a, "range": 0.005},
                ],
            },
        )
    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0,   "range": 0.003},
                    {"step": s5a, "range": 0.005},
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
        # Evaluate checkpoints at Stage 5 final targets and strict 3 cm anchor.
        cfg.rewards["bounce_target"].weight = 0.0
        cfg.rewards["air_time"].weight = 12.0
        cfg.rewards["air_time"].params["threshold_min"] = 0.14
        cfg.rewards["jump_height"].weight = 24.0
        cfg.rewards["feet_clearance"].weight = 8.0
        cfg.rewards["base_lin_vel_z"].weight = 3.0
        cfg.rewards["xy_pos_drift"].weight = -12.0
        cfg.rewards["yaw_drift"].weight = -4.0
        cfg.rewards["landing_impact"].weight = -0.25
        cfg.rewards["action_rate_l2"].weight = -0.06
        for _name in _anchored_terms:
            cfg.rewards[_name].params["xy_std"] = 0.030
            cfg.rewards[_name].params["yaw_std"] = 0.18
        for _cur_name in (
            "bounce_amplitude",
            "bounce_weight",
            "takeoff_vel_weight",
            "air_time_weight",
            "air_time_threshold",
            "jump_height_weight",
            "feet_clearance_weight",
            "anchor_xy_std",
            "anchor_yaw_std",
            "xy_pos_drift_weight",
            "yaw_drift_weight",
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

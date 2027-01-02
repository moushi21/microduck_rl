"""Configuration and MDP unit tests for Mjlab-VerticalJump-Flat-MicroDuck and its Backlash twin."""

import math
import re
from types import SimpleNamespace

import mujoco
import pytest
import torch

from mjlab_microduck.robot.microduck_constants import (
    BACKLASH_HOME_FRAME,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
    get_walk_backlash_spec,
    get_walk_spec,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_vertical_jump_env_cfg import (
    ALLOW_SOFT_NECK_PITCH,
    HEAD_BODY_NAMES,
    HEAD_POSE_STD,
    NUM_STEPS_PER_ENV,
    STAGE_2_ITER,
    STAGE_3_ITER,
    STAGE_4_ITER,
    STAGE_5_ITER,
    STAND_Z,
    MicroduckVerticalJumpRlCfg,
    make_microduck_vertical_jump_env_cfg,
)


def test_vertical_jump_obs_parity_with_velocity():
    """61D actor and 76D critic obs term order must match velocity env for ONNX hot-swap."""
    vj = make_microduck_vertical_jump_env_cfg()
    vel = make_microduck_velocity_env_cfg()
    for grp in ("actor", "critic"):
        assert list(vj.observations[grp].terms.keys()) == list(
            vel.observations[grp].terms.keys()
        ), f"Observation layout mismatch in group {grp}"


def test_vertical_jump_upstream_push_robot_is_removed():
    cfg = make_microduck_vertical_jump_env_cfg()
    assert "push_robot" not in cfg.events
    play_cfg = make_microduck_vertical_jump_env_cfg(play=True)
    assert "push_robot" not in play_cfg.events


def test_vertical_jump_bam_nan_guards_and_anchor_event_order():
    """Standalone env must wire BAM expansion, critic _safe guards, nan_state,
    and record_vertical_jump_anchor strictly AFTER reset_base."""
    cfg = make_microduck_vertical_jump_env_cfg()
    assert "expand_bam_friction_fields" in cfg.events
    event_keys = list(cfg.events.keys())
    assert "reset_base" in event_keys
    assert "record_vertical_jump_anchor" in event_keys
    assert event_keys.index("record_vertical_jump_anchor") > event_keys.index(
        "reset_base"
    )
    for name in ("foot_contact_forces", "foot_height", "foot_air_time"):
        assert cfg.observations["critic"].terms[name].func.__name__.endswith("_safe"), (
            f"critic/{name} is missing its NaN guard"
        )
    assert cfg.terminations["nan_state"].params.get("sensor_names") == (
        "feet_ground_contact",
    )
    assert "body_ground_touch" not in cfg.terminations
    # POMDP guard: never terminate on unobservable spawn XY displacement.
    assert "out_of_jump_bounds" not in cfg.terminations


def test_vertical_jump_reward_signs_and_discover_first_stage1():
    """Stage 1 must match Jump's proven takeoff discovery: full air_time/jump_height/takeoff_vel,
    no floor-bounce trap, minimal standing annuity (<= 1.0), and zero initial posture/anchor taxes."""
    cfg = make_microduck_vertical_jump_env_cfg()
    r = cfg.rewards
    assert STAND_Z == 0.115
    assert ALLOW_SOFT_NECK_PITCH is True
    assert HEAD_POSE_STD[0] > HEAD_POSE_STD[2]
    assert HEAD_POSE_STD[1] > HEAD_POSE_STD[3]
    assert r["head_pose_tracking"].params["std"] == HEAD_POSE_STD
    assert "bounce_target" not in r

    # Regression guard: minimal standing annuity (0.90/step) + full takeoff rewards from step 0.
    assert r["upright"].weight + r["pose"].weight + r["head_pose_tracking"].weight <= 1.0
    assert r["air_time"].weight >= 10.0
    assert r["jump_height"].weight >= 15.0
    assert r["jump_height"].weight > r["air_time"].weight
    assert r["base_lin_vel_z"].weight == 4.5
    assert r["base_lin_vel_z"].params["min_height"] == STAND_Z  # Blocks grounded knee-bobbing
    assert r["self_collisions"].weight <= -8.0  # Blocks face-to-feet midair folding
    assert r["action_rate_l2"].weight == -0.015  # Bounds 25 Hz jitter while leaving clean leaps free

    # Wide vertical-jump gates start ON at Step 0 (95%+ pass-through for true vertical
    # jumps, suppressing forward rabbit-sprinting early to eliminate Step 1k/2.2k cliffs).
    for term_name in (
        "air_time",
        "jump_height",
        "jump_apex_bonus",
        "feet_clearance",
        "base_lin_vel_z",
    ):
        assert r[term_name].params["xy_std"] == 0.0, term_name
        assert r[term_name].params["yaw_std"] == 0.0, term_name
        assert r[term_name].params["vel_std"] == 0.75, term_name
        assert r[term_name].params["yaw_vel_std"] == 2.5, term_name
        assert r[term_name].params["head_back_std"] == 1.00, term_name
        assert r[term_name].params["head_yaw_std"] == 0.80, term_name
        assert r[term_name].params["leg_sync_std"] == 1.50, term_name
        assert r[term_name].params["ready_min_s"] == 0.0, term_name
        assert r[term_name].params["ready_full_s"] == 0.0, term_name
        assert r[term_name].params["crouch_full_m"] == 0.0, term_name
    for term_name in ("air_time", "jump_height", "jump_apex_bonus", "feet_clearance"):
        assert r[term_name].params["foot_tilt_std"] == 1.00, term_name

    assert r["air_time"].func is microduck_mdp.vertical_jump_anchored_air_time
    assert r["jump_height"].func is microduck_mdp.vertical_jump_anchored_height
    assert r["jump_apex_bonus"].func is microduck_mdp.vertical_jump_apex_bonus
    assert "ascent_head_stretch" not in r  # Physics-aligned: no human-bias head-phase forcing
    assert r["feet_clearance"].func is microduck_mdp.vertical_jump_feet_clearance
    assert r["base_lin_vel_z"].func is microduck_mdp.vertical_jump_takeoff_velocity
    assert r["landing_impact"].func is microduck_mdp.vertical_jump_landing_impact_cost
    assert r["landing_relax"].func is microduck_mdp.vertical_jump_landing_relax_cost
    assert r["landing_relax"].params["max_vz"] == -0.02
    assert r["head_backtilt"].func is microduck_mdp.vertical_jump_head_backtilt_cost
    assert r["foot_tilt"].func is microduck_mdp.vertical_jump_foot_tilt_cost
    assert r["foot_tilt"].params["ground_deadzone"] == 0.035
    assert r["foot_tilt"].params["air_deadzone"] == 0.33
    assert r["head_lateral_vel"].func is microduck_mdp.head_lateral_vel_l2
    assert r["head_pitch_vel"].func is microduck_mdp.vertical_jump_head_pitch_vel_cost
    assert r["base_yaw_vel_penalty"].func is microduck_mdp.vertical_jump_yaw_vel_cost
    assert r["bilateral_leg_sync"].func is microduck_mdp.vertical_jump_bilateral_leg_sync_cost
    assert r["off_axis_joint_cost"].func is microduck_mdp.vertical_jump_off_axis_joint_cost
    # POMDP guard: no blind-position drift penalties that create stop-loss reset exploits.
    assert "xy_pos_drift" not in r
    assert "yaw_drift" not in r

    for pos_name in (
        "air_time",
        "jump_height",
        "base_lin_vel_z",
        "upright",
        "pose",
        "head_pose_tracking",
    ):
        assert r[pos_name].weight > 0.0, pos_name
    assert r["feet_clearance"].weight == 0.0
    assert r["jump_apex_bonus"].weight == 20.0
    assert r["jump_apex_bonus"].params["spring_boost"] == 0.0

    for cost_name in (
        "single_foot_air",
        "bilateral_leg_sync",
        "off_axis_joint_cost",
        "base_yaw_vel_penalty",
        "head_backtilt",
        "foot_tilt",
        "base_xy_vel_penalty",
        "termination_penalty",
        "action_rate_l2",
        "body_ang_vel",
        "angular_momentum",
        "foot_slip",
        "self_collisions",
        "dof_pos_limits",
    ):
        assert r[cost_name].weight < 0.0, cost_name
    assert r["single_foot_air"].weight == -0.5
    assert r["bilateral_leg_sync"].weight == -0.5
    assert r["off_axis_joint_cost"].weight == -0.5
    assert r["base_yaw_vel_penalty"].weight == -0.2
    assert r["head_backtilt"].weight == -0.5
    assert r["foot_tilt"].weight == -0.5
    for post_discovery_cost in (
        "head_lateral_vel",
        "head_pitch_vel",
        "landing_impact",
        "landing_relax",
    ):
        assert r[post_discovery_cost].weight == 0.0, post_discovery_cost
    assert r["foot_slip"].params["command_threshold"] < 0.0


def test_vertical_jump_five_stage_curriculum_alignment():
    """Curriculum stage-0 values match initial reward configs and progress cleanly across Stages 1-5."""
    cfg = make_microduck_vertical_jump_env_cfg()
    c = cfg.curriculum
    r = cfg.rewards

    assert 0 < STAGE_2_ITER < STAGE_3_ITER < STAGE_4_ITER < STAGE_5_ITER

    # Upright trunk-height focus across Stages 1-5:
    # jump_height (16->75, quad_scale=2.0, min_lift 0->22 mm) + smooth quadratic
    # jump_apex_bonus (20->180, min_peak 8->16 mm, spring_boost=0.0) dominate while
    # feet_clearance stays modest (0->6, quad_scale=1.0) to preserve straight-legged form.
    jh_stages = c["jump_height_weight"].params["weight_stages"]
    assert jh_stages[0]["weight"] == r["jump_height"].weight == 16.0
    assert jh_stages[-1]["weight"] == 75.0
    assert jh_stages[-1]["weight"] > jh_stages[1]["weight"] > jh_stages[0]["weight"]
    assert r["jump_height"].params["quad_scale"] == 2.0
    assert r["air_time"].params["quad_scale"] == 1.0
    assert r["feet_clearance"].params["quad_scale"] == 1.0
    assert r["feet_clearance"].params["min_com_z"] == pytest.approx(STAND_Z + 0.015)
    assert r["landing_impact"].params["force_threshold"] == 18.0

    ml_stages = c["jump_height_min_lift"].params["stages"]
    assert ml_stages == [
        {"step": 0, "value": 0.0},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.006},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.012},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.018},
        {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 0.022},
    ]

    apex_stages = c["jump_apex_bonus_weight"].params["weight_stages"]
    assert apex_stages[0]["weight"] == r["jump_apex_bonus"].weight == 20.0
    assert apex_stages[-1]["weight"] == 180.0
    assert c["jump_apex_min_peak"].params["stages"] == [
        {"step": 0, "value": 0.008},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.012},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.015},
        {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 0.016},
    ]
    assert "ascent_head_stretch_weight" not in c

    at_w_stages = c["air_time_weight"].params["weight_stages"]
    assert at_w_stages[0]["weight"] == 10.0 and at_w_stages[-1]["weight"] == 2.0

    at_stages = c["air_time_threshold"].params["stages"]
    assert at_stages == [
        {"step": 0, "value": 0.0},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.04},
        {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 0.06},
    ]

    fb_stages = c["air_time_flat_bonus"].params["stages"]
    assert fb_stages == [
        {"step": 0, "value": 0.20},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.05},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.0},
    ]

    fc_stages = c["feet_clearance_weight"].params["weight_stages"]
    assert fc_stages[0]["weight"] == r["feet_clearance"].weight == 0.0
    assert fc_stages[-1]["weight"] == 6.0
    assert fc_stages[-1]["weight"] > fc_stages[1]["weight"] > 0.0

    mc_stages = c["feet_clearance_min_clearance"].params["stages"]
    assert mc_stages == [
        {"step": 0, "value": 0.0},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.010},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.015},
    ]

    # Anti-pogo both-feet-grounded dwell gate matched to measured 0.128 s squat contact
    # (0 -> 0.08 -> 0.10 -> 0.12 s, min_s 0 -> 0.04 s) & flat-sole clean-crouch gate (0 -> 22 mm)
    rmin_stages = c["ready_gate_min_s"].params["stages"]
    assert rmin_stages == [
        {"step": 0, "value": 0.00},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.02},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.04},
    ]
    rfull_stages = c["ready_gate_full_s"].params["stages"]
    assert rfull_stages == [
        {"step": 0, "value": 0.00},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.08},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.10},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.12},
    ]
    cfull_stages = c["crouch_gate_full_m"].params["stages"]
    assert cfull_stages == [
        {"step": 0, "value": 0.000},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.008},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.014},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.018},
        {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 0.022},
    ]
    ls_stages = c["posture_leg_sync_std"].params["stages"]
    assert ls_stages == [
        {"step": 0, "value": 1.50},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.80},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.45},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.30},
    ]
    for cur_key in ("ready_gate_full_s", "crouch_gate_full_m", "posture_leg_sync_std"):
        assert set(c[cur_key].params["reward_names"]) == {
            "air_time",
            "jump_height",
            "jump_apex_bonus",
            "feet_clearance",
            "base_lin_vel_z",
        }

    # Posture gates start wide at Step 0 and tighten smoothly without Stage-1k/2.2k cliffs
    hb_stages = c["posture_head_back_std"].params["stages"]
    assert hb_stages == [
        {"step": 0, "value": 1.00},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.65},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.45},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.35},
    ]
    hy_stages = c["posture_head_yaw_std"].params["stages"]
    assert hy_stages == [
        {"step": 0, "value": 0.80},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.45},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.22},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.12},
    ]
    ft_stages = c["posture_foot_tilt_std"].params["stages"]
    assert ft_stages == [
        {"step": 0, "value": 1.00},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.70},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.50},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.40},
    ]

    # Observable 0.35 s EMA horizontal velocity gate starts wide at Step 0 -> 0.14 m/s
    vg_stages = c["vel_gate_std"].params["stages"]
    assert vg_stages == [
        {"step": 0, "value": 0.75},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 0.55},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.38},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.26},
        {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 0.14},
    ]

    # Observable instantaneous yaw-rate gate starts wide at Step 0 -> 1.1 rad/s
    yvg_stages = c["yaw_vel_gate_std"].params["stages"]
    assert yvg_stages == [
        {"step": 0, "value": 2.5},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "value": 2.0},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 1.6},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 1.3},
        {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 1.1},
    ]

    # POMDP guard: no unobservable anchor/drift curricula; in-place control is purely
    # observable via EMA vel_gate_std + yaw_vel_gate_std + velocity/sync costs.
    for removed_cur in (
        "anchor_xy_std",
        "anchor_yaw_std",
        "xy_pos_drift_weight",
        "yaw_drift_weight",
    ):
        assert removed_cur not in c, removed_cur

    for cur_name, rew_name in (
        ("single_foot_air_weight", "single_foot_air"),
        ("bilateral_leg_sync_weight", "bilateral_leg_sync"),
        ("off_axis_joint_weight", "off_axis_joint_cost"),
        ("base_yaw_vel_weight", "base_yaw_vel_penalty"),
        ("head_backtilt_weight", "head_backtilt"),
        ("foot_tilt_weight", "foot_tilt"),
        ("head_lateral_vel_weight", "head_lateral_vel"),
        ("head_pitch_vel_weight", "head_pitch_vel"),
        ("base_xy_vel_weight", "base_xy_vel_penalty"),
        ("termination_penalty_weight", "termination_penalty"),
        ("landing_impact_weight", "landing_impact"),
        ("landing_relax_weight", "landing_relax"),
        ("action_rate_weight", "action_rate_l2"),
    ):
        ws = c[cur_name].params["weight_stages"]
        assert ws[0]["weight"] == r[rew_name].weight
        assert all(s["weight"] <= 0.0 for s in ws), cur_name
        assert ws[-1]["weight"] < ws[0]["weight"], cur_name
    assert c["single_foot_air_weight"].params["weight_stages"][-1]["weight"] == -6.0
    assert c["bilateral_leg_sync_weight"].params["weight_stages"][-1]["weight"] == -2.5
    assert c["off_axis_joint_weight"].params["weight_stages"][-1]["weight"] == -2.4
    assert c["base_yaw_vel_weight"].params["weight_stages"][-1]["weight"] == -1.5
    assert c["head_pitch_vel_weight"].params["weight_stages"] == [
        {"step": 0, "weight": 0.0},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "weight": -0.005},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "weight": -0.010},
        {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "weight": -0.015},
    ]
    assert c["base_xy_vel_weight"].params["weight_stages"][-1]["weight"] == -8.0
    assert c["head_backtilt_weight"].params["weight_stages"][-1]["weight"] == -2.5
    assert c["foot_tilt_weight"].params["weight_stages"][-1]["weight"] == -3.5
    assert c["action_rate_weight"].params["weight_stages"][-1]["weight"] == -0.038
    assert c["landing_impact_weight"].params["weight_stages"][-1]["weight"] == -0.25
    assert c["landing_relax_weight"].params["weight_stages"] == [
        {"step": 0, "weight": 0.0},
        {"step": STAGE_2_ITER * NUM_STEPS_PER_ENV, "weight": -0.05},
        {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "weight": -0.10},
    ]
    assert c["termination_penalty_weight"].params["weight_stages"][-1]["weight"] == -400.0

    # Play mode evaluates directly at Stage 5 final targets
    play_cfg = make_microduck_vertical_jump_env_cfg(play=True)
    assert play_cfg.rewards["air_time"].weight == 2.0
    assert play_cfg.rewards["air_time"].params["flat_bonus"] == 0.0
    assert play_cfg.rewards["air_time"].params["threshold_min"] == 0.06
    assert play_cfg.rewards["jump_height"].weight == jh_stages[-1]["weight"]
    assert play_cfg.rewards["jump_height"].params["min_lift"] == 0.022
    assert play_cfg.rewards["jump_apex_bonus"].weight == apex_stages[-1]["weight"]
    assert play_cfg.rewards["jump_apex_bonus"].params["min_peak"] == 0.016
    assert play_cfg.rewards["feet_clearance"].weight == fc_stages[-1]["weight"]
    assert play_cfg.rewards["feet_clearance"].params["min_clearance"] == 0.015
    assert play_cfg.rewards["base_lin_vel_z"].weight == 4.5
    assert play_cfg.rewards["single_foot_air"].weight == -6.0
    assert play_cfg.rewards["bilateral_leg_sync"].weight == -2.5
    assert play_cfg.rewards["off_axis_joint_cost"].weight == -2.4
    assert play_cfg.rewards["base_yaw_vel_penalty"].weight == -1.5
    assert play_cfg.rewards["base_xy_vel_penalty"].weight == -8.0
    assert play_cfg.rewards["head_backtilt"].weight == -2.5
    assert play_cfg.rewards["foot_tilt"].weight == -3.5
    assert play_cfg.rewards["head_pitch_vel"].weight == -0.015
    assert play_cfg.rewards["action_rate_l2"].weight == -0.038
    assert play_cfg.rewards["landing_impact"].weight == -0.25
    assert play_cfg.rewards["landing_relax"].weight == -0.10
    assert play_cfg.rewards["termination_penalty"].weight == -400.0
    assert play_cfg.rewards["air_time"].params["xy_std"] == 0.0
    assert play_cfg.rewards["air_time"].params["yaw_std"] == 0.0
    assert play_cfg.rewards["air_time"].params["vel_std"] == 0.14
    assert play_cfg.rewards["air_time"].params["yaw_vel_std"] == 1.1
    assert play_cfg.rewards["air_time"].params["head_back_std"] == 0.35
    assert play_cfg.rewards["air_time"].params["head_yaw_std"] == 0.12
    assert play_cfg.rewards["air_time"].params["foot_tilt_std"] == 0.40
    assert play_cfg.rewards["air_time"].params["leg_sync_std"] == 0.30
    assert play_cfg.rewards["air_time"].params["ready_min_s"] == 0.04
    assert play_cfg.rewards["air_time"].params["ready_full_s"] == 0.12
    assert play_cfg.rewards["air_time"].params["crouch_full_m"] == 0.022
    assert play_cfg.rewards["jump_height"].params["ready_full_s"] == 0.12
    assert play_cfg.rewards["jump_apex_bonus"].params["crouch_full_m"] == 0.022
    assert play_cfg.rewards["base_lin_vel_z"].params["leg_sync_std"] == 0.30
    assert "landing_relax_weight" not in play_cfg.curriculum
    assert play_cfg.events["reset_base"].params["pose_range"]["x"] == (0.0, 0.0)
    assert play_cfg.events["reset_base"].params["pose_range"]["y"] == (0.0, 0.0)
    assert play_cfg.events["reset_base"].params["pose_range"]["yaw"] == (0.0, 0.0)


def test_vertical_jump_rl_cfg_and_task_registration():
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
    from mjlab_microduck.tasks import _BACKLASH_TASKS

    assert MicroduckVerticalJumpRlCfg.experiment_name == "vertical_jump"
    assert MicroduckVerticalJumpRlCfg.run_name == "vertical_jump"
    assert MicroduckVerticalJumpRlCfg.algorithm.symmetry_cfg is not None
    assert MicroduckVerticalJumpRlCfg.algorithm.entropy_coef == 0.005

    tasks = list_tasks()
    vj_tasks = [t for t in tasks if t.startswith("Mjlab-VerticalJump-")]
    assert sorted(vj_tasks) == [
        "Mjlab-VerticalJump-Flat-Backlash-MicroDuck",
        "Mjlab-VerticalJump-Flat-MicroDuck",
    ]

    rows = [r for r in _BACKLASH_TASKS if r[0].startswith("Mjlab-VerticalJump-")]
    assert len(rows) == 1
    task_id, make_fn, kw, rl_cfg, robot_cfg = rows[0]
    assert task_id == "Mjlab-VerticalJump-Flat-Backlash-MicroDuck"
    assert make_fn is make_microduck_vertical_jump_env_cfg
    assert kw == {}
    assert rl_cfg is MicroduckVerticalJumpRlCfg
    assert robot_cfg is MICRODUCK_WALK_BACKLASH_ROBOT_CFG

    for play in (False, True):
        reg_base = load_env_cfg("Mjlab-VerticalJump-Flat-MicroDuck", play=play)
        assert reg_base.scene.entities["robot"].spec_fn is get_walk_spec
        reg_bl = load_env_cfg("Mjlab-VerticalJump-Flat-Backlash-MicroDuck", play=play)
        assert reg_bl.scene.entities["robot"].spec_fn is get_walk_backlash_spec
    assert (
        load_rl_cfg("Mjlab-VerticalJump-Flat-Backlash-MicroDuck").experiment_name
        == "vertical_jump"
    )


def test_vertical_jump_backlash_variant_preserves_invariants():
    base_cfg = make_microduck_vertical_jump_env_cfg()
    bl_cfg = make_backlash_variant(
        make_microduck_vertical_jump_env_cfg(), MICRODUCK_WALK_BACKLASH_ROBOT_CFG
    )
    vel_cfg = make_microduck_velocity_env_cfg()

    assert bl_cfg.scene.entities["robot"] is MICRODUCK_WALK_BACKLASH_ROBOT_CFG
    assert bl_cfg.scene.entities["robot"].init_state is BACKLASH_HOME_FRAME

    for grp in ("actor", "critic"):
        assert list(bl_cfg.observations[grp].terms.keys()) == list(
            vel_cfg.observations[grp].terms.keys()
        )
        assert bl_cfg.observations[grp].terms["joint_pos"].func is (
            microduck_mdp.joint_pos_rel_backlash
        )
        assert bl_cfg.observations[grp].terms["joint_vel"].func is (
            microduck_mdp.joint_vel_rel_backlash
        )

    assert bl_cfg.observations["actor"].terms["joint_pos"].params["biased"] is True
    assert bl_cfg.observations["critic"].terms["joint_pos"].params["biased"] is False
    assert bl_cfg.rewards["dof_pos_limits"].params["asset_cfg"].joint_names == (
        r"^(?!passive_).*",
    )
    assert all(
        "_backlash" in p
        for p in bl_cfg.rewards["pose"].params["asset_cfg"].joint_names
    )
    assert base_cfg.rewards["pose"].params["asset_cfg"].joint_names != (
        bl_cfg.rewards["pose"].params["asset_cfg"].joint_names
    )


@pytest.mark.parametrize("spec_fn", [get_walk_spec, get_walk_backlash_spec])
def test_vertical_jump_selectors_resolve_on_walk_and_backlash_mjcf(spec_fn):
    model = spec_fn().compile()
    is_backlash = spec_fn is get_walk_backlash_spec

    articulated = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    servos = [n for n in articulated if re.match(r"^(?!passive_).*", n)]
    assert len(servos) == 14

    backlash_joints = [
        n for n in articulated if n.startswith("passive_") and n.endswith("_backlash")
    ]
    assert len(backlash_joints) == (14 if is_backlash else 0)

    bl_cfg = make_backlash_variant(
        make_microduck_vertical_jump_env_cfg(), MICRODUCK_WALK_BACKLASH_ROBOT_CFG
    )
    pose_pats = [
        re.compile(p) for p in bl_cfg.rewards["pose"].params["asset_cfg"].joint_names
    ]
    pose_matched = [n for n in articulated if any(p.match(n) for p in pose_pats)]
    assert len(pose_matched) == 10
    assert all(not n.startswith("passive_") for n in pose_matched)

    geom_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(model.ngeom)
    }
    assert {"left_foot_collision", "right_foot_collision"} <= geom_names

    site_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in range(model.nsite)
    }
    assert {"left_foot", "right_foot", "imu", "head_imu"} <= site_names

    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)
    ]
    assert "trunk_base" in body_names
    for pat in HEAD_BODY_NAMES:
        rx = re.compile(f"^{pat}$")
        assert any(b and rx.match(b) for b in body_names), f"Unmatched head body: {pat}"


# ── Minimal CPU mock env for VerticalJump MDP unit tests ─────────────────────


def _yaw_to_quat_wxyz(yaw_rad: float) -> list[float]:
    return [math.cos(yaw_rad * 0.5), 0.0, 0.0, math.sin(yaw_rad * 0.5)]


def _make_mock_vjump_env(
    air_times: list[tuple[float, float]],
    com_xyz: list[tuple[float, float, float]],
    yaws: list[float] | None = None,
    vz: list[float] | None = None,
    foot_z: list[tuple[float, float]] | None = None,
    foot_forces_z: list[tuple[float, float]] | None = None,
    ep_step: int = 25,
):
    n = len(air_times)
    yaws = yaws or [0.0] * n
    vz = vz or [0.0] * n
    foot_z = foot_z or [(0.0, 0.0)] * n
    foot_forces_z = foot_forces_z or [(3.6, 3.6)] * n

    pos_w = torch.tensor(com_xyz, dtype=torch.float32)
    quat_w = torch.tensor([_yaw_to_quat_wxyz(y) for y in yaws], dtype=torch.float32)

    lin_vel_w = torch.zeros(n, 3)
    lin_vel_w[:, 2] = torch.tensor(vz, dtype=torch.float32)

    g_b = torch.zeros(n, 3)
    g_b[:, 2] = -1.0

    site_pos_w = torch.zeros(n, 2, 3)
    for i, (zl, zr) in enumerate(foot_z):
        site_pos_w[i, 0, 2] = zl
        site_pos_w[i, 1, 2] = zr

    qpos = torch.zeros(n, 7)
    qpos[:, 0:3] = pos_w
    qpos[:, 3:7] = quat_w

    forces = torch.zeros(n, 2, 3)
    for i, (fl, fr) in enumerate(foot_forces_z):
        forces[i, 0, 2] = fl
        forces[i, 1, 2] = fr

    asset = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=pos_w,
            root_link_quat_w=quat_w,
            root_link_lin_vel_w=lin_vel_w,
            projected_gravity_b=g_b,
            site_pos_w=site_pos_w,
            indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7)),
            data=SimpleNamespace(qpos=qpos),
        )
    )
    sensor = SimpleNamespace(
        data=SimpleNamespace(
            current_air_time=torch.tensor(air_times, dtype=torch.float32),
            force=forces,
        )
    )
    terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))

    class _Scene:
        def __init__(self):
            self.terrain = terrain
            self._items = {"robot": asset, "feet_ground_contact": sensor}

        def __getitem__(self, key):
            return self._items[key]

    return SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        scene=_Scene(),
        episode_length_buf=torch.full((n,), ep_step, dtype=torch.long),
        extras={"log": {}},
    )


def test_mdp_record_anchor_from_fresh_qpos_and_drift_costs():
    """record_vertical_jump_anchor reads fresh qpos (even if xquat/xpos are stale),
    and drift costs / out-of-bounds termination measure displacement from that anchor."""
    env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.0, 0.0)],
        com_xyz=[(0.30, -0.20, 0.115), (0.0, 0.0, 0.115)],
        yaws=[0.5, 0.0],
        ep_step=25,
    )
    # Simulate stale root_link_pos_w before sim.forward() while qpos holds new spawn pose.
    env.scene["robot"].data.root_link_pos_w[0, :2] = torch.tensor([9.9, 9.9])
    microduck_mdp.record_vertical_jump_anchor(env, env_ids=torch.tensor([0, 1]))

    assert torch.allclose(env._vjump_anchor_xy[0], torch.tensor([0.30, -0.20]))
    assert torch.isclose(env._vjump_anchor_yaw[0], torch.tensor(0.5), atol=1e-5)

    # Now place env 0 exactly on its anchor, env 1 drifted 0.20 m (> 0.15 m) and yawed 0.3 rad.
    env.scene["robot"].data.root_link_pos_w[0, :2] = torch.tensor([0.30, -0.20])
    env.scene["robot"].data.root_link_pos_w[1, :2] = torch.tensor([0.20, 0.0])
    env.scene["robot"].data.root_link_quat_w[1] = torch.tensor(_yaw_to_quat_wxyz(0.3))

    xy_cost = microduck_mdp.vertical_jump_xy_pos_drift_cost(env)
    assert torch.isclose(xy_cost[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(xy_cost[1], torch.tensor(0.20 + 10.0 * 0.04), atol=1e-5)

    yaw_cost = microduck_mdp.vertical_jump_yaw_drift_cost(env)
    assert torch.isclose(yaw_cost[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(yaw_cost[1], torch.tensor(0.09), atol=1e-5)

    oob = microduck_mdp.vertical_jump_out_of_bounds(env, max_xy_drift=0.15)
    assert oob.tolist() == [False, True]

    # Settle gate suppresses out_of_bounds during initial 10 steps.
    env.episode_length_buf[:] = 5
    assert microduck_mdp.vertical_jump_out_of_bounds(env, max_xy_drift=0.15).tolist() == [
        False,
        False,
    ]


def test_mdp_anchored_jump_rewards_and_feet_clearance():
    """Jump height, air time, and two-foot minimum clearance require simultaneous flight,
    staying above crouch gate, and staying on the spawn anchor."""
    # env 0: grounded tiptoe at 0.145 m -> 0
    # env 1: airborne on anchor, trunk=0.145 m (+3cm), feet=(0.05, 0.04) -> min=0.04 m -> 1.0
    # env 2: airborne on anchor, tucked low trunk=0.095 m (<0.105) -> 0 (blocks tuck hack)
    # env 3: airborne drifted 0.06 m off anchor with xy_std=0.03 -> exp(-4) ≈ 0.0183
    env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.10, 0.12), (0.10, 0.10), (0.10, 0.10)],
        com_xyz=[
            (0.0, 0.0, 0.145),
            (0.0, 0.0, STAND_Z + 0.03),
            (0.0, 0.0, 0.095),
            (0.06, 0.0, STAND_Z + 0.03),
        ],
        foot_z=[(0.0, 0.0), (0.05, 0.04), (0.05, 0.05), (0.05, 0.04)],
        ep_step=25,
    )
    foot_cfg = SimpleNamespace(name="robot", site_ids=[0, 1])

    at = microduck_mdp.vertical_jump_anchored_air_time(
        env,
        sensor_name="feet_ground_contact",
        threshold_min=0.0,
        flat_bonus=0.0,
        ref_air=0.10,
        quad_scale=1.5,
        xy_std=0.03,
        yaw_std=0.18,
    )
    assert at[0].item() == 0.0
    assert torch.isclose(at[1], torch.tensor(2.5), atol=1e-5)  # 1.0 + 1.5 * 1.0^2
    assert at[2].item() == 0.0
    assert at[3].item() < 0.05  # Heavily suppressed by 3 cm anchor gate
    assert "Metrics/vjump_xy_drift_m" in env.extras["log"]
    assert "Metrics/vjump_yaw_drift_deg" in env.extras["log"]

    jh = microduck_mdp.vertical_jump_anchored_height(
        env,
        sensor_name="feet_ground_contact",
        stand_height=STAND_Z,
        min_lift=0.0,
        ref_lift=0.03,
        quad_scale=1.5,
        xy_std=0.03,
    )
    assert jh[0].item() == 0.0
    assert torch.isclose(jh[1], torch.tensor(2.5), atol=1e-5)  # 1.0 + 1.5 * 1.0^2
    assert jh[2].item() == 0.0
    assert torch.isclose(jh[3], torch.tensor(2.5 * math.exp(-4.0)), atol=1e-5)

    fc = microduck_mdp.vertical_jump_feet_clearance(
        env,
        sensor_name="feet_ground_contact",
        min_com_z=0.105,
        min_clearance=0.0,
        ref_clearance=0.04,
        quad_scale=1.5,
        xy_std=0.03,
        asset_cfg=foot_cfg,
    )
    assert fc[0].item() == 0.0
    assert torch.isclose(fc[1], torch.tensor(2.5), atol=1e-5)
    assert fc[2].item() == 0.0
    assert torch.isclose(fc[3], torch.tensor(2.5 * math.exp(-4.0)), atol=1e-5)

    # Tiptoe-vibration regression guard: Stage-3+ cutoffs give strictly 0 to 1.1 cm / 0.06 s
    # micro-hops while still logging raw height & paying superlinear rewards on deep leaps.
    tiptoe_env = _make_mock_vjump_env(
        air_times=[(0.06, 0.06), (0.20, 0.20)],
        com_xyz=[(0.0, 0.0, STAND_Z + 0.011), (0.0, 0.0, STAND_Z + 0.050)],
        foot_z=[(0.012, 0.012), (0.060, 0.060)],
        ep_step=25,
    )
    at_s3 = microduck_mdp.vertical_jump_anchored_air_time(
        tiptoe_env, sensor_name="feet_ground_contact", threshold_min=0.07, flat_bonus=0.0, xy_std=0.25
    )
    jh_s3 = microduck_mdp.vertical_jump_anchored_height(
        tiptoe_env, sensor_name="feet_ground_contact", stand_height=STAND_Z, min_lift=0.012, xy_std=0.25
    )
    fc_s3 = microduck_mdp.vertical_jump_feet_clearance(
        tiptoe_env,
        sensor_name="feet_ground_contact",
        min_clearance=0.012,
        xy_std=0.25,
        asset_cfg=foot_cfg,
    )
    assert at_s3[0].item() == 0.0 and at_s3[1].item() > 2.5
    assert jh_s3[0].item() == 0.0 and jh_s3[1].item() > 2.0
    assert fc_s3[0].item() == 0.0 and fc_s3[1].item() > 2.5
    # Raw metrics stay un-thresholded for apples-to-apples W&B run comparisons.
    assert torch.isclose(tiptoe_env.extras["log"]["Metrics/jump_lift_max"], torch.tensor(0.050), atol=1e-5)
    assert torch.isclose(
        tiptoe_env.extras["log"]["Metrics/vjump_foot_clearance_max"], torch.tensor(0.060), atol=1e-5
    )

    # Horizontal velocity EMA gate test:
    # env 0 oscillates -0.22 <-> +0.22 m/s (deep vertical crouch recoil) -> EMA ~0 -> >95% gate!
    # env 1 hops forward at sustained +0.50 m/s (rabbit-hop) -> EMA ~0.50 -> crushed (<0.01)!
    vel_env = _make_mock_vjump_env(
        air_times=[(0.12, 0.12), (0.12, 0.12)],
        com_xyz=[(0.0, 0.0, STAND_Z + 0.04), (0.0, 0.0, STAND_Z + 0.04)],
        ep_step=25,
    )
    vel_env.common_step_counter = 0
    for step in range(40):
        vel_env.common_step_counter = step
        osc_vx = 0.22 if (step // 4) % 2 == 0 else -0.22
        vel_env.scene["robot"].data.root_link_lin_vel_w[0, :2] = torch.tensor([osc_vx, 0.0])
        vel_env.scene["robot"].data.root_link_lin_vel_w[1, :2] = torch.tensor([0.50, 0.0])
        # Calling multiple times on the same step must update EMA only once!
        _ = microduck_mdp._vjump_vel_gate(vel_env, vel_env.scene["robot"], vel_std=0.18)
        g = microduck_mdp._vjump_vel_gate(vel_env, vel_env.scene["robot"], vel_std=0.18)
    assert g[0].item() > 0.90  # Symmetric crouch recoil cancels in 0.35 s EMA!
    assert g[1].item() < 0.01  # Sustained 0.50 m/s rabbit-hop is crushed!


def test_mdp_bounce_target_and_landing_impact_and_multi_curriculum():
    """Bounce tracks STAND_Z when amp=0; landing impact taxes ONLY descending spikes (>22 N);
    multi-param curriculum updates all anchored rewards in lockstep."""
    # env 0: descending hard landing (total Fz = 32 N > 22 N, vz = -0.5) -> ((32-22)/10)^2 = 1.0
    # env 1: explosive upward push-off (total Fz = 32 N, vz = +0.5) -> 0.0 (never taxes takeoff!)
    # env 2: gentle landing (total Fz = 16 N <= 22 N, vz = -0.3) -> 0.0
    env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        com_xyz=[(0.0, 0.0, STAND_Z), (0.0, 0.0, STAND_Z), (0.0, 0.0, STAND_Z)],
        vz=[-0.5, 0.5, -0.3],
        foot_forces_z=[(16.0, 16.0), (16.0, 16.0), (8.0, 8.0)],
        ep_step=25,
    )
    impact = microduck_mdp.vertical_jump_landing_impact_cost(
        env, sensor_name="feet_ground_contact", force_threshold=22.0
    )
    assert torch.isclose(impact[0], torch.tensor(1.0), atol=1e-5)
    assert impact[1].item() == 0.0
    assert impact[2].item() == 0.0

    # Stage 1 (amplitude=0.0): exact STAND_Z upright on anchor scores 1.0
    b = microduck_mdp.vertical_jump_bounce_target(
        env, stand_height=STAND_Z, amplitude=0.0, xy_std=0.08
    )
    assert torch.allclose(b, torch.ones(3), atol=1e-5)

    # Multi-param curriculum updates all reward terms together
    terms = {n: SimpleNamespace(params={"xy_std": 0.08}) for n in ("air_time", "jump_height")}
    cur_env = SimpleNamespace(
        device="cpu",
        common_step_counter=STAGE_5_ITER * NUM_STEPS_PER_ENV,
        reward_manager=SimpleNamespace(get_term_cfg=lambda name: terms[name]),
    )
    out = microduck_mdp.vertical_jump_multi_param_curriculum(
        cur_env,
        env_ids=torch.tensor([0]),
        reward_names=("air_time", "jump_height"),
        param_name="xy_std",
        stages=[
            {"step": 0, "value": 0.0},
            {"step": STAGE_3_ITER * NUM_STEPS_PER_ENV, "value": 0.060},
            {"step": STAGE_4_ITER * NUM_STEPS_PER_ENV, "value": 0.035},
            {"step": STAGE_5_ITER * NUM_STEPS_PER_ENV, "value": 0.030},
        ],
    )
    assert terms["air_time"].params["xy_std"] == 0.030
    assert terms["jump_height"].params["xy_std"] == 0.030
    assert torch.isclose(out, torch.tensor([0.030]))


def test_mdp_head_backtilt_and_foot_tilt_block_arch_hack():
    """Signed head pitch window [-25°, +35°] leaves crouch-nod (+30°) and upward takeoff
    swing (-20°) strictly free (0 cost & 1.0 gate), while blocking BOTH 90° backward head
    arch AND 130° forward face-to-feet folding."""
    s2 = math.sqrt(0.5)
    head_level = [s2, 0.0, -s2, 0.0]
    # Natural 30-deg crouch forward nod (inside [-25°, +35°]): ry(-90° + 30° = -60°)
    head_nod_30 = [math.cos(math.radians(-30.0)), 0.0, math.sin(math.radians(-30.0)), 0.0]
    # Natural 20-deg upward takeoff swing (inside [-25°, +35°]): ry(-90° - 20° = -110°)
    head_swing_up_20 = [math.cos(math.radians(-55.0)), 0.0, math.sin(math.radians(-55.0)), 0.0]
    # Backward 90-deg head arch (beak straight UP): pitch = -90°
    head_arched_90 = [0.0, 0.0, -1.0, 0.0]
    # Extreme 130-deg forward face-to-feet fold (Run 8 Frame 5): half-angle = +20° -> pitch = +130°
    head_fold_130 = [math.cos(math.radians(20.0)), 0.0, math.sin(math.radians(20.0)), 0.0]
    foot_flat = [1.0, 0.0, 0.0, 0.0]
    foot_toeoff_45 = [math.cos(math.radians(22.5)), 0.0, math.sin(math.radians(22.5)), 0.0]
    foot_vertical = [s2, 0.0, s2, 0.0]

    env = _make_mock_vjump_env(
        air_times=[(0.10, 0.10)] * 5,
        com_xyz=[(0.0, 0.0, STAND_Z + 0.03)] * 5,
        ep_step=25,
    )
    site_quats = torch.tensor(
        [
            [foot_toeoff_45, foot_toeoff_45, head_nod_30],
            [foot_flat, foot_flat, head_arched_90],
            [foot_vertical, foot_vertical, head_level],
            [foot_flat, foot_flat, head_fold_130],
            [foot_toeoff_45, foot_toeoff_45, head_swing_up_20],
        ],
        dtype=torch.float32,
    )
    env.scene["robot"].data.site_quat_w = site_quats
    env.scene["robot"].site_name_to_id = {"left_foot": 0, "right_foot": 1, "head_imu": 2}

    head_cost = microduck_mdp.vertical_jump_head_backtilt_cost(env)
    assert torch.isclose(head_cost[0], torch.tensor(0.0), atol=1e-5)  # +30° crouch nod is free!
    assert torch.isclose(head_cost[4], torch.tensor(0.0), atol=1e-5)  # -20° takeoff swing-up is free!
    assert head_cost[1].item() > 2.2  # Strong penalty on -90° backward arch
    assert torch.isclose(head_cost[2], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(head_cost[3], torch.tensor(3.0), atol=1e-5)  # Capped cleanly at 3.0 (+130°)

    foot_cost = microduck_mdp.vertical_jump_foot_tilt_cost(env)
    assert torch.isclose(foot_cost[0], torch.tensor(0.0), atol=1e-5)  # 45° toe-off inside 48° deadzone!
    assert torch.isclose(foot_cost[1], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(foot_cost[2], torch.tensor(1.34), atol=1e-4)  # 2 * (1.0 - 0.33)
    assert torch.isclose(foot_cost[3], torch.tensor(0.0), atol=1e-5)

    jh = microduck_mdp.vertical_jump_anchored_height(
        env, sensor_name="feet_ground_contact", stand_height=STAND_Z, ref_lift=0.03, quad_scale=1.0
    )
    assert torch.isclose(jh[0], torch.tensor(2.0), atol=1e-5)
    assert torch.isclose(jh[4], torch.tensor(2.0), atol=1e-5)
    assert jh[1].item() < 0.02  # Head back-arch (-90°) crushes >99% of jump height reward
    assert jh[2].item() < 0.01  # Backward leg fold crushes jump height reward
    assert jh[3].item() < 0.01  # 130-deg forward face-to-feet fold crushes jump height reward!


def test_mdp_anti_twist_yaw_gate_bilateral_sync_and_off_axis_lock():
    """Verify yaw-rate gate/cost, bilateral leg synchronization (opposite-sign L/R frames),
    non-saturating L1+L2 off-axis lock, and multiplicative head_yaw front-facing gate."""
    joint_names = [
        "left_hip_yaw",
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee",
        "left_ankle",
        "neck_pitch",
        "head_pitch",
        "head_yaw",
        "head_roll",
        "right_hip_yaw",
        "right_hip_roll",
        "right_hip_pitch",
        "right_knee",
        "right_ankle",
    ]
    env = _make_mock_vjump_env(
        air_times=[(0.12, 0.12), (0.12, 0.12)],
        com_xyz=[(0.0, 0.0, STAND_Z + 0.03), (0.0, 0.0, STAND_Z + 0.03)],
        foot_z=[(0.04, 0.04), (0.06, 0.02)],
        ep_step=25,
    )
    ang_vel = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.0, 1.5]], dtype=torch.float32)
    q_def = torch.zeros(2, len(joint_names), dtype=torch.float32)
    q_pos = torch.zeros(2, len(joint_names), dtype=torch.float32)
    # env 0: symmetric crouch (+0.4 on left, -0.4 on right) + gentle neck_pitch/head_pitch nod
    q_pos[0, [2, 3, 4]] = torch.tensor([0.4, -0.6, 0.3])
    q_pos[0, [11, 12, 13]] = torch.tensor([-0.4, 0.6, -0.3])
    q_pos[0, [5, 6]] = torch.tensor([-0.45, 0.30])
    # env 1: scissor kick + splayed hips (26 deg = 0.45 rad) + 80 deg (1.40 rad) sideways head_yaw
    q_pos[1, [2, 3, 4]] = torch.tensor([0.5, 0.5, 0.5])
    q_pos[1, [11, 12, 13]] = torch.tensor([0.5, 0.5, 0.5])
    q_pos[1, [0, 9, 7]] = torch.tensor([0.45, -0.45, 1.40])

    robot = env.scene["robot"]
    robot.data.root_link_ang_vel_w = ang_vel
    robot.data.joint_pos = q_pos
    robot.data.default_joint_pos = q_def
    robot.find_joints = lambda pat: (
        [i for i, n in enumerate(joint_names) if re.match(pat, n)],
        [n for n in joint_names if re.match(pat, n)],
    )

    # Yaw-rate gate & cost
    yaw_cost = microduck_mdp.vertical_jump_yaw_vel_cost(env)
    assert torch.isclose(yaw_cost[0], torch.tensor(0.01), atol=1e-5)
    assert torch.isclose(yaw_cost[1], torch.tensor(2.25), atol=1e-5)
    assert "Metrics/vjump_yaw_rate_rads" in env.extras["log"]

    jh = microduck_mdp.vertical_jump_anchored_height(
        env,
        sensor_name="feet_ground_contact",
        stand_height=STAND_Z,
        ref_lift=0.03,
        quad_scale=1.0,
        yaw_vel_std=0.5,
    )
    assert jh[0].item() > 1.90
    assert jh[1].item() < 0.001

    # Front-facing head_yaw gate crushes 80-deg sideways head even at zero yaw rate!
    robot.data.root_link_ang_vel_w[1, 2] = 0.0
    jh_yaw_gated = microduck_mdp.vertical_jump_anchored_height(
        env,
        sensor_name="feet_ground_contact",
        stand_height=STAND_Z,
        ref_lift=0.03,
        quad_scale=1.0,
        head_yaw_std=0.12,
    )
    assert torch.isclose(jh_yaw_gated[0], torch.tensor(2.0), atol=1e-5)
    assert jh_yaw_gated[1].item() < 1e-4  # 80° head_yaw loses >99.99% of jump reward!

    # Bilateral leg sync cost (capped cleanly at 2.0)
    sync_cost = microduck_mdp.vertical_jump_bilateral_leg_sync_cost(env)
    assert torch.isclose(sync_cost[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(sync_cost[1], torch.tensor(2.0), atol=1e-5)
    assert "Metrics/vjump_leg_asym_rad" in env.extras["log"]
    assert "Metrics/vjump_foot_z_diff_m" in env.extras["log"]

    # Non-saturating L1+L2 off-axis lock: 80° head_yaw + 26° hip_yaw stays well below cap 8.0
    # and maintains a strict positive slope pulling head_yaw back toward 0°.
    off_cost_80 = microduck_mdp.vertical_jump_off_axis_joint_cost(env)
    assert torch.isclose(off_cost_80[0], torch.tensor(0.0), atol=1e-6)
    assert 3.0 < off_cost_80[1].item() < 4.5
    robot.data.joint_pos[1, 7] = 0.70  # Turning head halfway back reduces cost strictly!
    off_cost_40 = microduck_mdp.vertical_jump_off_axis_joint_cost(env)
    assert off_cost_40[1].item() < off_cost_80[1].item() - 1.0
    assert "Metrics/vjump_hip_yaw_deg" in env.extras["log"]
    assert "Metrics/vjump_hip_roll_deg" in env.extras["log"]
    assert "Metrics/vjump_head_yaw_deg" in env.extras["log"]

    # Outward 25-deg hip_roll splay (tilts soles onto inner edges) gets strongly penalized (>3.5)
    robot.data.joint_pos[1, :] = 0.0
    robot.data.joint_pos[1, [1, 10]] = torch.tensor([0.436, -0.436])
    roll_cost = microduck_mdp.vertical_jump_off_axis_joint_cost(env)
    assert roll_cost[1].item() > 3.5
    assert env.extras["log"]["Metrics/vjump_hip_roll_deg"].item() > 10.0

    # Verify tight cap on yaw_vel (4.0) under extreme spin
    robot.data.root_link_ang_vel_w[1, 2] = 5.0
    assert torch.isclose(microduck_mdp.vertical_jump_yaw_vel_cost(env)[1], torch.tensor(4.0))


def test_mdp_vertical_jump_apex_bonus_rewards_deep_leaps_on_landing():
    """One-shot apex landing bonus pays 0 while airborne or below min_peak, pays >10x more
    for a 6 cm deep jump than a 2 cm hop on clean landing, and resets cleanly on reset."""
    # env 0: shallow 2.0 cm hop (excess 0.5 cm above 1.5 cm min_peak)
    # env 1: deep 6.0 cm leap (excess 4.5 cm above 1.5 cm min_peak)
    # env 2: tiny 1.0 cm micro-bounce (below 1.5 cm min_peak -> 0.0)
    env = _make_mock_vjump_env(
        air_times=[(0.04, 0.04), (0.04, 0.04), (0.04, 0.04)],
        com_xyz=[
            (0.0, 0.0, STAND_Z + 0.015),
            (0.0, 0.0, STAND_Z + 0.030),
            (0.0, 0.0, STAND_Z + 0.010),
        ],
        ep_step=25,
    )
    # Step 1 (rising): still airborne -> 0 bonus
    b1 = microduck_mdp.vertical_jump_apex_bonus(
        env, sensor_name="feet_ground_contact", stand_height=STAND_Z, min_peak=0.015, ref_peak=0.03
    )
    assert torch.allclose(b1, torch.zeros(3))

    # Step 2 (apex): peak lift recorded -> still airborne -> 0 bonus
    env.scene["robot"].data.root_link_pos_w[:, 2] = torch.tensor(
        [STAND_Z + 0.020, STAND_Z + 0.060, STAND_Z + 0.010]
    )
    b2 = microduck_mdp.vertical_jump_apex_bonus(
        env, sensor_name="feet_ground_contact", stand_height=STAND_Z, min_peak=0.015, ref_peak=0.03
    )
    assert torch.allclose(b2, torch.zeros(3))

    # Step 3 (landing): both feet back on floor -> one-shot apex bonus fires!
    env.scene["feet_ground_contact"].data.current_air_time[:] = 0.0
    env.scene["robot"].data.root_link_pos_w[:, 2] = STAND_Z
    b3 = microduck_mdp.vertical_jump_apex_bonus(
        env, sensor_name="feet_ground_contact", stand_height=STAND_Z, min_peak=0.015, ref_peak=0.03
    )
    assert b3[2].item() == 0.0  # Below 1.5 cm cutoff -> strictly 0
    assert b3[1].item() > 35.0 * b3[0].item()  # Smooth quadratic 6 cm jump earns >35x a 2 cm hop!
    assert torch.isclose(b3[1], torch.tensor(0.5 * 1.5 + 2.0 * (1.5**2)), atol=1e-5)
    assert "Metrics/vjump_peak_lift_m" in env.extras["log"]
    assert env.extras["log"]["Metrics/vjump_peak_lift_m"].item() > 0.025

    # Step 4 (staying grounded): bonus must NOT repeat!
    b4 = microduck_mdp.vertical_jump_apex_bonus(
        env, sensor_name="feet_ground_contact", stand_height=STAND_Z, min_peak=0.015, ref_peak=0.03
    )
    assert torch.allclose(b4, torch.zeros(3))

    # Reset clears in-flight state cleanly
    env._vjump_in_flight[:] = True
    env._vjump_peak_lift[:] = 0.08
    microduck_mdp.record_vertical_jump_anchor(env, env_ids=torch.tensor([0, 1, 2]))
    assert not env._vjump_in_flight.any()
    assert torch.allclose(env._vjump_peak_lift, torch.zeros(3))


def test_mdp_kinetic_chain_spring_loading_and_ascent_head_stretch():
    """Verify clean head window [-28°, +35°] blocks Run 16 Frame-6 skyward head-throw (-70°)
    while keeping -25° upward stretch free, and verify spring_boost=0.0 gives pure peak-height
    scoring (no crouch-multiplier hack) while still logging crouch depth."""
    head_back_25 = [math.cos(math.radians(-57.5)), 0.0, math.sin(math.radians(-57.5)), 0.0]
    head_sky_70 = [math.cos(math.radians(-80.0)), 0.0, math.sin(math.radians(-80.0)), 0.0]
    head_up_18 = [math.cos(math.radians(-54.0)), 0.0, math.sin(math.radians(-54.0)), 0.0]
    head_down_25 = [math.cos(math.radians(-32.5)), 0.0, math.sin(math.radians(-32.5)), 0.0]
    foot_flat = [1.0, 0.0, 0.0, 0.0]

    # env 0: -25° clean upward head stretch + 3 cm crouch -> 5 cm peak
    # env 1: -70° skyward head-throw (Frame 6 hack) + 0 crouch -> 5 cm peak
    env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.0, 0.0)],
        com_xyz=[(0.0, 0.0, STAND_Z - 0.030), (0.0, 0.0, STAND_Z)],
        vz=[0.0, 0.0],
        ep_step=25,
    )
    env.scene["robot"].site_name_to_id = {"left_foot": 0, "right_foot": 1, "head_imu": 2}
    env.scene["robot"].data.site_quat_w = torch.tensor(
        [
            [foot_flat, foot_flat, head_back_25],
            [foot_flat, foot_flat, head_sky_70],
        ],
        dtype=torch.float32,
    )

    # -25° natural stretch is strictly free (0.0); -70° skyward head-throw is strongly penalized!
    h_cost = microduck_mdp.vertical_jump_head_backtilt_cost(env)
    assert torch.isclose(h_cost[0], torch.tensor(0.0), atol=1e-5)
    assert h_cost[1].item() > 1.5

    # With spring_boost=0.0 (Run 17 default), crouch depth is logged but adds ZERO multiplier hack.
    env.scene["robot"].data.site_quat_w = torch.tensor(
        [
            [foot_flat, foot_flat, head_back_25],
            [foot_flat, foot_flat, head_down_25],
        ],
        dtype=torch.float32,
    )
    b_ground = microduck_mdp.vertical_jump_apex_bonus(
        env,
        sensor_name="feet_ground_contact",
        stand_height=STAND_Z,
        min_peak=0.015,
        spring_boost=0.0,
    )
    assert torch.allclose(b_ground, torch.zeros(2))
    assert torch.isclose(env._vjump_spring_load[0], torch.tensor(1.0), atol=1e-5)
    assert env._vjump_spring_load[1].item() == 0.0

    # Step 2 (ascent + apex at 5 cm)
    env.scene["feet_ground_contact"].data.current_air_time[:] = 0.06
    env.scene["robot"].data.root_link_pos_w[:, 2] = STAND_Z + 0.050
    env.scene["robot"].data.root_link_lin_vel_w[:, 2] = 0.8
    env.scene["robot"].data.site_quat_w = torch.tensor(
        [
            [foot_flat, foot_flat, head_up_18],
            [foot_flat, foot_flat, head_down_25],
        ],
        dtype=torch.float32,
    )
    _ = microduck_mdp.vertical_jump_apex_bonus(
        env,
        sensor_name="feet_ground_contact",
        stand_height=STAND_Z,
        min_peak=0.015,
        spring_boost=0.0,
    )

    # Step 3 (clean landing): equal 5 cm peak -> equal apex bonus (1.0x ratio, zero crouch hack!)
    env.scene["feet_ground_contact"].data.current_air_time[:] = 0.0
    env.scene["robot"].data.root_link_pos_w[:, 2] = STAND_Z
    env.scene["robot"].data.root_link_lin_vel_w[:, 2] = 0.0
    b_land = microduck_mdp.vertical_jump_apex_bonus(
        env,
        sensor_name="feet_ground_contact",
        stand_height=STAND_Z,
        min_peak=0.015,
        spring_boost=0.0,
    )
    assert torch.isclose(b_land[0] / b_land[1], torch.tensor(1.0), atol=1e-4)
    assert "Metrics/vjump_crouch_depth_m" in env.extras["log"]
    assert "Metrics/vjump_head_pitch_crouch_deg" in env.extras["log"]


def test_mdp_anti_pogo_both_feet_skip_block_crouch_and_sync_gates():
    """Verify all Run 23 anti-hack guarantees in lockstep across all 5 jump rewards:
    1) Rapid 0.10 s stiff pogo earns strictly 0.0.
    2) Alternating single-foot skip (>= 2 steps = 40 ms on 1 foot) wipes ground_steps &
       clean_crouch_m to 0 -> strictly 0.0 (closes Run 22 single-foot skip loophole!).
    3) 1-step (20 ms) liftoff stagger grace preserves 100% credit for symmetric two-foot jumps.
    4) Clean 0.28 s both-feet 18 mm squat earns 1.0x vs stiff 0 mm hop's 0.25x crouch floor.
    5) Fake crouch (tilted trunk > 20 deg) is NOT credited to clean_crouch_m.
    6) Multiplicative leg_sync_std=0.30 crushes scissored midair legs by >95% while passing
       symmetric legs at 100%."""
    # env 0: rapid 0.10 s pogo (5 grounded steps -> < 0.12 s -> 0.0)
    # env 1: single-foot skip (12 steps grounded, then 2 steps single-foot -> wiped to 0.0!)
    # env 2: clean two-foot 0.28 s dwell + 18 mm upright crouch + 1-step liftoff grace -> 1.0!
    # env 3: stiff 0.28 s dwell + 0 mm crouch (or tilted fake crouch) -> 0.25x crouch floor!
    env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0)] * 4,
        com_xyz=[(0.0, 0.0, STAND_Z)] * 4,
        vz=[0.0] * 4,
        foot_z=[(0.0, 0.0)] * 4,
        ep_step=25,
    )
    foot_cfg = SimpleNamespace(name="robot", site_ids=[0, 1])
    env.common_step_counter = 0

    for step in range(1, 16):
        env.common_step_counter = step
        # Reset air times to both_grounded by default
        env.scene["feet_ground_contact"].data.current_air_time[:] = 0.0
        env.scene["robot"].data.root_link_pos_w[:, 2] = STAND_Z
        env.scene["robot"].data.projected_gravity_b[:, :] = torch.tensor([0.0, 0.0, -1.0])

        # env 2 does a clean 20 mm upright two-foot squat during steps 5..10
        if 5 <= step <= 10:
            env.scene["robot"].data.root_link_pos_w[2, 2] = STAND_Z - 0.020
            # env 3 tries a FAKE crouch while pitched 30 deg forward (g_x = 0.5 -> g_xy^2=0.25 > 0.12)
            env.scene["robot"].data.root_link_pos_w[3, 2] = STAND_Z - 0.025
            env.scene["robot"].data.projected_gravity_b[3] = torch.tensor([0.5, 0.0, -0.866])

        # env 0 jumps early at step 6 (5 grounded steps = 0.10 s < 0.12 s -> 0.0!)
        if step == 6:
            env.scene["feet_ground_contact"].data.current_air_time[0] = torch.tensor([0.04, 0.04])
            env.scene["robot"].data.root_link_pos_w[0, 2] = STAND_Z + 0.045
            jh0 = microduck_mdp.vertical_jump_anchored_height(
                env, sensor_name="feet_ground_contact", ready_min_s=0.12, ready_full_s=0.28, crouch_full_m=0.018
            )
            assert jh0[0].item() == 0.0
        elif step in (13, 14):
            # env 1 stands on 1 foot for 2 consecutive steps (40 ms skip -> wipes counters!)
            env.scene["feet_ground_contact"].data.current_air_time[1] = torch.tensor([0.04, 0.0])
            microduck_mdp._vjump_update_cadence_state(env, "feet_ground_contact")
        elif step == 15:
            # env 2 has 14 both_grounded steps (0.28 s) and 1-step liftoff stagger (20 ms grace!)
            env.scene["feet_ground_contact"].data.current_air_time[2] = torch.tensor([0.02, 0.0])
            microduck_mdp._vjump_update_cadence_state(env, "feet_ground_contact")
        else:
            microduck_mdp._vjump_update_cadence_state(env, "feet_ground_contact")

    # Step 16: env 1 (after single-foot skip), env 2 (after 1-step grace + 20 mm clean crouch),
    # and env 3 (after 0.28 s + fake tilted crouch) all launch cleanly to +5.0 cm!
    env.common_step_counter = 16
    env.scene["feet_ground_contact"].data.current_air_time[1:] = torch.tensor([0.08, 0.08])
    env.scene["robot"].data.root_link_pos_w[1:, 2] = STAND_Z + 0.050
    env.scene["robot"].data.root_link_lin_vel_w[1:, 2] = 0.9
    env.scene["robot"].data.site_pos_w[1:, :, 2] = 0.065
    env.scene["robot"].data.projected_gravity_b[:, :] = torch.tensor([0.0, 0.0, -1.0])

    jh = microduck_mdp.vertical_jump_anchored_height(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
    )
    at = microduck_mdp.vertical_jump_anchored_air_time(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
    )
    fc = microduck_mdp.vertical_jump_feet_clearance(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
        asset_cfg=foot_cfg,
    )
    vz = microduck_mdp.vertical_jump_takeoff_velocity(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
    )
    _ = microduck_mdp.vertical_jump_apex_bonus(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
    )

    # env 1 (alternating single-foot skip) is strictly 0.0 across all rewards!
    assert jh[1].item() == 0.0
    assert at[1].item() == 0.0
    assert fc[1].item() == 0.0
    assert vz[1].item() == 0.0
    # env 2 (clean 0.28 s + 20 mm squat + 1-step liftoff grace) earns 100% (4x env 3's 0.25 floor!)
    assert jh[2].item() > 2.5
    assert torch.isclose(jh[3] / jh[2], torch.tensor(0.25), atol=1e-4)
    assert torch.isclose(env._vjump_flight_ground_s[2], torch.tensor(0.28), atol=1e-5)
    assert torch.isclose(env._vjump_flight_crouch_m[2], torch.tensor(0.020), atol=1e-5)
    assert env._vjump_flight_crouch_m[3].item() == 0.0  # Tilted fake crouch was NOT credited!
    for m_key in (
        "Metrics/vjump_ground_time_s",
        "Metrics/vjump_clean_crouch_m",
        "Metrics/vjump_ready_gate",
        "Metrics/vjump_crouch_gate",
    ):
        assert m_key in env.extras["log"], m_key

    # Midair scissoring check: 10 cm foot height mismatch -> exp(-1.0 / 0.30) = 0.036 (<5%!)
    env.scene["robot"].data.site_pos_w[2, 0, 2] = 0.115
    env.scene["robot"].data.site_pos_w[2, 1, 2] = 0.015
    jh_scissor = microduck_mdp.vertical_jump_anchored_height(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
    )
    assert jh_scissor[2].item() < 0.05 * jh[2].item()

    # Step 17: restore symmetric feet & land -> env 2 earns full apex bonus, env 1 earns 0.0!
    env.common_step_counter = 17
    env.scene["robot"].data.site_pos_w[2, :, 2] = 0.0
    env.scene["feet_ground_contact"].data.current_air_time[:] = 0.0
    env.scene["robot"].data.root_link_pos_w[:, 2] = STAND_Z
    apex = microduck_mdp.vertical_jump_apex_bonus(
        env,
        sensor_name="feet_ground_contact",
        ready_min_s=0.12,
        ready_full_s=0.28,
        crouch_full_m=0.018,
        leg_sync_std=0.30,
    )
    assert apex[1].item() == 0.0
    assert apex[2].item() > 3.5
    assert torch.isclose(apex[3] / apex[2], torch.tensor(0.25), atol=1e-4)

    # Reset clears all cadence & crouch buffers cleanly
    microduck_mdp.record_vertical_jump_anchor(env, env_ids=torch.tensor([0, 1, 2, 3]))
    assert not env._vjump_cadence_in_air.any()
    assert torch.all(env._vjump_cadence_ground_steps == 0)
    assert torch.all(env._vjump_cadence_single_foot_steps == 0)
    assert torch.allclose(env._vjump_cadence_clean_crouch_m, torch.zeros(4))
    assert torch.allclose(env._vjump_flight_ground_s, torch.zeros(4))
    assert torch.allclose(env._vjump_flight_crouch_m, torch.zeros(4))


def test_mdp_run25_flat_sole_crouch_phase_foot_tilt_and_landing_relax():
    """Verify Run 25 biomechanics mechanisms:
    1) Flat-sole crouch requirement: 45° tiptoe crouch earns 0.0 clean_crouch_m, while
       flat-sole (<= 15°) crouch earns full 20 mm credit.
    2) Phase-aware foot_tilt: grounded descending/crouching (vz <= 0.05) 45° tiptoe is
       strongly penalized (> 0.5), while upward toe-off push (vz > 0.05) or airborne 45°
       is strictly 0.0 and 90° vertical fold still scores 1.34.
    3) Downward-only landing_relax: active (> 0) ONLY when both_grounded & vz < -0.02 &
       ep_step > 10, strictly 0.0 when rising (vz >= -0.02) or airborne, and correctly
       maps sagittal leg servos even with interleaved passive_* backlash joints."""
    foot_flat = [1.0, 0.0, 0.0, 0.0]
    foot_10deg = [math.cos(math.radians(5.0)), 0.0, math.sin(math.radians(5.0)), 0.0]
    foot_45deg = [math.cos(math.radians(22.5)), 0.0, math.sin(math.radians(22.5)), 0.0]
    foot_90deg = [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]
    head_level = [math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0]

    # 1) Flat-sole clean_crouch_ok check:
    # env 0: flat soles (10°) + 20 mm crouch -> credited 20 mm!
    # env 1: 45° heels-up tiptoe + 20 mm crouch -> rejected (0.0 m)!
    c_env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.0, 0.0)],
        com_xyz=[(0.0, 0.0, STAND_Z - 0.020), (0.0, 0.0, STAND_Z - 0.020)],
        vz=[-0.10, -0.10],
        ep_step=25,
    )
    c_env.scene["robot"].site_name_to_id = {"left_foot": 0, "right_foot": 1, "head_imu": 2}
    c_env.scene["robot"].data.site_quat_w = torch.tensor(
        [
            [foot_10deg, foot_10deg, head_level],
            [foot_45deg, foot_45deg, head_level],
        ],
        dtype=torch.float32,
    )
    c_env.common_step_counter = 1
    microduck_mdp._vjump_update_cadence_state(c_env, "feet_ground_contact")
    assert torch.isclose(c_env._vjump_cadence_clean_crouch_m[0], torch.tensor(0.020), atol=1e-5)
    assert c_env._vjump_cadence_clean_crouch_m[1].item() == 0.0

    # 2) Phase-aware vertical_jump_foot_tilt_cost check:
    # env 0: grounded & descending (vz=-0.10), 45° tiptoe -> ground_deadzone (0.035) -> > 0.5!
    # env 1: grounded & rising push-off (vz=+0.25), 45° toe-off -> air_deadzone (0.33) -> 0.0!
    # env 2: airborne, 45° toe-off -> air_deadzone (0.33) -> 0.0!
    # env 3: airborne, 90° vertical fold -> 2 * (1.0 - 0.33) = 1.34!
    ft_env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.0, 0.0), (0.08, 0.08), (0.08, 0.08)],
        com_xyz=[(0.0, 0.0, STAND_Z)] * 4,
        vz=[-0.10, 0.25, 0.30, 0.0],
        ep_step=25,
    )
    ft_env.scene["robot"].site_name_to_id = {"left_foot": 0, "right_foot": 1, "head_imu": 2}
    ft_env.scene["robot"].data.site_quat_w = torch.tensor(
        [
            [foot_45deg, foot_45deg, head_level],
            [foot_45deg, foot_45deg, head_level],
            [foot_45deg, foot_45deg, head_level],
            [foot_90deg, foot_90deg, head_level],
        ],
        dtype=torch.float32,
    )
    ft = microduck_mdp.vertical_jump_foot_tilt_cost(
        ft_env, sensor_name="feet_ground_contact", ground_deadzone=0.035, air_deadzone=0.33
    )
    assert ft[0].item() > 0.50  # 2 * ((1 - cos 45°) - 0.035) ≈ 0.516
    assert torch.isclose(ft[1], torch.tensor(0.0), atol=1e-5)  # Rising push-off 45° is free!
    assert torch.isclose(ft[2], torch.tensor(0.0), atol=1e-5)  # Airborne 45° is free!
    assert torch.isclose(ft[3], torch.tensor(1.34), atol=1e-4)  # Airborne 90° fold penalized!

    # 3) Downward-only vertical_jump_landing_relax_cost check (with interleaved passive_* joints!):
    # env 0: both_grounded & descending (vz=-0.15), stiff resistance (act - dq = 1.0) -> 1.0
    # env 1: both_grounded & descending (vz=-0.15), compliant unweighting (act == dq) -> 0.0
    # env 2: both_grounded & rising (vz=+0.20), explosive push (act - dq = 2.0) -> 0.0 (unbraked!)
    # env 3: airborne & descending (vz=-0.20), stiff -> 0.0 (only active on floor!)
    bl_joint_names = [
        "left_hip_yaw", "passive_left_hip_yaw_backlash",
        "left_hip_roll", "passive_left_hip_roll_backlash",
        "left_hip_pitch", "passive_left_hip_pitch_backlash",
        "left_knee", "passive_left_knee_backlash",
        "left_ankle", "passive_left_ankle_backlash",
        "neck_pitch", "passive_neck_pitch_backlash",
        "head_pitch", "passive_head_pitch_backlash",
        "head_yaw", "passive_head_yaw_backlash",
        "head_roll", "passive_head_roll_backlash",
        "right_hip_yaw", "passive_right_hip_yaw_backlash",
        "right_hip_roll", "passive_right_hip_roll_backlash",
        "right_hip_pitch", "passive_right_hip_pitch_backlash",
        "right_knee", "passive_right_knee_backlash",
        "right_ankle", "passive_right_ankle_backlash",
    ]
    rx_env = _make_mock_vjump_env(
        air_times=[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.06, 0.06)],
        com_xyz=[(0.0, 0.0, STAND_Z)] * 4,
        vz=[-0.15, -0.15, 0.20, -0.20],
        ep_step=25,
    )
    n_q = len(bl_joint_names)
    q_def = torch.zeros(4, n_q)
    q_pos = torch.zeros(4, n_q)
    action = torch.zeros(4, 14)
    sag_q = [4, 6, 8, 22, 24, 26]  # Interleaved backlash joint indices
    sag_a = [2, 3, 4, 11, 12, 13]  # 14D servo action indices
    # env 0: dq = 0.0, act = 1.0 -> mean((1.0)^2) = 1.0
    action[0, sag_a] = 1.0
    # env 1: dq = 0.4, act = 0.4 -> compliant yield -> 0.0
    q_pos[1, sag_q] = 0.4
    action[1, sag_a] = 0.4
    # env 2: rising explosive push-off (dq = 0.0, act = 2.0) -> strictly 0.0!
    action[2, sag_a] = 2.0
    # env 3: airborne descending (dq = 0.0, act = 2.0) -> strictly 0.0!
    action[3, sag_a] = 2.0

    robot = rx_env.scene["robot"]
    robot.joint_names = bl_joint_names
    robot.data.joint_pos = q_pos
    robot.data.default_joint_pos = q_def
    robot.find_joints = lambda pat: (
        [i for i, n in enumerate(bl_joint_names) if re.match(pat, n)],
        [n for n in bl_joint_names if re.match(pat, n)],
    )
    rx_env.action_manager = SimpleNamespace(action=action)

    rx = microduck_mdp.vertical_jump_landing_relax_cost(
        rx_env, sensor_name="feet_ground_contact", max_vz=-0.02
    )
    assert rx_env._vjump_relax_leg_idx == (sag_q, sag_a)
    assert torch.isclose(rx[0], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(rx[1], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(rx[2], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(rx[3], torch.tensor(0.0), atol=1e-5)
    assert "Metrics/vjump_landing_relax_effort" in rx_env.extras["log"]

    # Settle gate check (ep_step <= 10 -> strictly 0.0)
    rx_env.episode_length_buf[:] = 8
    rx_settle = microduck_mdp.vertical_jump_landing_relax_cost(
        rx_env, sensor_name="feet_ground_contact", max_vz=-0.02
    )
    assert torch.allclose(rx_settle, torch.zeros(4))

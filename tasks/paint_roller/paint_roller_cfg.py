# Copyright (c) 2024, Paint Roller RL Project
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Paint Roller RL environment."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG


@configclass
class PaintRollerEnvCfg(DirectRLEnvCfg):
    """Configuration for the paint roller task."""

    # --- env ---
    decimation = 2
    episode_length_s = 10.0
    action_scale = 7.5  # joint effort scale
    action_space = 7  # Franka 7DOF (gripper fixed)
    observation_space = 23  # see _get_observations
    state_space = 0

    # --- simulation ---
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physx=sim_utils.PhysxCfg(
            solver_type=1,
            min_position_iteration_count=8,
            min_velocity_iteration_count=2,
            enable_ccd=True,
        ),
    )

    # --- scene ---
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=3.0,
        replicate_physics=True,
    )

    # --- robot (Franka Panda) ---
    robot_cfg: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # --- wall (target to paint) ---
    wall_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Wall",
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.8, 0.8),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.9, 0.9, 0.85),
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.85, 0.0, 0.5),
        ),
    )

    # --- paint roller tool (handle + roller) ---
    roller_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/PaintRollerTool",
        spawn=sim_utils.CylinderCfg(
            radius=0.012,
            height=0.50,
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                enable_gyroscopic_forces=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.4),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.5, 0.5), metallic=0.8,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.5),
        ),
    )

    # --- contact sensor on roller part of the tool ---
    contact_sensor_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/PaintRollerTool",
        update_period=0.0,
        history_length=1,
        filter_prim_paths_expr=["/World/envs/env_.*/Wall"],
    )

    # --- task parameters ---
    # wall grid for paint coverage tracking
    wall_grid_rows: int = 10
    wall_grid_cols: int = 10

    # drip parameters
    drip_force_threshold: float = 8.0  # N - force above which dripping starts
    drip_speed_threshold: float = 0.05  # m/s - EE speed below which dripping occurs

    # reward scales
    rew_scale_coverage: float = 5.0       # reward for painting new cells
    rew_scale_drip: float = -2.0          # penalty for dripping
    rew_scale_force_penalty: float = -0.1  # penalty for excessive force
    rew_scale_action_rate: float = -0.01  # penalty for jerky actions
    rew_scale_completion_bonus: float = 50.0  # bonus for full coverage

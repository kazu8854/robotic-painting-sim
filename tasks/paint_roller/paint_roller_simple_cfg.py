"""Simplified Paint Roller environment for fast learning.

Key changes from original:
- Action space: delta EE position (3D) instead of joint torques
- Dense shaping reward (distance to wall)
- IK-based control via differential IK
- Faster convergence for demo purposes
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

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
    """Configuration for the simplified paint roller task."""

    decimation = 4
    episode_length_s = 15.0
    action_scale = 0.02  # meters per step for EE delta
    action_space = 3  # delta x, y, z for end-effector
    observation_space = 16
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=4,
        physx=sim_utils.PhysxCfg(
            solver_type=1,
            min_position_iteration_count=8,
            min_velocity_iteration_count=2,
            enable_ccd=True,
        ),
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=3.0,
        replicate_physics=True,
    )

    robot_cfg: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # Wall at reachable distance (accounting for 50cm handle + roller)
    wall_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Wall",
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.6, 0.6),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.91, 0.0, 0.7)),
    )

    # Roller tool (handle 50cm + roller head at tip)
    roller_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Roller",
        spawn=sim_utils.CylinderCfg(
            radius=0.012,
            height=0.50,
            axis="X",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.4),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5), metallic=0.8),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.0, 0.6)),
    )

    contact_sensor_cfg: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Roller",
        update_period=0.0,
        history_length=1,
        filter_prim_paths_expr=["/World/envs/env_.*/Wall"],
    )

    # Wall grid
    wall_grid_rows: int = 6
    wall_grid_cols: int = 6

    # Drip
    drip_force_threshold: float = 10.0
    drip_speed_threshold: float = 0.03

    # Rewards
    rew_scale_coverage: float = 10.0
    rew_scale_drip: float = -3.0
    rew_scale_dist_to_wall: float = 1.0  # shaping: get close to wall
    rew_scale_action_rate: float = -0.005
    rew_scale_completion_bonus: float = 100.0

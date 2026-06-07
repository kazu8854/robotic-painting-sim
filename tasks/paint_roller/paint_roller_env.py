# Copyright (c) 2024, Paint Roller RL Project
# SPDX-License-Identifier: BSD-3-Clause

"""Paint Roller RL Environment - Direct Workflow.

Franka Panda arm learns to paint a wall with a roller:
- Even coverage = reward
- Dripping (too much force + too slow) = penalty
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

import omni.usd

from .paint_roller_cfg import PaintRollerEnvCfg


class PaintRollerEnv(DirectRLEnv):
    """Paint roller environment.

    Observation (23):
        - robot joint positions (7)
        - robot joint velocities (7)
        - end-effector position (3)
        - roller contact force (3)
        - coverage ratio (1)
        - drip count normalized (1)
        - ee speed (1)

    Action (7):
        - joint effort targets for Franka 7DOF

    Reward:
        + paint new grid cells
        - drip (force too high + speed too low)
        - excessive force
        - jerky actions
        + completion bonus
    """

    cfg: PaintRollerEnvCfg

    def __init__(self, cfg: PaintRollerEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # joint indices (Franka 7DOF, ignore gripper)
        self._arm_joint_ids = list(range(7))

        # wall grid for coverage tracking: [num_envs, rows, cols]
        self._wall_grid = torch.zeros(
            self.num_envs, self.cfg.wall_grid_rows, self.cfg.wall_grid_cols,
            device=self.device, dtype=torch.float32,
        )
        # drip counter per env
        self._drip_count = torch.zeros(self.num_envs, device=self.device)
        # previous actions for action rate penalty
        self._prev_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)

    def _setup_scene(self):
        """Create robot, wall, roller tool, sensors."""
        # Robot
        self.robot = Articulation(self.cfg.robot_cfg)
        # Wall
        self.wall = RigidObject(self.cfg.wall_cfg)
        # Paint Roller Tool (handle as primary rigid body)
        self.roller = RigidObject(self.cfg.roller_cfg)

        # Add roller head as child collision shape to source env BEFORE cloning
        from pxr import UsdGeom, UsdPhysics, Sdf, Gf

        stage = omni.usd.get_context().get_stage()
        source_tool = "/World/envs/env_0/PaintRollerTool"
        roller_child = f"{source_tool}/RollerHead"
        roller_geom = UsdGeom.Cylinder.Define(stage, roller_child)
        roller_geom.GetRadiusAttr().Set(0.04)
        roller_geom.GetHeightAttr().Set(0.20)
        roller_geom.GetAxisAttr().Set("Y")
        # Handle is 50cm (z=-0.25 to z=+0.25), roller at top + offset
        UsdGeom.Xformable(roller_geom.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.29))
        UsdPhysics.CollisionAPI.Apply(roller_geom.GetPrim())

        # Contact sensor
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor_cfg)

        # Ground
        spawn_ground_plane("/World/ground", GroundPlaneCfg())

        # Clone environments
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # Register assets
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["wall"] = self.wall
        self.scene.rigid_objects["roller"] = self.roller
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        # Attach tool to hand via Fixed Joint (after cloning)
        for i in range(self.num_envs):
            tool_path = f"/World/envs/env_{i}/PaintRollerTool"
            hand_path = f"/World/envs/env_{i}/Robot/panda_hand"
            joint_path = f"/World/envs/env_{i}/AttachJoint"

            joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
            joint.GetBody0Rel().SetTargets([Sdf.Path(hand_path)])
            joint.GetBody1Rel().SetTargets([Sdf.Path(tool_path)])
            # Grip at bottom of 50cm handle (z=-0.25)
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(0, 0, -0.04))
            joint.GetLocalPos1Attr().Set(Gf.Vec3f(0, 0, -0.25))

        # Lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = self.cfg.action_scale * actions.clone()

    def _apply_action(self) -> None:
        self.robot.set_joint_effort_target(
            self.actions, joint_ids=self._arm_joint_ids
        )

    def _get_observations(self) -> dict:
        # Robot state
        joint_pos = self.robot.data.joint_pos[:, :7]
        joint_vel = self.robot.data.joint_vel[:, :7]

        # End-effector position (link 7 = panda_hand)
        ee_pos = self.robot.data.body_pos_w[:, -1, :]  # last body
        ee_pos_local = ee_pos - self.scene.env_origins

        # Contact force on roller
        contact_force = self.contact_sensor.data.net_forces_w[:, 0, :]  # [num_envs, 3]

        # EE speed
        ee_vel = self.robot.data.body_lin_vel_w[:, -1, :]
        ee_speed = torch.norm(ee_vel, dim=-1, keepdim=True)

        # Coverage ratio
        total_cells = self.cfg.wall_grid_rows * self.cfg.wall_grid_cols
        coverage = self._wall_grid.sum(dim=(-1, -2), keepdim=False) / total_cells
        coverage = coverage.unsqueeze(-1)

        # Drip count normalized
        drip_norm = (self._drip_count / 20.0).unsqueeze(-1).clamp(0, 1)

        obs = torch.cat([
            joint_pos,           # 7
            joint_vel,           # 7
            ee_pos_local,        # 3
            contact_force,       # 3
            coverage,            # 1
            drip_norm,           # 1
            ee_speed,            # 1
        ], dim=-1)  # total = 23

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # --- Contact info ---
        contact_force = self.contact_sensor.data.net_forces_w[:, 0, :]
        force_magnitude = torch.norm(contact_force, dim=-1)

        # --- EE speed ---
        ee_vel = self.robot.data.body_lin_vel_w[:, -1, :]
        ee_speed = torch.norm(ee_vel, dim=-1)

        # --- Coverage update ---
        # Map EE position to wall grid cell
        ee_pos = self.robot.data.body_pos_w[:, -1, :]
        ee_pos_local = ee_pos - self.scene.env_origins

        # Wall is at x=0.6, spans y=[-0.3, 0.3], z=[0.1, 0.7]
        wall_y_min, wall_y_max = -0.3, 0.3
        wall_z_min, wall_z_max = 0.1, 0.7

        # Normalize EE position to grid indices
        col_frac = (ee_pos_local[:, 1] - wall_y_min) / (wall_y_max - wall_y_min)
        row_frac = (ee_pos_local[:, 2] - wall_z_min) / (wall_z_max - wall_z_min)

        col_idx = (col_frac * self.cfg.wall_grid_cols).long().clamp(0, self.cfg.wall_grid_cols - 1)
        row_idx = (row_frac * self.cfg.wall_grid_rows).long().clamp(0, self.cfg.wall_grid_rows - 1)

        # Paint if roller is in contact with wall (force > 0.5N)
        is_painting = force_magnitude > 0.5
        # Check which cells are newly painted
        new_paint = torch.zeros(self.num_envs, device=self.device)
        for i in range(self.num_envs):
            if is_painting[i]:
                if self._wall_grid[i, row_idx[i], col_idx[i]] < 1.0:
                    self._wall_grid[i, row_idx[i], col_idx[i]] = 1.0
                    new_paint[i] = 1.0

        # --- Drip detection ---
        is_dripping = (force_magnitude > self.cfg.drip_force_threshold) & (
            ee_speed < self.cfg.drip_speed_threshold
        )
        self._drip_count += is_dripping.float()

        # --- Drip visualization (spawn falling spheres) ---
        self._spawn_drip_particles(is_dripping, ee_pos)

        # --- Rewards ---
        rew_coverage = self.cfg.rew_scale_coverage * new_paint
        rew_drip = self.cfg.rew_scale_drip * is_dripping.float()
        rew_force = self.cfg.rew_scale_force_penalty * torch.clamp(
            force_magnitude - self.cfg.drip_force_threshold, min=0.0
        )
        rew_action_rate = self.cfg.rew_scale_action_rate * torch.sum(
            (self.actions - self._prev_actions) ** 2, dim=-1
        )

        # Completion bonus
        total_cells = self.cfg.wall_grid_rows * self.cfg.wall_grid_cols
        coverage_ratio = self._wall_grid.sum(dim=(-1, -2)) / total_cells
        rew_completion = self.cfg.rew_scale_completion_bonus * (coverage_ratio >= 0.95).float()

        self._prev_actions = self.actions.clone()

        total_reward = rew_coverage + rew_drip + rew_force + rew_action_rate + rew_completion
        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Terminated: drip too much
        terminated = self._drip_count > 20.0

        # Timeout
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Reset robot to default pose
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Reset wall grid
        self._wall_grid[env_ids] = 0.0
        # Reset drip count
        self._drip_count[env_ids] = 0.0
        # Reset prev actions
        self._prev_actions[env_ids] = 0.0

    # --- Drip visualization ---
    def _spawn_drip_particles(self, is_dripping: torch.Tensor, ee_pos: torch.Tensor):
        """Spawn small spheres at drip locations that fall under gravity."""
        from pxr import UsdGeom, UsdPhysics, Gf

        if not is_dripping.any():
            return

        stage = omni.usd.get_context().get_stage()
        drip_indices = torch.where(is_dripping)[0]

        for idx in drip_indices[:4]:
            i = idx.item()
            pos = ee_pos[i].cpu()
            drip_id = int(self._drip_count[i].item())
            path = f"/World/envs/env_{i}/Drips/drip_{drip_id}"

            # Skip if already exists
            if stage.GetPrimAtPath(path).IsValid():
                continue

            sphere = UsdGeom.Sphere.Define(stage, path)
            sphere.GetRadiusAttr().Set(0.008)
            sphere.GetPrim().GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]))
            ) if sphere.GetPrim().HasAttribute("xformOp:translate") else \
                UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(
                    Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]))
                )

            UsdPhysics.RigidBodyAPI.Apply(sphere.GetPrim())
            UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(sphere.GetPrim())
            mass_api.GetMassAttr().Set(0.001)

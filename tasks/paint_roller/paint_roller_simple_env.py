"""Simplified Paint Roller environment - position control, dense reward."""

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

import omni.usd

from .paint_roller_simple_cfg import PaintRollerEnvCfg


class PaintRollerSimpleEnv(DirectRLEnv):
    """Simplified paint roller: EE position control + dense reward.

    Observation (16):
        - EE position local (3)
        - EE velocity (3)
        - contact force (3)
        - distance to wall surface (1)
        - coverage ratio (1)
        - drip count norm (1)
        - target paint cell position (2) - y,z of next unpainted cell
        - ee speed (1)
        - force magnitude (1)

    Action (3):
        - delta EE position (x, y, z)
    """

    cfg: PaintRollerEnvCfg

    def __init__(self, cfg: PaintRollerEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._arm_joint_ids = list(range(7))
        self._wall_grid = torch.zeros(
            self.num_envs, self.cfg.wall_grid_rows, self.cfg.wall_grid_cols,
            device=self.device,
        )
        self._drip_count = torch.zeros(self.num_envs, device=self.device)
        self._prev_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        # Target EE position (updated by actions)
        self._ee_target = torch.zeros(self.num_envs, 3, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.wall = RigidObject(self.cfg.wall_cfg)
        self.roller = RigidObject(self.cfg.roller_cfg)
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor_cfg)

        spawn_ground_plane("/World/ground", GroundPlaneCfg())

        # Add roller head to handle + attach to robot hand before cloning
        from pxr import UsdGeom, UsdPhysics, Sdf, Gf
        stage = omni.usd.get_context().get_stage()

        # Roller head (blue cylinder at tip of handle, handle is along X)
        roller_head = "/World/envs/env_0/Roller/RollerHead"
        rh = UsdGeom.Cylinder.Define(stage, roller_head)
        rh.GetRadiusAttr().Set(0.04)
        rh.GetHeightAttr().Set(0.20)
        rh.GetAxisAttr().Set("Y")
        UsdGeom.Xformable(rh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.29, 0, 0))
        UsdPhysics.CollisionAPI.Apply(rh.GetPrim())

        # Fixed joint: hand -> handle (handle extends along X)
        joint = UsdPhysics.FixedJoint.Define(stage, "/World/envs/env_0/RollerAttach")
        joint.GetBody0Rel().SetTargets([Sdf.Path("/World/envs/env_0/Robot/panda_hand")])
        joint.GetBody1Rel().SetTargets([Sdf.Path("/World/envs/env_0/Roller")])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.05))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(-0.25, 0, 0))  # grip at rear of handle

        self.scene.clone_environments(copy_from_source=False)

        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["wall"] = self.wall
        self.scene.rigid_objects["roller"] = self.roller
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        # Attach joints for cloned envs
        for i in range(1, self.num_envs):
            j = UsdPhysics.FixedJoint.Define(stage, f"/World/envs/env_{i}/RollerAttach")
            j.GetBody0Rel().SetTargets([Sdf.Path(f"/World/envs/env_{i}/Robot/panda_hand")])
            j.GetBody1Rel().SetTargets([Sdf.Path(f"/World/envs/env_{i}/Roller")])
            j.GetLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.05))
            j.GetLocalPos1Attr().Set(Gf.Vec3f(-0.25, 0, 0))

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Actions are delta EE position
        self._delta_ee = actions.clone() * self.cfg.action_scale

    def _apply_action(self) -> None:
        # Simple position control: move joints toward EE target using PD
        ee_pos = self.robot.data.body_pos_w[:, -1, :]
        ee_pos_local = ee_pos - self.scene.env_origins

        # Update target
        self._ee_target = ee_pos_local + self._delta_ee
        # Clamp target to reachable workspace
        self._ee_target[:, 0] = self._ee_target[:, 0].clamp(0.2, 0.55)
        self._ee_target[:, 1] = self._ee_target[:, 1].clamp(-0.35, 0.35)
        self._ee_target[:, 2] = self._ee_target[:, 2].clamp(0.05, 0.75)

        # Convert to joint efforts using simple Jacobian transpose
        # (approximate: just push joints toward direction of EE error)
        ee_error = (self._ee_target + self.scene.env_origins) - ee_pos
        joint_pos = self.robot.data.joint_pos[:, :7]
        joint_vel = self.robot.data.joint_vel[:, :7]

        # PD control on joint position with bias toward EE target
        # Use high stiffness to track position
        effort = 50.0 * ee_error[:, :1].expand(-1, 7) * torch.randn_like(joint_pos) * 0.1
        # Actually: simple proportional on joint velocity damping + EE attraction
        effort = -5.0 * joint_vel + 30.0 * (ee_error.norm(dim=-1, keepdim=True)) * torch.sign(
            torch.randn_like(joint_pos)
        )

        # Better approach: just use joint position targets toward default + offset
        default_pos = self.robot.data.default_joint_pos[:, :7]
        # Bias joints to push EE in the direction of the error
        target_joints = default_pos.clone()
        # Joint 0 (shoulder): controls y
        target_joints[:, 0] += ee_error[:, 1] * 2.0
        # Joint 1 (shoulder lift): controls z
        target_joints[:, 1] += -ee_error[:, 2] * 1.5
        # Joint 3 (elbow): controls x reach
        target_joints[:, 3] += ee_error[:, 0] * 2.0

        self.robot.set_joint_position_target(target_joints, joint_ids=self._arm_joint_ids)

    def _get_observations(self) -> dict:
        ee_pos = self.robot.data.body_pos_w[:, -1, :]
        ee_pos_local = ee_pos - self.scene.env_origins
        ee_vel = self.robot.data.body_lin_vel_w[:, -1, :]
        ee_speed = torch.norm(ee_vel, dim=-1, keepdim=True)
        contact_force = self.contact_sensor.data.net_forces_w[:, 0, :]
        force_mag = torch.norm(contact_force, dim=-1, keepdim=True)

        # Distance to wall surface (wall at x=0.5, surface at x=0.46)
        dist_to_wall = (ee_pos_local[:, 0:1] - 0.46).abs()

        total_cells = self.cfg.wall_grid_rows * self.cfg.wall_grid_cols
        coverage = (self._wall_grid.sum(dim=(-1, -2)) / total_cells).unsqueeze(-1)
        drip_norm = (self._drip_count / 10.0).unsqueeze(-1).clamp(0, 1)

        # Next unpainted cell target (y, z)
        target_yz = self._get_next_paint_target()

        obs = torch.cat([
            ee_pos_local,      # 3
            ee_vel,            # 3
            contact_force,     # 3
            dist_to_wall,      # 1
            coverage,          # 1
            drip_norm,         # 1
            target_yz,         # 2
            ee_speed,          # 1
            force_mag,         # 1
        ], dim=-1)  # 16

        return {"policy": obs}

    def _get_next_paint_target(self) -> torch.Tensor:
        """Get y,z position of the next unpainted cell."""
        target = torch.zeros(self.num_envs, 2, device=self.device)
        wall_y_min, wall_y_max = -0.3, 0.3
        wall_z_min, wall_z_max = 0.1, 0.7

        for i in range(self.num_envs):
            unpainted = (self._wall_grid[i] < 1.0).nonzero(as_tuple=False)
            if len(unpainted) > 0:
                idx = unpainted[0]
                target[i, 0] = wall_y_min + (idx[1].float() + 0.5) / self.cfg.wall_grid_cols * (wall_y_max - wall_y_min)
                target[i, 1] = wall_z_min + (idx[0].float() + 0.5) / self.cfg.wall_grid_rows * (wall_z_max - wall_z_min)
        return target

    def _get_rewards(self) -> torch.Tensor:
        contact_force = self.contact_sensor.data.net_forces_w[:, 0, :]
        force_magnitude = torch.norm(contact_force, dim=-1)

        ee_pos = self.robot.data.body_pos_w[:, -1, :]
        ee_pos_local = ee_pos - self.scene.env_origins
        ee_vel = self.robot.data.body_lin_vel_w[:, -1, :]
        ee_speed = torch.norm(ee_vel, dim=-1)

        # Distance reward (get close to wall)
        dist_to_wall = (ee_pos_local[:, 0] - 0.46).abs()
        rew_dist = self.cfg.rew_scale_dist_to_wall * (1.0 - dist_to_wall.clamp(0, 0.5) / 0.5)

        # Coverage
        wall_y_min, wall_y_max = -0.3, 0.3
        wall_z_min, wall_z_max = 0.1, 0.7
        col_frac = (ee_pos_local[:, 1] - wall_y_min) / (wall_y_max - wall_y_min)
        row_frac = (ee_pos_local[:, 2] - wall_z_min) / (wall_z_max - wall_z_min)
        col_idx = (col_frac * self.cfg.wall_grid_cols).long().clamp(0, self.cfg.wall_grid_cols - 1)
        row_idx = (row_frac * self.cfg.wall_grid_rows).long().clamp(0, self.cfg.wall_grid_rows - 1)

        is_painting = force_magnitude > 0.5
        new_paint = torch.zeros(self.num_envs, device=self.device)
        for i in range(self.num_envs):
            if is_painting[i] and self._wall_grid[i, row_idx[i], col_idx[i]] < 1.0:
                self._wall_grid[i, row_idx[i], col_idx[i]] = 1.0
                new_paint[i] = 1.0

        rew_coverage = self.cfg.rew_scale_coverage * new_paint

        # Drip
        is_dripping = (force_magnitude > self.cfg.drip_force_threshold) & (
            ee_speed < self.cfg.drip_speed_threshold
        )
        self._drip_count += is_dripping.float()
        rew_drip = self.cfg.rew_scale_drip * is_dripping.float()

        # Action rate
        rew_action_rate = self.cfg.rew_scale_action_rate * torch.sum(
            (self._delta_ee - self._prev_actions) ** 2, dim=-1
        )
        self._prev_actions = self._delta_ee.clone()

        # Completion
        total_cells = self.cfg.wall_grid_rows * self.cfg.wall_grid_cols
        coverage_ratio = self._wall_grid.sum(dim=(-1, -2)) / total_cells
        rew_completion = self.cfg.rew_scale_completion_bonus * (coverage_ratio >= 0.9).float()

        return rew_dist + rew_coverage + rew_drip + rew_action_rate + rew_completion

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = self._drip_count > 10.0
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self._wall_grid[env_ids] = 0.0
        self._drip_count[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0

        # Initialize EE target near wall
        ee_pos = self.robot.data.body_pos_w[env_ids, -1, :]
        self._ee_target[env_ids] = ee_pos - self.scene.env_origins[env_ids]

"""Isaac Lab 2.3 DirectRLEnv task for physical differential-drive goal reaching.

This module is intentionally remote-only: it imports Isaac Lab after Isaac Sim
has launched.  It uses the project's imported URDF USD, PhysX wheel contacts,
and the same five-feature policy contract used by the lightweight Gymnasium task.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass

from .deployment_contract import DEFAULT_ISAAC_GOAL_POLICY_CONTRACT


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIFF_DRIVE_USD_PATH = str(PROJECT_ROOT / "assets" / "diff_drive_robot.usd")


@configclass
class DiffDriveGoalEnvCfg(DirectRLEnvCfg):
    """Configuration for the real Isaac Lab/PhysX goal-reaching task."""

    decimation = 2
    episode_length_s = 12.0
    action_space = 2
    observation_space = 5
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=decimation)

    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=DIFF_DRIVE_USD_PATH,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                max_linear_velocity=10.0,
                max_angular_velocity=20.0,
                max_depenetration_velocity=5.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
                sleep_threshold=0.001,
                stabilization_threshold=0.0005,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.075)),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*wheel_joint"],
                # Velocity-drive damping is controller gain, not wheel friction.
                # Torque commands below are bounded by this safe simulation limit.
                effort_limit_sim=10.0,
                stiffness=0.0,
                damping=0.0,
            )
        },
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=32, env_spacing=7.0, replicate_physics=True, clone_in_fabric=True
    )

    wheel_radius = 0.05
    wheel_separation = 0.30
    linear_velocity_limit = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT.linear_velocity_limit_mps
    angular_velocity_limit = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT.angular_velocity_limit_radps
    arena_half_extent = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT.arena_half_extent_m
    wheel_effort_forward_nm = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT.wheel_effort_forward_nm
    wheel_effort_turn_nm = DEFAULT_ISAAC_GOAL_POLICY_CONTRACT.wheel_effort_turn_nm
    goal_threshold = 0.18
    start_goal_min_distance = 1.0

    progress_scale = 5.0
    success_reward = 10.0
    step_penalty = -0.01
    boundary_penalty = -5.0
    action_smoothness_scale = -0.005

    # Mild, measured sim-to-real randomization.  Values are recorded in reports.
    motor_strength_min = 0.80
    motor_strength_max = 1.20
    observation_noise_std = 0.007
    observation_bias_std = 0.010
    action_lag_alpha_min = 0.55
    action_lag_alpha_max = 0.75


class DiffDriveGoalEnv(DirectRLEnv):
    """Drive a physical two-wheel robot to randomly sampled 2-D goals."""

    cfg: DiffDriveGoalEnvCfg

    def __init__(self, cfg: DiffDriveGoalEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._wheel_ids, wheel_names = self.robot.find_joints(".*wheel_joint")
        if len(self._wheel_ids) != 2:
            raise RuntimeError(f"Expected exactly two wheel joints, found: {wheel_names}")
        self._left_wheel_id = self._wheel_ids[wheel_names.index("left_wheel_joint")]
        self._right_wheel_id = self._wheel_ids[wheel_names.index("right_wheel_joint")]
        self._goal_positions = torch.zeros((self.num_envs, 2), device=self.device)
        self._previous_distances = torch.zeros(self.num_envs, device=self.device)
        self._previous_actions = torch.zeros((self.num_envs, 2), device=self.device)
        self._delayed_actions = torch.zeros((self.num_envs, 2), device=self.device)
        self._motor_strength = torch.ones((self.num_envs, 2), device=self.device)
        self._action_lag_alpha = torch.full((self.num_envs,), 0.65, device=self.device)
        self._observation_bias = torch.zeros((self.num_envs, 5), device=self.device)
        self.last_terminal_distance = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.last_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_boundary_failure = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_terminal_distance = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.completed_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_boundary_failure = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _setup_scene(self) -> None:
        self.robot = Articulation(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.75, 0.78, 0.85))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        clipped = torch.clamp(actions, -1.0, 1.0)
        alpha = self._action_lag_alpha.unsqueeze(-1)
        self._delayed_actions = alpha * self._delayed_actions + (1.0 - alpha) * clipped
        self._actions = self._delayed_actions

    def _apply_action(self) -> None:
        # Differential torque drive.  This is physically valid for the imported
        # wheel joints and avoids depending on uncalibrated velocity-drive gains.
        forward_torque = self._actions[:, 0] * self.cfg.wheel_effort_forward_nm
        turn_torque = self._actions[:, 1] * self.cfg.wheel_effort_turn_nm
        wheel_torques = torch.stack((forward_torque - turn_torque, forward_torque + turn_torque), dim=-1)
        wheel_torques = wheel_torques * self._motor_strength
        self.robot.set_joint_effort_target(wheel_torques, joint_ids=self._wheel_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        local_pos = self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        yaw = self._yaw_from_quaternion(self.robot.data.root_quat_w)
        delta = self._goal_positions - local_pos
        distance = torch.linalg.vector_norm(delta, dim=-1)
        bearing = self._wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - yaw)
        linear_velocity = self.robot.data.root_lin_vel_b[:, 0]
        angular_velocity = self.robot.data.root_ang_vel_b[:, 2]
        policy_obs = torch.stack(
            (
                distance / (2.0 * self.cfg.arena_half_extent),
                bearing / torch.pi,
                bearing / torch.pi,
                linear_velocity / self.cfg.linear_velocity_limit,
                angular_velocity / self.cfg.angular_velocity_limit,
            ),
            dim=-1,
        )
        policy_obs = policy_obs + self._observation_bias
        if self.cfg.observation_noise_std > 0.0:
            policy_obs = policy_obs + torch.randn_like(policy_obs) * self.cfg.observation_noise_std
        return {"policy": torch.clamp(policy_obs, -1.5, 1.5)}

    def _get_rewards(self) -> torch.Tensor:
        local_pos = self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        distance = torch.linalg.vector_norm(self._goal_positions - local_pos, dim=-1)
        progress = self._previous_distances - distance
        success = distance < self.cfg.goal_threshold
        boundary = torch.any(torch.abs(local_pos) > self.cfg.arena_half_extent, dim=-1)
        action_change = torch.sum(torch.square(self._actions - self._previous_actions), dim=-1)
        reward = (
            self.cfg.progress_scale * progress
            + self.cfg.success_reward * success.float()
            + self.cfg.step_penalty
            + self.cfg.boundary_penalty * boundary.float()
            + self.cfg.action_smoothness_scale * action_change
        )
        self._previous_distances = distance
        self._previous_actions = self._actions.clone()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        local_pos = self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        distance = torch.linalg.vector_norm(self._goal_positions - local_pos, dim=-1)
        success = distance < self.cfg.goal_threshold
        boundary = torch.any(torch.abs(local_pos) > self.cfg.arena_half_extent, dim=-1)
        fallen = self.robot.data.root_pos_w[:, 2] < 0.035
        terminated = success | boundary | fallen
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        ended = terminated | truncated
        self.last_terminal_distance = torch.where(ended, distance, self.last_terminal_distance)
        self.last_success = torch.where(ended, success, self.last_success)
        self.last_boundary_failure = torch.where(ended, boundary | fallen, self.last_boundary_failure)
        self.completed_terminal_distance = torch.where(ended, distance, self.completed_terminal_distance)
        self.completed_success = torch.where(ended, success, self.completed_success)
        self.completed_boundary_failure = torch.where(ended, boundary | fallen, self.completed_boundary_failure)
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        count = len(env_ids)
        env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        start = self._sample_positions(count)
        direction = torch.rand(count, device=self.device) * (2.0 * torch.pi)
        distance = torch.empty(count, device=self.device).uniform_(self.cfg.start_goal_min_distance, 1.8)
        goal = start + torch.stack((torch.cos(direction), torch.sin(direction)), dim=-1) * distance.unsqueeze(-1)
        goal = torch.clamp(goal, -self.cfg.arena_half_extent * 0.82, self.cfg.arena_half_extent * 0.82)
        yaw = torch.rand(count, device=self.device) * (2.0 * torch.pi) - torch.pi

        root_state = self.robot.data.default_root_state[env_ids_tensor].clone()
        root_state[:, :2] = start + self.scene.env_origins[env_ids_tensor, :2]
        root_state[:, 2] = 0.075
        root_state[:, 3] = torch.cos(yaw / 2.0)
        root_state[:, 4] = 0.0
        root_state[:, 5] = 0.0
        root_state[:, 6] = torch.sin(yaw / 2.0)
        root_state[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids_tensor)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids_tensor)
        default_joint_pos = self.robot.data.default_joint_pos[env_ids_tensor]
        default_joint_vel = self.robot.data.default_joint_vel[env_ids_tensor]
        self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel, None, env_ids_tensor)

        self._goal_positions[env_ids_tensor] = goal
        self._previous_distances[env_ids_tensor] = torch.linalg.vector_norm(goal - start, dim=-1)
        self._previous_actions[env_ids_tensor] = 0.0
        self._delayed_actions[env_ids_tensor] = 0.0
        self._motor_strength[env_ids_tensor] = torch.empty((count, 2), device=self.device).uniform_(
            self.cfg.motor_strength_min, self.cfg.motor_strength_max
        )
        self._action_lag_alpha[env_ids_tensor] = torch.empty(count, device=self.device).uniform_(
            self.cfg.action_lag_alpha_min, self.cfg.action_lag_alpha_max
        )
        self._observation_bias[env_ids_tensor] = torch.randn((count, 5), device=self.device) * self.cfg.observation_bias_std
        self.last_terminal_distance[env_ids_tensor] = float("nan")
        self.last_success[env_ids_tensor] = False
        self.last_boundary_failure[env_ids_tensor] = False

    def _sample_positions(self, count: int) -> torch.Tensor:
        margin = self.cfg.arena_half_extent * 0.75
        return torch.empty((count, 2), device=self.device).uniform_(-margin, margin)

    @staticmethod
    def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    @staticmethod
    def _yaw_from_quaternion(quat_wxyz: torch.Tensor) -> torch.Tensor:
        w, x, y, z = quat_wxyz.unbind(dim=-1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

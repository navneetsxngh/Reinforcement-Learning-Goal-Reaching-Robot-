"""AMR4WD randomized-obstacle navigation task for Isaac Lab 2.3 DirectRLEnv."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass

from .amr4wd_asset import (
    AMR4WD_RESET_BASE_HEIGHT_M,
    AMR4WD_TRACK_WIDTH_M,
    AMR4WD_USD_PATH,
    AMR4WD_WHEEL_EFFORT_LIMIT_NM,
    AMR4WD_WHEEL_JOINTS,
    AMR4WD_WHEEL_RADIUS_M,
    AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD,
    AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S,
)
from .deployment_contract import DEFAULT_AMR4WD_POLICY_CONTRACT
from .navigation_geometry import range_observations, rectangle_collision_mask


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@configclass
class AMR4WDNavigationEnvCfg(DirectRLEnvCfg):
    """Physical AMR4WD navigation with per-episode randomized cuboids."""

    # Match the intended ROS 2 / edge control loop: 120 Hz physics, 20 Hz policy.
    decimation = 6
    episode_length_s = 24.0
    action_space = 2
    observation_space = DEFAULT_AMR4WD_POLICY_CONTRACT.observation_dim
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=decimation)

    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(AMR4WD_USD_PATH),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                max_linear_velocity=2.0,
                max_angular_velocity=4.0,
                max_depenetration_velocity=2.0,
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
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, AMR4WD_RESET_BASE_HEIGHT_M)),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_wheel_joint"],
                effort_limit_sim=AMR4WD_WHEEL_EFFORT_LIMIT_NM,
                velocity_limit_sim=AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S,
                stiffness=0.0,
                damping=AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD,
            )
        },
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        # Isaac Sim 5.1 on Windows fails Fabric cloning when the goal marker's
        # point-instancer prototype is initialized.  USD/PhysX cloning remains
        # valid and stable for this lightweight 16-environment task.
        num_envs=32, env_spacing=10.0, replicate_physics=True, clone_in_fabric=False
    )

    arena_half_extent = DEFAULT_AMR4WD_POLICY_CONTRACT.arena_half_extent_m
    linear_velocity_limit = DEFAULT_AMR4WD_POLICY_CONTRACT.linear_velocity_limit_mps
    angular_velocity_limit = DEFAULT_AMR4WD_POLICY_CONTRACT.angular_velocity_limit_radps
    wheel_target_limit_rad_s = DEFAULT_AMR4WD_POLICY_CONTRACT.wheel_target_limit_radps
    wheel_direction_signs = DEFAULT_AMR4WD_POLICY_CONTRACT.wheel_direction_signs
    range_sensor_max_m = DEFAULT_AMR4WD_POLICY_CONTRACT.range_sensor_max_m
    robot_collision_radius_m = 0.34
    goal_threshold = 0.35
    start_goal_min_distance = 2.0

    obstacle_sizes_xy: tuple[tuple[float, float], ...] = (
        (0.40, 0.40),
        (0.70, 0.28),
        (0.28, 0.85),
        (0.55, 0.55),
        (0.90, 0.30),
        (0.30, 0.70),
    )
    obstacle_height_m = 0.45
    min_obstacles = 0
    max_obstacles = 6
    curriculum_steps_per_level = 8000
    force_max_obstacles = False
    randomize_full_obstacle_range = False

    progress_scale = 8.0
    success_reward = 20.0
    collision_penalty = -15.0
    invalid_state_penalty = -20.0
    boundary_penalty = -8.0
    timeout_penalty = -2.0
    step_penalty = -0.01
    action_smoothness_scale = -0.01
    excessive_steering_scale = -0.008
    energy_scale = -0.002
    stationary_penalty = -0.025
    forward_velocity_scale = 0.03
    moving_away_scale = -2.0

    motor_strength_min = 0.82
    motor_strength_max = 1.18
    observation_noise_std = 0.008
    observation_bias_std = 0.010
    action_lag_alpha_min = 0.50
    action_lag_alpha_max = 0.75
    # Simple PhysX cylinder contacts are isotropic.  Calibrated lower effective
    # friction approximates pneumatic-tire lateral scrub while preserving
    # longitudinal traction for four-wheel skid steering.
    friction_min = 0.25
    friction_max = 0.65


class AMR4WDNavigationEnv(DirectRLEnv):
    """Learn goal navigation without fixed paths in changing obstacle layouts."""

    cfg: AMR4WDNavigationEnvCfg

    FAILURE_NONE = 0
    FAILURE_COLLISION = 1
    FAILURE_BOUNDARY = 2
    FAILURE_FALLEN = 3
    FAILURE_TIMEOUT = 4
    FAILURE_INVALID_STATE = 5
    FAILURE_REASON_NAMES = {
        FAILURE_NONE: "none",
        FAILURE_COLLISION: "collision",
        FAILURE_BOUNDARY: "boundary",
        FAILURE_FALLEN: "fallen",
        FAILURE_TIMEOUT: "timeout",
        FAILURE_INVALID_STATE: "invalid_state",
    }

    _SCENARIO_KEYS = (
        "start_xy",
        "start_yaw",
        "goal_xy",
        "obstacle_centers",
        "obstacle_active",
        "obstacle_sizes",
        "motor_strength",
        "action_lag_alpha",
        "observation_bias",
        "friction",
    )

    def __init__(self, cfg: AMR4WDNavigationEnvCfg, render_mode: str | None = None, **kwargs):
        if not AMR4WD_USD_PATH.is_file():
            raise FileNotFoundError(f"AMR4WD USD missing: {AMR4WD_USD_PATH}")
        super().__init__(cfg, render_mode, **kwargs)
        self._wheel_ids, wheel_names = self.robot.find_joints(".*_wheel_joint")
        if tuple(wheel_names) != AMR4WD_WHEEL_JOINTS:
            raise RuntimeError(f"Expected {AMR4WD_WHEEL_JOINTS}, found {tuple(wheel_names)}")
        self._left_columns = [wheel_names.index("front_left_wheel_joint"), wheel_names.index("rear_left_wheel_joint")]
        self._right_columns = [wheel_names.index("front_right_wheel_joint"), wheel_names.index("rear_right_wheel_joint")]
        self._wheel_direction_signs = torch.tensor(
            self.cfg.wheel_direction_signs, dtype=torch.float32, device=self.device
        ).reshape(1, 4)
        obstacle_count = len(self.cfg.obstacle_sizes_xy)
        size_template = torch.tensor(self.cfg.obstacle_sizes_xy, device=self.device)
        self._obstacle_sizes = size_template.unsqueeze(0).repeat(self.num_envs, 1, 1)
        self._obstacle_centers = torch.zeros((self.num_envs, obstacle_count, 2), device=self.device)
        self._obstacle_active = torch.zeros((self.num_envs, obstacle_count), dtype=torch.bool, device=self.device)
        self._goal_positions = torch.zeros((self.num_envs, 2), device=self.device)
        self._scenario_start_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self._scenario_start_yaw = torch.zeros(self.num_envs, device=self.device)
        self._goal_marker_positions = torch.zeros((self.num_envs, 3), device=self.device)
        self._previous_distances = torch.zeros(self.num_envs, device=self.device)
        self._episode_initial_distances = torch.zeros(self.num_envs, device=self.device)
        self._episode_path_lengths = torch.zeros(self.num_envs, device=self.device)
        self._previous_metric_positions = torch.zeros((self.num_envs, 2), device=self.device)
        self._previous_actions = torch.zeros((self.num_envs, 2), device=self.device)
        self._delayed_actions = torch.zeros((self.num_envs, 2), device=self.device)
        self._invalid_action = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._motor_strength = torch.ones((self.num_envs, 4), device=self.device)
        self._wheel_velocity_targets = torch.zeros((self.num_envs, 4), device=self.device)
        self._action_lag_alpha = torch.full((self.num_envs,), 0.65, device=self.device)
        self._observation_bias = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        self._friction = torch.ones(self.num_envs, device=self.device)
        self._pending_reset_scenarios: dict[int, dict[str, torch.Tensor | float]] = {}
        self._episode_reward_sums = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in (
                "progress",
                "moving_away",
                "success",
                "collision",
                "boundary",
                "timeout",
                "invalid_state",
                "step",
                "action_smoothness",
                "excessive_steering",
                "energy",
                "stationary",
                "forward_velocity",
            )
        }
        self._owned_log_keys: set[str] = set()
        self.completed_terminal_distance = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.completed_terminal_position = torch.full((self.num_envs, 2), float("nan"), device=self.device)
        self.completed_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_boundary_failure = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_timeout = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_invalid_state = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.completed_failure_reason = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.completed_episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.completed_path_length = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.completed_initial_distance = torch.full((self.num_envs,), float("nan"), device=self.device)

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, torch.Tensor], dict]:
        """Reset queued retry scenarios only; otherwise retain Isaac Lab's full-reset behavior.

        Evaluators can queue one or more exact scenarios and then call ``reset()``.  Only
        queued environment IDs are reset, so unrelated vectorized environments keep their
        state.  A normal reset with an empty queue still resets every environment.
        """
        if not self._pending_reset_scenarios:
            return super().reset(seed=seed, options=options)
        if seed is not None:
            self.seed(seed)
        env_ids = torch.tensor(
            sorted(self._pending_reset_scenarios), dtype=torch.long, device=self.device
        )
        self._reset_idx(env_ids)
        self.reset_terminated[env_ids] = False
        self.reset_time_outs[env_ids] = False
        self.reset_buf[env_ids] = False
        self.scene.write_data_to_sim()
        self.sim.forward()
        if self.sim.has_rtx_sensors() and self.cfg.num_rerenders_on_reset > 0:
            for _ in range(self.cfg.num_rerenders_on_reset):
                self.sim.render()
        return self._get_observations(), self.extras

    def capture_scenario(self, env_id: int) -> dict[str, torch.Tensor | float]:
        """Return CPU-owned copy of episode scenario for deterministic retry."""
        self._validate_env_id(env_id)
        return {
            "start_xy": self._scenario_start_xy[env_id].detach().cpu().clone(),
            "start_yaw": float(self._scenario_start_yaw[env_id].item()),
            "goal_xy": self._goal_positions[env_id].detach().cpu().clone(),
            "obstacle_centers": self._obstacle_centers[env_id].detach().cpu().clone(),
            "obstacle_active": self._obstacle_active[env_id].detach().cpu().clone(),
            "obstacle_sizes": self._obstacle_sizes[env_id].detach().cpu().clone(),
            "motor_strength": self._motor_strength[env_id].detach().cpu().clone(),
            "action_lag_alpha": float(self._action_lag_alpha[env_id].item()),
            "observation_bias": self._observation_bias[env_id].detach().cpu().clone(),
            "friction": float(self._friction[env_id].item()),
        }

    def set_next_reset_scenario(
        self, env_id: int, scenario: dict[str, torch.Tensor | float]
    ) -> None:
        """Queue validated complete scenario for next reset of one environment."""
        self._validate_env_id(env_id)
        missing = set(self._SCENARIO_KEYS).difference(scenario)
        extra = set(scenario).difference(self._SCENARIO_KEYS)
        if missing or extra:
            raise ValueError(f"Scenario keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        normalized = {
            "start_xy": self._scenario_tensor(scenario["start_xy"], (2,), "start_xy"),
            "start_yaw": float(torch.as_tensor(scenario["start_yaw"]).item()),
            "goal_xy": self._scenario_tensor(scenario["goal_xy"], (2,), "goal_xy"),
            "obstacle_centers": self._scenario_tensor(
                scenario["obstacle_centers"], self._obstacle_centers.shape[1:], "obstacle_centers"
            ),
            "obstacle_active": self._scenario_tensor(
                scenario["obstacle_active"], self._obstacle_active.shape[1:], "obstacle_active", torch.bool
            ),
            "obstacle_sizes": self._scenario_tensor(
                scenario["obstacle_sizes"], self._obstacle_sizes.shape[1:], "obstacle_sizes"
            ),
            "motor_strength": self._scenario_tensor(scenario["motor_strength"], (4,), "motor_strength"),
            "action_lag_alpha": float(torch.as_tensor(scenario["action_lag_alpha"]).item()),
            "observation_bias": self._scenario_tensor(
                scenario["observation_bias"], (self.cfg.observation_space,), "observation_bias"
            ),
            "friction": float(torch.as_tensor(scenario["friction"]).item()),
        }
        for scalar_name in ("start_yaw", "action_lag_alpha", "friction"):
            if not torch.isfinite(torch.tensor(normalized[scalar_name])):
                raise ValueError(f"Scenario {scalar_name} must be finite")
        if not torch.allclose(
            normalized["obstacle_sizes"], self._obstacle_sizes[env_id].detach().cpu()
        ):
            raise ValueError("Obstacle sizes differ from fixed spawned cuboids")
        if not 0.0 <= normalized["action_lag_alpha"] <= 1.0:
            raise ValueError("Scenario action_lag_alpha must be within [0, 1]")
        if normalized["friction"] <= 0.0:
            raise ValueError("Scenario friction must be positive")
        if bool(torch.any(normalized["motor_strength"] <= 0.0)):
            raise ValueError("Scenario motor_strength must be positive")
        self._pending_reset_scenarios[env_id] = normalized

    def _setup_scene(self) -> None:
        self.robot = Articulation(self.cfg.robot_cfg)
        self.obstacles: list[RigidObject] = []
        for index, (size_x, size_y) in enumerate(self.cfg.obstacle_sizes_xy):
            obstacle_cfg = RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/Obstacle_{index:02d}",
                spawn=sim_utils.CuboidCfg(
                    size=(size_x, size_y, self.cfg.obstacle_height_m),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.30 + 0.04 * (index % 3), 0.33, 0.38)
                    ),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -2.0)),
            )
            self.obstacles.append(RigidObject(obstacle_cfg))
        goal_marker_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/GoalMarker",
            spawn=sim_utils.CylinderCfg(
                radius=self.cfg.goal_threshold,
                height=0.025,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.05, 0.95, 0.20)
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -2.0)),
        )
        self.goal_marker = RigidObject(goal_marker_cfg)
        spawn_ground_plane(
            "/World/ground",
            GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0, restitution=0.0
                )
            ),
        )
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        for index, obstacle in enumerate(self.obstacles):
            self.scene.rigid_objects[f"obstacle_{index:02d}"] = obstacle
        self.scene.rigid_objects["goal_marker"] = self.goal_marker
        light = sim_utils.DomeLightCfg(intensity=1850.0, color=(0.76, 0.79, 0.85))
        light.func("/World/Light", light)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._invalid_action = ~torch.all(torch.isfinite(actions), dim=-1)
        clipped = torch.nan_to_num(torch.clamp(actions, -1.0, 1.0), nan=0.0, posinf=1.0, neginf=-1.0)
        # Keep Isaac Lab's public action buffer truthful for logging and tools.
        self.actions = clipped.clone()
        alpha = self._action_lag_alpha.unsqueeze(-1)
        self._delayed_actions = alpha * self._delayed_actions + (1.0 - alpha) * clipped
        self._actions = self._delayed_actions

    def _apply_action(self) -> None:
        linear_velocity = self._actions[:, 0] * self.cfg.linear_velocity_limit
        angular_velocity = self._actions[:, 1] * self.cfg.angular_velocity_limit
        half_track = 0.5 * AMR4WD_TRACK_WIDTH_M
        left = (linear_velocity - angular_velocity * half_track) / AMR4WD_WHEEL_RADIUS_M
        right = (linear_velocity + angular_velocity * half_track) / AMR4WD_WHEEL_RADIUS_M
        targets = torch.empty((self.num_envs, 4), device=self.device)
        targets[:, self._left_columns] = left.unsqueeze(-1)
        targets[:, self._right_columns] = right.unsqueeze(-1)
        targets = targets * self._motor_strength * self._wheel_direction_signs
        self._wheel_velocity_targets = torch.clamp(
            targets, -self.cfg.wheel_target_limit_rad_s, self.cfg.wheel_target_limit_rad_s
        )
        self.robot.set_joint_velocity_target(
            self._wheel_velocity_targets, joint_ids=self._wheel_ids
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        local_pos = self._local_positions()
        yaw = self._yaw_from_quaternion(self.robot.data.root_quat_w)
        delta = self._goal_positions - local_pos
        distance = torch.linalg.vector_norm(delta, dim=-1)
        bearing = self._wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - yaw)
        ranges = range_observations(
            local_pos,
            yaw,
            self._obstacle_centers,
            self._obstacle_sizes,
            self._obstacle_active,
            self.cfg.range_sensor_max_m,
        )
        observation = torch.cat(
            (
                torch.stack(
                    (
                        distance / (2.0 * self.cfg.arena_half_extent),
                        torch.sin(bearing),
                        torch.cos(bearing),
                        self.robot.data.root_lin_vel_b[:, 0] / self.cfg.linear_velocity_limit,
                        self.robot.data.root_ang_vel_b[:, 2] / self.cfg.angular_velocity_limit,
                    ),
                    dim=-1,
                ),
                ranges,
            ),
            dim=-1,
        )
        observation = observation + self._observation_bias
        if self.cfg.observation_noise_std > 0.0:
            observation = observation + torch.randn_like(observation) * self.cfg.observation_noise_std
        return {"policy": torch.clamp(observation, -1.5, 1.5)}

    def _get_rewards(self) -> torch.Tensor:
        local_pos = self._local_positions()
        traveled = torch.linalg.vector_norm(local_pos - self._previous_metric_positions, dim=-1)
        self._episode_path_lengths += torch.where(
            torch.isfinite(traveled), torch.clamp(traveled, min=0.0, max=1.0), 0.0
        )
        self._previous_metric_positions = torch.where(
            torch.isfinite(local_pos), local_pos, self._previous_metric_positions
        )
        delta = self._goal_positions - local_pos
        distance = torch.linalg.vector_norm(delta, dim=-1)
        yaw = self._yaw_from_quaternion(self.robot.data.root_quat_w)
        bearing = self._wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - yaw)
        progress = self._previous_distances - distance
        collision = self._collision_mask(local_pos)
        success = distance < self.cfg.goal_threshold
        boundary = torch.any(torch.abs(local_pos) > self.cfg.arena_half_extent, dim=-1)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        invalid_state = self._invalid_state_mask()
        forward_velocity = self.robot.data.root_lin_vel_b[:, 0]
        yaw_rate = self.robot.data.root_ang_vel_b[:, 2]
        action_change = torch.sum(torch.square(self._actions - self._previous_actions), dim=-1)
        stationary = (torch.abs(forward_velocity) < 0.035) & (distance > self.cfg.goal_threshold)
        terms = {
            "progress": self.cfg.progress_scale * progress,
            "moving_away": self.cfg.moving_away_scale * torch.clamp(-progress, min=0.0),
            "success": self.cfg.success_reward * success.float(),
            "collision": self.cfg.collision_penalty * collision.float(),
            "boundary": self.cfg.boundary_penalty * boundary.float(),
            "timeout": self.cfg.timeout_penalty * timeout.float(),
            "invalid_state": self.cfg.invalid_state_penalty * invalid_state.float(),
            "step": torch.full_like(distance, self.cfg.step_penalty),
            "action_smoothness": self.cfg.action_smoothness_scale * action_change,
            "excessive_steering": self.cfg.excessive_steering_scale * torch.square(yaw_rate),
            "energy": self.cfg.energy_scale * torch.sum(torch.square(self._actions), dim=-1),
            "stationary": self.cfg.stationary_penalty * stationary.float(),
            "forward_velocity": self.cfg.forward_velocity_scale
            * torch.clamp(forward_velocity, min=0.0)
            * torch.clamp(torch.cos(bearing), min=0.0),
        }
        reward = torch.zeros_like(distance)
        for name, term in terms.items():
            finite_term = torch.nan_to_num(term, nan=0.0, posinf=0.0, neginf=0.0)
            reward += finite_term
            self._episode_reward_sums[name] += finite_term
        self._clear_owned_logs()
        self._previous_distances = torch.where(
            torch.isfinite(distance), distance, self._previous_distances
        )
        self._previous_actions = self._actions.clone()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        local_pos = self._local_positions()
        distance = torch.linalg.vector_norm(self._goal_positions - local_pos, dim=-1)
        success = distance < self.cfg.goal_threshold
        collision = self._collision_mask(local_pos)
        boundary = torch.any(torch.abs(local_pos) > self.cfg.arena_half_extent, dim=-1)
        fallen = self.robot.data.root_pos_w[:, 2] < 0.10
        invalid_state = self._invalid_state_mask()
        terminated = success | collision | boundary | fallen | invalid_state
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        ended = terminated | truncated
        self.completed_terminal_distance = torch.where(ended, distance, self.completed_terminal_distance)
        self.completed_terminal_position = torch.where(
            ended.unsqueeze(-1), local_pos, self.completed_terminal_position
        )
        self.completed_success = torch.where(ended, success, self.completed_success)
        self.completed_collision = torch.where(ended, collision, self.completed_collision)
        self.completed_boundary_failure = torch.where(ended, boundary | fallen, self.completed_boundary_failure)
        self.completed_timeout = torch.where(ended, truncated & ~terminated, self.completed_timeout)
        self.completed_invalid_state = torch.where(ended, invalid_state, self.completed_invalid_state)
        reason = torch.full_like(self.completed_failure_reason, self.FAILURE_NONE)
        reason = torch.where(truncated & ~terminated, self.FAILURE_TIMEOUT, reason)
        reason = torch.where(fallen, self.FAILURE_FALLEN, reason)
        reason = torch.where(boundary, self.FAILURE_BOUNDARY, reason)
        reason = torch.where(collision, self.FAILURE_COLLISION, reason)
        reason = torch.where(invalid_state, self.FAILURE_INVALID_STATE, reason)
        self.completed_failure_reason = torch.where(ended, reason, self.completed_failure_reason)
        self.completed_episode_steps = torch.where(
            ended, self.episode_length_buf.clone(), self.completed_episode_steps
        )
        self.completed_path_length = torch.where(
            ended, self._episode_path_lengths, self.completed_path_length
        )
        self.completed_initial_distance = torch.where(
            ended, self._episode_initial_distances, self.completed_initial_distance
        )
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        count = len(env_ids_tensor)
        self._log_completed_episodes(env_ids_tensor)
        start = self._sample_positions(count)
        goal = self._sample_positions(count)
        for _ in range(64):
            too_close = torch.linalg.vector_norm(goal - start, dim=-1) < self.cfg.start_goal_min_distance
            if not bool(torch.any(too_close)):
                break
            goal[too_close] = self._sample_positions(int(torch.sum(too_close).item()))
        self._randomize_obstacles(env_ids_tensor, start, goal)
        level = self._curriculum_level()
        goal_heading = torch.atan2(goal[:, 1] - start[:, 1], goal[:, 0] - start[:, 0])
        if self.cfg.randomize_full_obstacle_range or self.cfg.force_max_obstacles or level >= 3:
            yaw = torch.rand(count, device=self.device) * (2.0 * torch.pi) - torch.pi
        else:
            heading_half_range = 0.35 if level == 0 else 1.10 if level == 1 else 2.10
            yaw = goal_heading + torch.empty(count, device=self.device).uniform_(
                -heading_half_range, heading_half_range
            )
            yaw = self._wrap_to_pi(yaw)

        root_state = self.robot.data.default_root_state[env_ids_tensor].clone()
        root_state[:, :2] = start + self.scene.env_origins[env_ids_tensor, :2]
        root_state[:, 2] = AMR4WD_RESET_BASE_HEIGHT_M
        root_state[:, 3] = torch.cos(yaw / 2.0)
        root_state[:, 4:6] = 0.0
        root_state[:, 6] = torch.sin(yaw / 2.0)
        root_state[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids_tensor)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids_tensor)
        self.robot.write_joint_state_to_sim(
            self.robot.data.default_joint_pos[env_ids_tensor],
            self.robot.data.default_joint_vel[env_ids_tensor],
            None,
            env_ids_tensor,
        )
        self._randomize_friction(env_ids_tensor)
        self._goal_positions[env_ids_tensor] = goal
        self._goal_marker_positions[env_ids_tensor, :2] = goal + self.scene.env_origins[env_ids_tensor, :2]
        self._goal_marker_positions[env_ids_tensor, 2] = 0.018
        self._write_goal_marker_poses(env_ids_tensor)
        self._previous_distances[env_ids_tensor] = torch.linalg.vector_norm(goal - start, dim=-1)
        self._episode_initial_distances[env_ids_tensor] = self._previous_distances[env_ids_tensor]
        self._episode_path_lengths[env_ids_tensor] = 0.0
        self._previous_metric_positions[env_ids_tensor] = start
        self._previous_actions[env_ids_tensor] = 0.0
        self._delayed_actions[env_ids_tensor] = 0.0
        self._wheel_velocity_targets[env_ids_tensor] = 0.0
        self.robot.set_joint_velocity_target(
            torch.zeros((count, 4), device=self.device),
            joint_ids=self._wheel_ids,
            env_ids=env_ids_tensor,
        )
        self._invalid_action[env_ids_tensor] = False
        self._motor_strength[env_ids_tensor] = torch.empty((count, 4), device=self.device).uniform_(
            self.cfg.motor_strength_min, self.cfg.motor_strength_max
        )
        self._action_lag_alpha[env_ids_tensor] = torch.empty(count, device=self.device).uniform_(
            self.cfg.action_lag_alpha_min, self.cfg.action_lag_alpha_max
        )
        self._observation_bias[env_ids_tensor] = torch.randn(
            (count, self.cfg.observation_space), device=self.device
        ) * self.cfg.observation_bias_std
        self._scenario_start_xy[env_ids_tensor] = start
        self._scenario_start_yaw[env_ids_tensor] = yaw
        for env_id in env_ids_tensor.tolist():
            scenario = self._pending_reset_scenarios.get(env_id)
            if scenario is not None:
                self._restore_scenario(env_id, scenario)
                del self._pending_reset_scenarios[env_id]

    def _randomize_obstacles(self, env_ids: torch.Tensor, start: torch.Tensor, goal: torch.Tensor) -> None:
        count, total = len(env_ids), len(self.obstacles)
        level = self._curriculum_level()
        if self.cfg.force_max_obstacles:
            counts = torch.full((count,), level, dtype=torch.long, device=self.device)
        else:
            lower = max(1, self.cfg.min_obstacles) if self.cfg.randomize_full_obstacle_range else self.cfg.min_obstacles
            counts = torch.randint(lower, level + 1, (count,), device=self.device)
        active = torch.zeros((count, total), dtype=torch.bool, device=self.device)
        active[:, 0] = counts > 0
        if total > 1:
            scores = torch.rand((count, total - 1), device=self.device)
            ranks = torch.argsort(torch.argsort(scores, dim=1), dim=1)
            active[:, 1:] = ranks < (counts - 1).unsqueeze(-1)
        centers = self._sample_positions(count * total).reshape(count, total, 2)
        direction = goal - start
        norm = torch.clamp(torch.linalg.vector_norm(direction, dim=-1, keepdim=True), min=1e-6)
        perpendicular = torch.cat((-direction[:, 1:2], direction[:, 0:1]), dim=-1) / norm
        if level <= 1 and not (self.cfg.randomize_full_obstacle_range or self.cfg.force_max_obstacles):
            side = torch.where(
                torch.rand((count, 1), device=self.device) < 0.5,
                torch.full((count, 1), -1.0, device=self.device),
                torch.ones((count, 1), device=self.device),
            )
            offset = side * torch.empty((count, 1), device=self.device).uniform_(0.90, 1.35)
        elif level == 2 and not self.cfg.randomize_full_obstacle_range:
            offset = torch.empty((count, 1), device=self.device).uniform_(-0.90, 0.90)
        else:
            offset = torch.empty((count, 1), device=self.device).uniform_(-0.45, 0.45)
        centers[:, 0] = (start + goal) / 2.0 + perpendicular * offset
        centers[:, 0] = torch.clamp(centers[:, 0], -self.cfg.arena_half_extent * 0.72, self.cfg.arena_half_extent * 0.72)
        sizes = self._obstacle_sizes[env_ids]
        for _ in range(48):
            start_hit = rectangle_collision_mask(start, centers, sizes, active, self.cfg.robot_collision_radius_m + 0.18)
            goal_hit = rectangle_collision_mask(goal, centers, sizes, active, self.cfg.robot_collision_radius_m + 0.18)
            invalid_env = start_hit | goal_hit
            if not bool(torch.any(invalid_env)):
                break
            # Keep guaranteed middle obstacle; resample start/goal-unsafe extra blocks.
            centers[invalid_env, 1:] = self._sample_positions(int(torch.sum(invalid_env).item()) * (total - 1)).reshape(
                int(torch.sum(invalid_env).item()), total - 1, 2
            )
        self._obstacle_centers[env_ids] = centers
        self._obstacle_active[env_ids] = active
        for slot, obstacle in enumerate(self.obstacles):
            state = obstacle.data.default_root_state[env_ids].clone()
            state[:, :2] = centers[:, slot] + self.scene.env_origins[env_ids, :2]
            state[:, 2] = torch.where(
                active[:, slot],
                torch.full((count,), self.cfg.obstacle_height_m / 2.0, device=self.device),
                torch.full((count,), -2.0, device=self.device),
            )
            state[:, 3] = 1.0
            state[:, 4:7] = 0.0
            state[:, 7:] = 0.0
            obstacle.write_root_pose_to_sim(state[:, :7], env_ids)
            obstacle.write_root_velocity_to_sim(state[:, 7:], env_ids)

    def _randomize_friction(self, env_ids: torch.Tensor) -> None:
        friction = torch.empty((len(env_ids),), device=self.device).uniform_(
            self.cfg.friction_min, self.cfg.friction_max
        )
        self._set_friction(env_ids, friction)

    def _set_friction(self, env_ids: torch.Tensor, friction: torch.Tensor) -> None:
        """Apply and remember one friction value per requested environment."""
        env_ids_cpu = env_ids.detach().cpu()
        friction_cpu = friction.detach().cpu().reshape(-1, 1)
        materials = self.robot.root_physx_view.get_material_properties()
        materials[env_ids_cpu, :, 0] = friction_cpu
        materials[env_ids_cpu, :, 1] = friction_cpu
        materials[env_ids_cpu, :, 2] = 0.0
        self.robot.root_physx_view.set_material_properties(materials, env_ids_cpu)
        self._friction[env_ids] = friction.to(self.device)

    def _restore_scenario(
        self, env_id: int, scenario: dict[str, torch.Tensor | float]
    ) -> None:
        """Restore one validated scenario without modifying other environments."""
        env_ids = torch.tensor([env_id], dtype=torch.long, device=self.device)
        start = torch.as_tensor(scenario["start_xy"], device=self.device).reshape(1, 2)
        yaw = torch.as_tensor(scenario["start_yaw"], device=self.device).reshape(1)
        goal = torch.as_tensor(scenario["goal_xy"], device=self.device).reshape(1, 2)
        centers = torch.as_tensor(scenario["obstacle_centers"], device=self.device).reshape(
            1, *self._obstacle_centers.shape[1:]
        )
        active = torch.as_tensor(
            scenario["obstacle_active"], device=self.device, dtype=torch.bool
        ).reshape(1, *self._obstacle_active.shape[1:])
        sizes = torch.as_tensor(scenario["obstacle_sizes"], device=self.device).reshape(
            1, *self._obstacle_sizes.shape[1:]
        )

        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :2] = start + self.scene.env_origins[env_ids, :2]
        root_state[:, 2] = AMR4WD_RESET_BASE_HEIGHT_M
        root_state[:, 3] = torch.cos(yaw / 2.0)
        root_state[:, 4:6] = 0.0
        root_state[:, 6] = torch.sin(yaw / 2.0)
        root_state[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(
            self.robot.data.default_joint_pos[env_ids],
            self.robot.data.default_joint_vel[env_ids],
            None,
            env_ids,
        )

        self._scenario_start_xy[env_id] = start[0]
        self._scenario_start_yaw[env_id] = yaw[0]
        self._goal_positions[env_id] = goal[0]
        self._goal_marker_positions[env_id, :2] = goal[0] + self.scene.env_origins[env_id, :2]
        self._goal_marker_positions[env_id, 2] = 0.018
        self._obstacle_centers[env_id] = centers[0]
        self._obstacle_active[env_id] = active[0]
        self._obstacle_sizes[env_id] = sizes[0]
        for slot, obstacle in enumerate(self.obstacles):
            state = obstacle.data.default_root_state[env_ids].clone()
            state[:, :2] = centers[:, slot] + self.scene.env_origins[env_ids, :2]
            state[:, 2] = torch.where(
                active[:, slot],
                torch.full((1,), self.cfg.obstacle_height_m / 2.0, device=self.device),
                torch.full((1,), -2.0, device=self.device),
            )
            state[:, 3] = 1.0
            state[:, 4:7] = 0.0
            state[:, 7:] = 0.0
            obstacle.write_root_pose_to_sim(state[:, :7], env_ids)
            obstacle.write_root_velocity_to_sim(state[:, 7:], env_ids)
        self._write_goal_marker_poses(env_ids)

        self._motor_strength[env_id] = torch.as_tensor(
            scenario["motor_strength"], device=self.device
        )
        self._action_lag_alpha[env_id] = float(scenario["action_lag_alpha"])
        self._observation_bias[env_id] = torch.as_tensor(
            scenario["observation_bias"], device=self.device
        )
        self._set_friction(
            env_ids, torch.tensor([float(scenario["friction"])], device=self.device)
        )
        self._previous_distances[env_id] = torch.linalg.vector_norm(goal[0] - start[0])
        self._episode_initial_distances[env_id] = self._previous_distances[env_id]
        self._episode_path_lengths[env_id] = 0.0
        self._previous_metric_positions[env_id] = start[0]
        self._previous_actions[env_id] = 0.0
        self._delayed_actions[env_id] = 0.0
        self._wheel_velocity_targets[env_id] = 0.0
        self.robot.set_joint_velocity_target(
            torch.zeros((1, 4), device=self.device),
            joint_ids=self._wheel_ids,
            env_ids=env_ids,
        )
        self.actions[env_id] = 0.0
        if hasattr(self, "_actions"):
            self._actions[env_id] = 0.0
        self.completed_terminal_distance[env_id] = float("nan")
        self.completed_terminal_position[env_id] = float("nan")
        self.completed_success[env_id] = False
        self.completed_collision[env_id] = False
        self.completed_boundary_failure[env_id] = False
        self.completed_timeout[env_id] = False
        self.completed_invalid_state[env_id] = False
        self.completed_failure_reason[env_id] = self.FAILURE_NONE
        self.completed_episode_steps[env_id] = 0
        self.completed_path_length[env_id] = float("nan")
        self.completed_initial_distance[env_id] = float("nan")

    def _invalid_state_mask(self) -> torch.Tensor:
        """Flag non-finite robot, task, and action state before it reaches policy code."""
        tensors = (
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
            self.robot.data.root_lin_vel_b,
            self.robot.data.root_ang_vel_b,
            self.robot.data.joint_pos,
            self.robot.data.joint_vel,
            self._goal_positions,
            self._obstacle_centers,
            self._obstacle_sizes,
            self._motor_strength,
            self._action_lag_alpha.unsqueeze(-1),
            self._observation_bias,
            self._delayed_actions,
        )
        invalid = self._invalid_action.clone()
        for value in tensors:
            invalid |= ~torch.all(torch.isfinite(value.reshape(self.num_envs, -1)), dim=-1)
        return invalid

    def _write_goal_marker_poses(self, env_ids: torch.Tensor) -> None:
        """Move collision-free kinematic goal discs without point instancers."""
        state = self.goal_marker.data.default_root_state[env_ids].clone()
        state[:, :3] = self._goal_marker_positions[env_ids]
        state[:, 3] = 1.0
        state[:, 4:7] = 0.0
        state[:, 7:] = 0.0
        self.goal_marker.write_root_pose_to_sim(state[:, :7], env_ids)
        self.goal_marker.write_root_velocity_to_sim(state[:, 7:], env_ids)

    def _log_completed_episodes(self, env_ids: torch.Tensor) -> None:
        """Publish reset-scoped term totals through Isaac Lab/RSL-RL extras."""
        if len(env_ids) == 0:
            return
        log = self.extras.setdefault("log", {})
        for name, values in self._episode_reward_sums.items():
            key = f"Episode_Reward/{name}"
            log[key] = torch.mean(values[env_ids])
            self._owned_log_keys.add(key)
            values[env_ids] = 0.0
        termination_values = {
            "success": self.completed_success[env_ids],
            "collision": self.completed_collision[env_ids],
            "boundary": self.completed_boundary_failure[env_ids],
            "timeout": self.completed_timeout[env_ids],
            "invalid_state": self.completed_invalid_state[env_ids],
        }
        for name, values in termination_values.items():
            key = f"Episode_Termination/{name}"
            log[key] = torch.mean(values.float())
            self._owned_log_keys.add(key)
        ended = torch.isfinite(self.completed_terminal_distance[env_ids])
        if bool(torch.any(ended)):
            completed_ids = env_ids[ended]
            failed = ~self.completed_success[completed_ids]
            key = "Episode_Termination/failure"
            log[key] = torch.mean(failed.float())
            self._owned_log_keys.add(key)
            key = "Episode_Metric/final_distance_m"
            log[key] = torch.mean(self.completed_terminal_distance[completed_ids])
            self._owned_log_keys.add(key)
            key = "Episode_Metric/episode_duration_s"
            log[key] = torch.mean(self.completed_episode_steps[completed_ids].float()) * self.step_dt
            self._owned_log_keys.add(key)
            successful_ids = completed_ids[self.completed_success[completed_ids]]
            if len(successful_ids) > 0:
                key = "Episode_Metric/time_to_goal_s"
                log[key] = torch.mean(self.completed_episode_steps[successful_ids].float()) * self.step_dt
                self._owned_log_keys.add(key)
                path_length = torch.clamp(self.completed_path_length[successful_ids], min=1.0e-6)
                efficiency = torch.clamp(
                    (
                        self.completed_initial_distance[successful_ids]
                        - self.completed_terminal_distance[successful_ids]
                    )
                    / path_length,
                    0.0,
                    1.0,
                )
                key = "Episode_Metric/path_efficiency"
                log[key] = torch.mean(efficiency)
                self._owned_log_keys.add(key)

    def _clear_owned_logs(self) -> None:
        """Prevent reset-only metrics being replayed on later non-reset steps."""
        log = self.extras.get("log")
        if not isinstance(log, dict):
            return
        for key in self._owned_log_keys:
            log.pop(key, None)

    def _validate_env_id(self, env_id: int) -> None:
        if not isinstance(env_id, int) or isinstance(env_id, bool):
            raise TypeError("env_id must be an int")
        if env_id < 0 or env_id >= self.num_envs:
            raise IndexError(f"env_id {env_id} outside [0, {self.num_envs})")

    @staticmethod
    def _scenario_tensor(
        value: torch.Tensor | float,
        expected_shape: torch.Size | tuple[int, ...],
        name: str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=dtype, device="cpu").detach().clone()
        if tuple(tensor.shape) != tuple(expected_shape):
            raise ValueError(
                f"Scenario {name} shape must be {tuple(expected_shape)}, got {tuple(tensor.shape)}"
            )
        if dtype != torch.bool and not bool(torch.all(torch.isfinite(tensor))):
            raise ValueError(f"Scenario {name} must contain only finite values")
        return tensor

    def _sample_positions(self, count: int) -> torch.Tensor:
        margin = self.cfg.arena_half_extent * 0.78
        return torch.empty((count, 2), device=self.device).uniform_(-margin, margin)

    def _curriculum_level(self) -> int:
        """Return current obstacle level; evaluation modes use the full range."""
        if self.cfg.force_max_obstacles or self.cfg.randomize_full_obstacle_range:
            return self.cfg.max_obstacles
        return min(
            self.cfg.max_obstacles,
            self.cfg.min_obstacles
            + int(self.common_step_counter // self.cfg.curriculum_steps_per_level),
        )

    def _local_positions(self) -> torch.Tensor:
        return self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]

    def _collision_mask(self, local_positions: torch.Tensor) -> torch.Tensor:
        return rectangle_collision_mask(
            local_positions,
            self._obstacle_centers,
            self._obstacle_sizes,
            self._obstacle_active,
            self.cfg.robot_collision_radius_m,
        )

    @staticmethod
    def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    @staticmethod
    def _yaw_from_quaternion(quat_wxyz: torch.Tensor) -> torch.Tensor:
        w, x, y, z = quat_wxyz.unbind(dim=-1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

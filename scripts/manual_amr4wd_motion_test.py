"""Verify AMR4WD forward, reverse, arc turns, rotate-in-place, and stop in PhysX."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--phase_steps", type=int, default=300)
parser.add_argument("--stop_steps", type=int, default=360)
parser.add_argument(
    "--friction",
    type=float,
    default=None,
    help="Optional uniform robot-shape static/dynamic friction for skid-steer calibration.",
)
parser.add_argument("--output", default="artifacts/verification/manual_motion.json")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


WHEEL_EFFORT_LIMIT_NM = 18.0
WHEEL_VELOCITY_LIMIT_RAD_S = 28.0
WHEEL_TARGET_LIMIT_RAD_S = 14.0
WHEEL_VELOCITY_LIMIT_TOLERANCE_RAD_S = 0.5
WHEEL_EFFORT_LIMIT_TOLERANCE_NM = 0.25
MIN_TRANSLATION_M = 0.02
MIN_TURN_RAD = 0.01
MAX_STRAIGHT_LATERAL_DRIFT_M = 0.08
MAX_ROTATE_TRANSLATION_M = 0.12
MAX_TILT_RAD = math.radians(20.0)
MAX_BASE_HEIGHT_ERROR_M = 0.08
MIN_SIGNED_WHEEL_SPEED_RAD_S = 0.05
MAX_FRONT_REAR_SPEED_MISMATCH_RAD_S = 1.5
STOPPED_WHEEL_SPEED_RAD_S = 1.0
STOP_SPEED_RATIO = 0.20


def _wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def main() -> None:
    """Run isolated motion commands and fail if any direction/stop check is wrong."""
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

    from src.isaac_lab.amr4wd_asset import (
        AMR4WD_RESET_BASE_HEIGHT_M,
        AMR4WD_TRACK_WIDTH_M,
        AMR4WD_USD_PATH,
        AMR4WD_WHEEL_EFFORT_LIMIT_NM,
        AMR4WD_WHEELBASE_M,
        AMR4WD_WHEEL_JOINTS,
        AMR4WD_WHEEL_RADIUS_M,
        AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD,
        AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S,
    )
    from src.isaac_lab.deployment_contract import (
        ACTION_CONTRACT_VERSION,
        DEFAULT_AMR4WD_POLICY_CONTRACT,
        normalized_action_to_body_twist,
        normalized_action_to_four_wheel_velocities_rad_s,
    )

    if args.phase_steps < 30 or args.stop_steps < 30:
        raise ValueError("phase and stop steps must be at least 30")
    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0))
    spawn_ground_plane("/World/ground", GroundPlaneCfg())
    light = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.76, 0.79, 0.85))
    light.func("/World/Light", light)
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/AMR4WD",
            spawn=sim_utils.UsdFileCfg(usd_path=str(AMR4WD_USD_PATH)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, AMR4WD_RESET_BASE_HEIGHT_M)
            ),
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
    )
    sim.reset()
    wheel_ids, wheel_names = robot.find_joints(".*_wheel_joint")
    if tuple(wheel_names) != AMR4WD_WHEEL_JOINTS:
        raise RuntimeError(f"Unexpected wheels: {wheel_names}")
    if args.friction is not None:
        if not math.isfinite(args.friction) or args.friction <= 0.0:
            raise ValueError("friction must be finite and positive")
        material_properties = robot.root_physx_view.get_material_properties()
        material_properties[:, :, 0] = args.friction
        material_properties[:, :, 1] = args.friction
        material_properties[:, :, 2] = 0.0
        robot.root_physx_view.set_material_properties(
            material_properties, torch.tensor([0], dtype=torch.int32)
        )

    def root_pose() -> tuple[float, float, float, float, float, float]:
        """Return root x/y/z and roll/pitch/yaw from Isaac's wxyz quaternion."""
        position = robot.data.root_pos_w[0]
        w, x, y, z = robot.data.root_quat_w[0]
        roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return (
            float(position[0].item()),
            float(position[1].item()),
            float(position[2].item()),
            float(roll.item()),
            float(pitch.item()),
            float(yaw.item()),
        )

    def reset_robot() -> None:
        root = robot.data.default_root_state.clone()
        root[:, :3] = torch.tensor(
            [[0.0, 0.0, AMR4WD_RESET_BASE_HEIGHT_M]], device=robot.device
        )
        root[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=robot.device)
        root[:, 7:] = 0.0
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        robot.reset()
        for _ in range(30):
            robot.set_joint_velocity_target(
                torch.zeros((1, 4), device=robot.device), joint_ids=wheel_ids
            )
            robot.write_data_to_sim()
            sim.step(render=not args.headless)
            robot.update(sim.cfg.dt)

    def apply(action: tuple[float, float], steps: int) -> dict[str, object]:
        start = root_pose()
        body_twist = normalized_action_to_body_twist(action)
        velocity_targets = torch.tensor(
            normalized_action_to_four_wheel_velocities_rad_s(action),
            device=robot.device,
        ).unsqueeze(0)
        initial_wheel_velocity = robot.data.joint_vel[0, wheel_ids].clone()
        peak_wheel_velocity = torch.zeros(4, device=robot.device)
        peak_applied_effort = torch.zeros(4, device=robot.device)
        wheel_velocity_sum = torch.zeros(4, device=robot.device)
        max_root_linear_velocity = 0.0
        max_root_angular_velocity = 0.0
        max_abs_roll = abs(start[3])
        max_abs_pitch = abs(start[4])
        min_base_height = start[2]
        max_base_height = start[2]
        all_finite = True
        for _ in range(steps):
            robot.set_joint_velocity_target(velocity_targets, joint_ids=wheel_ids)
            robot.write_data_to_sim()
            sim.step(render=not args.headless)
            robot.update(sim.cfg.dt)
            wheel_velocity = robot.data.joint_vel[0, wheel_ids]
            applied_effort = robot.data.applied_torque[0, wheel_ids]
            wheel_velocity_sum += wheel_velocity
            peak_wheel_velocity = torch.maximum(peak_wheel_velocity, torch.abs(wheel_velocity))
            peak_applied_effort = torch.maximum(peak_applied_effort, torch.abs(applied_effort))
            max_root_linear_velocity = max(
                max_root_linear_velocity,
                float(torch.linalg.vector_norm(robot.data.root_lin_vel_w[0]).item()),
            )
            max_root_angular_velocity = max(
                max_root_angular_velocity,
                float(torch.linalg.vector_norm(robot.data.root_ang_vel_w[0]).item()),
            )
            current = root_pose()
            max_abs_roll = max(max_abs_roll, abs(current[3]))
            max_abs_pitch = max(max_abs_pitch, abs(current[4]))
            min_base_height = min(min_base_height, current[2])
            max_base_height = max(max_base_height, current[2])
            state_tensors = (
                robot.data.root_pos_w[0],
                robot.data.root_quat_w[0],
                robot.data.root_lin_vel_w[0],
                robot.data.root_ang_vel_w[0],
                wheel_velocity,
                applied_effort,
            )
            all_finite = all_finite and all(
                bool(torch.isfinite(value).all().item()) for value in state_tensors
            )
        end = root_pose()
        final_wheel_velocity = robot.data.joint_vel[0, wheel_ids]
        delta_x = end[0] - start[0]
        delta_y = end[1] - start[1]
        return {
            "action": list(action),
            "body_twist_command_v_mps_omega_radps": body_twist.tolist(),
            "wheel_velocity_targets_rad_s": velocity_targets[0].detach().cpu().tolist(),
            "start_pose_xyz_rpy": list(start),
            "end_pose_xyz_rpy": list(end),
            "delta_x_m": delta_x,
            "delta_y_m": delta_y,
            "translation_m": math.hypot(delta_x, delta_y),
            "delta_yaw_rad": _wrap_to_pi(end[5] - start[5]),
            "initial_wheel_velocity_rad_s": initial_wheel_velocity.detach().cpu().tolist(),
            "mean_wheel_velocity_rad_s": (wheel_velocity_sum / steps).detach().cpu().tolist(),
            "final_wheel_velocity_rad_s": final_wheel_velocity.detach().cpu().tolist(),
            "peak_abs_wheel_velocity_by_joint_rad_s": peak_wheel_velocity.detach().cpu().tolist(),
            "peak_abs_wheel_velocity_rad_s": float(peak_wheel_velocity.max().item()),
            "peak_abs_applied_effort_by_joint_nm": peak_applied_effort.detach().cpu().tolist(),
            "peak_abs_applied_effort_nm": float(peak_applied_effort.max().item()),
            "final_max_abs_wheel_velocity_rad_s": float(torch.abs(final_wheel_velocity).max().item()),
            "max_root_linear_velocity_mps": max_root_linear_velocity,
            "max_root_angular_velocity_rad_s": max_root_angular_velocity,
            "max_abs_roll_rad": max_abs_roll,
            "max_abs_pitch_rad": max_abs_pitch,
            "min_base_height_m": min_base_height,
            "max_base_height_m": max_base_height,
            "all_state_values_finite": all_finite,
        }

    results: dict[str, dict[str, object]] = {}
    commands = {
        "forward": (0.35, 0.0),
        "reverse": (-0.35, 0.0),
        "positive_arc_turn": (0.25, 0.25),
        "negative_arc_turn": (0.25, -0.25),
        "rotate_in_place": (0.0, 0.35),
    }
    for name, action in commands.items():
        reset_robot()
        results[name] = apply(action, args.phase_steps)

    reset_robot()
    apply((0.35, 0.0), args.phase_steps)
    results["stop"] = apply((0.0, 0.0), args.stop_steps)

    def mean_wheels(name: str) -> list[float]:
        return [float(value) for value in results[name]["mean_wheel_velocity_rad_s"]]

    def pair_consistent(values: list[float]) -> bool:
        return (
            abs(values[0] - values[2]) <= MAX_FRONT_REAR_SPEED_MISMATCH_RAD_S
            and abs(values[1] - values[3]) <= MAX_FRONT_REAR_SPEED_MISMATCH_RAD_S
        )

    forward_wheels = mean_wheels("forward")
    reverse_wheels = mean_wheels("reverse")
    rotate_wheels = mean_wheels("rotate_in_place")
    motion_results = [result for name, result in results.items() if name != "stop"]
    all_results = list(results.values())
    max_commanded_wheel_target = max(
        abs(float(target))
        for result in all_results
        for target in result["wheel_velocity_targets_rad_s"]
    )
    max_applied_effort = max(
        float(result["peak_abs_applied_effort_nm"]) for result in all_results
    )
    stop_initial_speed = max(abs(float(value)) for value in results["stop"]["initial_wheel_velocity_rad_s"])
    stop_final_speed = float(results["stop"]["final_max_abs_wheel_velocity_rad_s"])

    checks = {
        "forward_translation": float(results["forward"]["delta_x_m"]) > MIN_TRANSLATION_M,
        "forward_straightness": abs(float(results["forward"]["delta_y_m"])) <= MAX_STRAIGHT_LATERAL_DRIFT_M,
        "reverse_translation": float(results["reverse"]["delta_x_m"]) < -MIN_TRANSLATION_M,
        "reverse_straightness": abs(float(results["reverse"]["delta_y_m"])) <= MAX_STRAIGHT_LATERAL_DRIFT_M,
        "positive_arc_turn": (
            float(results["positive_arc_turn"]["delta_yaw_rad"]) > MIN_TURN_RAD
            and float(results["positive_arc_turn"]["translation_m"]) > MIN_TRANSLATION_M
        ),
        "negative_arc_turn": (
            float(results["negative_arc_turn"]["delta_yaw_rad"]) < -MIN_TURN_RAD
            and float(results["negative_arc_turn"]["translation_m"]) > MIN_TRANSLATION_M
        ),
        "rotate_in_place": (
            float(results["rotate_in_place"]["delta_yaw_rad"]) > 2.0 * MIN_TURN_RAD
            and float(results["rotate_in_place"]["translation_m"]) <= MAX_ROTATE_TRANSLATION_M
        ),
        "forward_wheel_direction": all(value > MIN_SIGNED_WHEEL_SPEED_RAD_S for value in forward_wheels),
        "reverse_wheel_direction": all(value < -MIN_SIGNED_WHEEL_SPEED_RAD_S for value in reverse_wheels),
        "rotate_wheel_direction": (
            rotate_wheels[0] < -MIN_SIGNED_WHEEL_SPEED_RAD_S
            and rotate_wheels[2] < -MIN_SIGNED_WHEEL_SPEED_RAD_S
            and rotate_wheels[1] > MIN_SIGNED_WHEEL_SPEED_RAD_S
            and rotate_wheels[3] > MIN_SIGNED_WHEEL_SPEED_RAD_S
        ),
        "front_rear_wheel_consistency": all(
            pair_consistent(mean_wheels(name))
            for name in ("forward", "reverse", "positive_arc_turn", "negative_arc_turn", "rotate_in_place")
        ),
        "stop": (
            stop_final_speed < STOPPED_WHEEL_SPEED_RAD_S
            and stop_final_speed <= max(0.05, STOP_SPEED_RATIO * stop_initial_speed)
        ),
        "wheel_velocity_limit": all(
            float(result["peak_abs_wheel_velocity_rad_s"])
            <= WHEEL_VELOCITY_LIMIT_RAD_S + WHEEL_VELOCITY_LIMIT_TOLERANCE_RAD_S
            for result in motion_results
        ),
        "wheel_target_limit": max_commanded_wheel_target <= WHEEL_TARGET_LIMIT_RAD_S,
        "wheel_effort_limit": (
            max_applied_effort <= WHEEL_EFFORT_LIMIT_NM + WHEEL_EFFORT_LIMIT_TOLERANCE_NM
        ),
        "all_state_values_finite": all(bool(result["all_state_values_finite"]) for result in all_results),
        "root_tilt_stable": all(
            float(result["max_abs_roll_rad"]) <= MAX_TILT_RAD
            and float(result["max_abs_pitch_rad"]) <= MAX_TILT_RAD
            for result in all_results
        ),
        "root_height_stable": all(
            abs(float(result["min_base_height_m"]) - AMR4WD_RESET_BASE_HEIGHT_M)
            <= MAX_BASE_HEIGHT_ERROR_M
            and abs(float(result["max_base_height_m"]) - AMR4WD_RESET_BASE_HEIGHT_M)
            <= MAX_BASE_HEIGHT_ERROR_M
            for result in all_results
        ),
    }
    report = {
        "schema_version": 3,
        "robot": "amr4wd_research_platform",
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "wheel_joint_names": list(wheel_names),
        "physical_contract": {
            "wheel_radius_m": AMR4WD_WHEEL_RADIUS_M,
            "track_width_m": AMR4WD_TRACK_WIDTH_M,
            "wheelbase_m": AMR4WD_WHEELBASE_M,
            "wheel_effort_limit_nm": WHEEL_EFFORT_LIMIT_NM,
            "wheel_target_limit_rad_s": WHEEL_TARGET_LIMIT_RAD_S,
            "wheel_velocity_limit_rad_s": WHEEL_VELOCITY_LIMIT_RAD_S,
            "wheel_order": list(AMR4WD_WHEEL_JOINTS),
            "wheel_direction_signs": list(
                DEFAULT_AMR4WD_POLICY_CONTRACT.wheel_direction_signs
            ),
            "action_mapping": "normalized body twist -> differential wheel velocity targets",
            "controller": (
                "PhysX implicit velocity target; stiffness=0, "
                f"damping={AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD:g}"
            ),
        },
        "acceptance_thresholds": {
            "minimum_translation_m": MIN_TRANSLATION_M,
            "minimum_turn_rad": MIN_TURN_RAD,
            "maximum_straight_lateral_drift_m": MAX_STRAIGHT_LATERAL_DRIFT_M,
            "maximum_rotate_translation_m": MAX_ROTATE_TRANSLATION_M,
            "maximum_tilt_rad": MAX_TILT_RAD,
            "maximum_base_height_error_m": MAX_BASE_HEIGHT_ERROR_M,
            "minimum_signed_wheel_speed_rad_s": MIN_SIGNED_WHEEL_SPEED_RAD_S,
            "maximum_front_rear_speed_mismatch_rad_s": MAX_FRONT_REAR_SPEED_MISMATCH_RAD_S,
            "stopped_wheel_speed_rad_s": STOPPED_WHEEL_SPEED_RAD_S,
            "stop_speed_ratio": STOP_SPEED_RATIO,
        },
        "sim_dt_s": sim.cfg.dt,
        "robot_shape_friction": args.friction,
        "phase_steps": args.phase_steps,
        "stop_steps": args.stop_steps,
        "results": results,
        "checks": checks,
        "passed": all(checks.values()),
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Manual AMR4WD motion checks failed: {failed}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)

"""Physics smoke test for AMR4WD USD in Isaac Sim / Isaac Lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", default="reports/amr4wd_isaac_verification.json")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> None:
    """Load AMR4WD, validate its names, then drive it straight in PhysX."""
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

    from src.isaac_lab.amr4wd_asset import (
        AMR4WD_RESET_BASE_HEIGHT_M,
        AMR4WD_USD_PATH,
        AMR4WD_WHEEL_EFFORT_LIMIT_NM,
        AMR4WD_WHEEL_JOINTS,
        AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD,
        AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S,
    )
    from src.isaac_lab.deployment_contract import (
        ACTION_CONTRACT_VERSION,
        normalized_action_to_four_wheel_velocities_rad_s,
    )

    if not AMR4WD_USD_PATH.is_file():
        raise FileNotFoundError(f"Convert URDF first: {AMR4WD_USD_PATH}")
    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0))
    spawn_ground_plane("/World/ground", GroundPlaneCfg())
    light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.76, 0.79, 0.85))
    light_cfg.func("/World/Light", light_cfg)
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/AMR4WD",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(AMR4WD_USD_PATH),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True,
                    max_linear_velocity=8.0,
                    max_angular_velocity=16.0,
                    max_depenetration_velocity=5.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=2,
                    enabled_self_collisions=False,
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
    )
    sim.reset()
    wheel_ids, wheel_names = robot.find_joints(".*_wheel_joint")
    if tuple(wheel_names) != AMR4WD_WHEEL_JOINTS:
        raise RuntimeError(f"Unexpected wheel joints: {wheel_names}")
    required_frames = {"lidar_frame", "camera_frame", "imu_frame"}
    missing_frames = sorted(required_frames - set(robot.body_names))
    if missing_frames:
        raise RuntimeError(f"Sensor frames absent from USD: {missing_frames}")

    root_state = robot.data.default_root_state.clone()
    root_state[:, 2] = AMR4WD_RESET_BASE_HEIGHT_M
    root_state[:, 7:] = 0.0
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    start_x = float(robot.data.root_pos_w[0, 0].item())
    normalized_action = (0.35, 0.0)
    wheel_targets = torch.tensor(
        normalized_action_to_four_wheel_velocities_rad_s(normalized_action),
        device=robot.device,
    ).unsqueeze(0)
    for _ in range(360):
        robot.set_joint_velocity_target(wheel_targets, joint_ids=wheel_ids)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.cfg.dt)
    end_x = float(robot.data.root_pos_w[0, 0].item())
    report = {
        "framework": "Isaac Lab 2.3.2 + Isaac Sim 5.1",
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "usd_path": str(AMR4WD_USD_PATH),
        "wheel_joint_names": list(wheel_names),
        "sensor_frames": sorted(required_frames),
        "normalized_action": list(normalized_action),
        "wheel_velocity_targets_rad_s": wheel_targets[0].detach().cpu().tolist(),
        "start_x_m": start_x,
        "end_x_m": end_x,
        "forward_motion_m": end_x - start_x,
        "passed": end_x - start_x > 0.02,
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(f"AMR4WD did not move enough: {report['forward_motion_m']:.4f} m")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)

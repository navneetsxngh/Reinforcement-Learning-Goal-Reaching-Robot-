"""Open AMR4WD USD in Isaac Sim and run a short four-wheel drive demo."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--hold_seconds", type=float, default=300.0)
parser.add_argument("--real_time", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> None:
    """Show exposed chassis using production body-twist velocity control."""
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
        AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD,
        AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S,
    )
    from src.isaac_lab.deployment_contract import (
        normalized_action_to_four_wheel_velocities_rad_s,
    )

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0))
    spawn_ground_plane("/World/ground", GroundPlaneCfg())
    light = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.76, 0.79, 0.85))
    light.func("/World/Light", light)
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/AMR4WD",
            spawn=sim_utils.UsdFileCfg(usd_path=str(AMR4WD_USD_PATH)),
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
    root_state = robot.data.default_root_state.clone()
    root_state[:, 2] = AMR4WD_RESET_BASE_HEIGHT_M
    root_state[:, 7:] = 0.0
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])

    for step in range(960):
        action = (0.35, 0.0) if step < 480 else (0.0, 0.35)
        wheel_targets = torch.tensor(
            normalized_action_to_four_wheel_velocities_rad_s(action),
            device=robot.device,
        ).unsqueeze(0)
        started = time.perf_counter()
        robot.set_joint_velocity_target(wheel_targets, joint_ids=wheel_ids)
        robot.write_data_to_sim()
        sim.step(render=True)
        robot.update(sim.cfg.dt)
        if args.real_time:
            time.sleep(max(0.0, sim.cfg.dt - (time.perf_counter() - started)))
    deadline = time.monotonic() + args.hold_seconds
    while time.monotonic() < deadline:
        simulation_app.update()
        time.sleep(0.01)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)

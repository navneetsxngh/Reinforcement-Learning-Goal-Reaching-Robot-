"""Export verified Isaac Lab RSL-RL checkpoint plus deterministic parity proof.

Run using ``D:\\IsaacLab\\isaaclab.bat -p`` because loading the checkpoint
requires the same RSL-RL/Isaac Lab environment used at training time.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="RSL-RL model_final.pt")
parser.add_argument("--output_dir", default="exported_models/isaac_lab_goal")
parser.add_argument("--format", choices=["torchscript", "onnx", "both"], default="torchscript")
parser.add_argument("--parity_tolerance", type=float, default=1.0e-5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from src.isaac_lab.deployment_contract import deployment_metadata  # noqa: E402
from src.isaac_lab.direct_goal_env import DiffDriveGoalEnv, DiffDriveGoalEnvCfg  # noqa: E402
from src.isaac_lab.rsl_rl_goal_cfg import DiffDriveGoalPPORunnerCfg  # noqa: E402


def main() -> None:
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = DiffDriveGoalEnvCfg()
    env_cfg.scene.num_envs = 1
    agent_cfg = DiffDriveGoalPPORunnerCfg()
    agent_cfg.device = str(env_cfg.sim.device)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    base_env = DiffDriveGoalEnv(cfg=env_cfg)
    environment = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(environment, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=base_env.device)

    if args.format in ("torchscript", "both"):
        export_policy_as_jit(
            runner.alg.actor_critic,
            runner.obs_normalizer,
            path=str(output_dir),
            filename="isaac_goal_policy.pt",
        )
    if args.format in ("onnx", "both"):
        export_policy_as_onnx(
            runner.alg.actor_critic,
            normalizer=runner.obs_normalizer,
            path=str(output_dir),
            filename="isaac_goal_policy.onnx",
        )

    # Exported JIT includes RSL-RL observation normalization.  Compare its action
    # with the original deterministic actor on fixed, deployment-shaped inputs.
    jit_path = output_dir / "isaac_goal_policy.pt"
    if not jit_path.is_file():
        raise RuntimeError("TorchScript artifact missing; parity proof cannot run")
    jit_policy = torch.jit.load(str(jit_path), map_location="cpu").eval()
    samples = torch.tensor(
        [
            [0.20, 0.00, 0.00, 0.00, 0.00],
            [0.65, 0.35, 0.35, 0.10, -0.15],
            [0.90, -0.70, -0.70, -0.20, 0.30],
            [0.40, 1.00, 1.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        reference = policy(samples.to(base_env.device)).detach().cpu()
        exported = jit_policy(samples).detach().cpu()
    max_abs_error = float(torch.max(torch.abs(reference - exported)).item())
    if max_abs_error > args.parity_tolerance:
        raise RuntimeError(
            f"TorchScript parity failed: max_abs_error={max_abs_error:.8g}, "
            f"tolerance={args.parity_tolerance:.8g}"
        )
    metadata_path = output_dir / "isaac_goal_policy_metadata.json"
    artifact = deployment_metadata()
    artifact.update(
        {
            "checkpoint": str(checkpoint),
            "torchscript": str(jit_path),
            "parity_sample_count": int(samples.shape[0]),
            "parity_max_abs_error": max_abs_error,
            "parity_tolerance": args.parity_tolerance,
        }
    )
    metadata_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(json.dumps({"artifact": str(jit_path), "metadata": str(metadata_path), "max_abs_error": max_abs_error}))
    environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

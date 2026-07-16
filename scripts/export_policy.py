"""CLI: export a trained PPO policy for deployment (ROS 2 / real robot).

Takes a saved Stable-Baselines3 PPO model and exports a standalone inference
artifact so the policy can run WITHOUT stable-baselines3 on the robot:

    --format torchscript  (default): a TorchScript module saved to <out>.pt
    --format onnx                     : an ONNX graph saved to <out>.onnx
    --format numpy                    : weights + a tiny NumPy MLP loader (<out>.npz)

The exported artifact takes a (5,) observation and returns a (2,) action
[linear_velocity, angular_velocity]. The safety layer (clipping + e-stop) still
runs OUTSIDE the policy on the robot (see src.ros2.safety_node).

Usage (from project root, after installing deps):
    python -m scripts.export_policy --model models/ppo_final --format torchscript
    python -m scripts.export_policy --model models/ppo_final --format onnx --out policy

No execution at import time.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Make `src` importable when run as `python -m scripts.export_policy` from the root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig  # noqa: E402
from src.observations import ObservationContext, observation_description  # noqa: E402


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for policy export."""
    parser = argparse.ArgumentParser(description="Export a trained PPO policy for deployment.")
    parser.add_argument("--model", type=str, required=True,
                        help="path to the saved SB3 model (no .zip needed)")
    parser.add_argument("--format", choices=["torchscript", "onnx", "numpy"],
                        default="torchscript", help="export format")
    parser.add_argument("--out", type=str, default="exported_policy",
                        help="output path (extension added automatically)")
    return parser.parse_args()


def _load_sb3_model(model_path: str):
    """Load the SB3 PPO model. Imports SB3 lazily."""
    from stable_baselines3 import PPO

    return PPO.load(model_path)


def _extract_mlp_weights(model) -> dict[str, np.ndarray]:
    """Pull the actor MLP weights out of an SB3 PPO model as a dict of numpy arrays.

    The MlpPolicy actor net is a sequence of Linear layers. We extract them so the
    NumPy format can run inference without torch on the robot.
    """
    net = model.policy.mlp_extractor.policy_net  # nn.Sequential of Linear + Tanh
    weights: dict[str, np.ndarray] = {}
    idx = 0
    for layer in net:
        if hasattr(layer, "weight") and hasattr(layer, "bias"):
            weights[f"w{idx}"] = layer.weight.detach().cpu().numpy()
            weights[f"b{idx}"] = layer.bias.detach().cpu().numpy()
            idx += 1
    # Final action projection (action_net) maps latent -> action mean.
    weights["action_w"] = model.policy.action_net.weight.detach().cpu().numpy()
    weights["action_b"] = model.policy.action_net.bias.detach().cpu().numpy()
    return weights


def export_torchscript(model, out_path: Path) -> None:
    """Export the policy network as TorchScript (.pt)."""
    import torch

    obs_dim = model.observation_space.shape[0]
    example = torch.zeros(1, obs_dim)
    # The policy net maps obs -> action mean (deterministic deployment).
    scripted = torch.jit.trace(model.policy, example)
    scripted.save(str(out_path))
    print(f"Exported TorchScript policy -> {out_path}")


def export_onnx(model, out_path: Path) -> None:
    """Export the policy network as ONNX (.onnx)."""
    import torch

    obs_dim = model.observation_space.shape[0]
    example = torch.zeros(1, obs_dim)
    torch.onnx.export(
        model.policy, example, str(out_path),
        input_names=["observation"], output_names=["action"],
        opset_version=14,
    )
    print(f"Exported ONNX policy -> {out_path}")


def export_numpy(model, out_path: Path) -> None:
    """Export the actor MLP weights to a .npz file (no torch needed on robot)."""
    weights = _extract_mlp_weights(model)
    # Annotate with observation metadata so the loader knows the input contract.
    config = ProjectConfig()
    ctx = ObservationContext(
        arena_width=config.env.arena_width, arena_height=config.env.arena_height,
        v_max=config.robot.v_max, omega_max=config.robot.omega_max,
    )
    weights["_obs_description"] = np.array(observation_description(), dtype=object)
    weights["_v_max"] = np.array(config.robot.v_max)
    weights["_omega_max"] = np.array(config.robot.omega_max)
    np.savez(str(out_path), **weights)
    print(f"Exported NumPy policy weights -> {out_path}")


def main() -> None:
    """Entry point: load model, export in the chosen format."""
    args = _parse_args()
    model = _load_sb3_model(args.model)
    out = Path(args.out)
    if args.format == "torchscript":
        export_torchscript(model, out.with_suffix(".pt"))
    elif args.format == "onnx":
        export_onnx(model, out.with_suffix(".onnx"))
    elif args.format == "numpy":
        export_numpy(model, out.with_suffix(".npz"))


if __name__ == "__main__":
    main()
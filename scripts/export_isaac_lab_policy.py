"""Export the AMR4WD Isaac Lab RSL-RL checkpoint to TorchScript.

This exporter intentionally does not launch Isaac Sim.  It reconstructs the
deterministic 13-input ELU actor directly from the RSL-RL checkpoint emitted
by this project, including the trained empirical observation normalizer.  That
makes model export available on an edge computer or over SSH without opening a
second Kit process next to an Isaac simulation.

The supported checkpoint format has ``actor_state_dict`` keys from RSL-RL 3.x:
``obs_normalizer.*`` and ``mlp.*``.  The script rejects any other format rather
than silently exporting a different policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.isaac_lab.deployment_contract import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    deployment_metadata,
    validate_checkpoint_policy_contract,
)


class ExportedIsaacGoalActor(nn.Module):
    """Deterministic AMR actor: normalization then a 256-128 ELU MLP."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, state_dict: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.register_buffer("observation_mean", mean.detach().reshape(1, 13).float())
        self.register_buffer("observation_std", std.detach().reshape(1, 13).float())
        self.register_buffer("normalization_epsilon", torch.tensor(0.01, dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.Linear(13, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 2),
        )
        mlp_state = {key.removeprefix("mlp."): value for key, value in state_dict.items() if key.startswith("mlp.")}
        expected = {"0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"}
        if set(mlp_state) != expected:
            raise ValueError(f"unsupported RSL-RL actor MLP keys: {sorted(mlp_state)}")
        self.mlp.load_state_dict(mlp_state, strict=True)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return normalized ``[linear_velocity, angular_velocity]`` action."""
        # Match RSL-RL 5.0.1 EmpiricalNormalization exactly.
        normalized = (observations - self.observation_mean) / (
            self.observation_std + self.normalization_epsilon
        )
        # RSL-RL EmpiricalNormalization uses a default clip threshold of 10.
        normalized = torch.clamp(normalized, -10.0, 10.0)
        return self.mlp(normalized)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_actor_from_checkpoint(checkpoint: Path) -> ExportedIsaacGoalActor:
    """Load only known-safe tensor fields from a project RSL-RL checkpoint."""
    validate_checkpoint_policy_contract(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "actor_state_dict" not in payload:
        raise ValueError("expected this project's RSL-RL checkpoint with actor_state_dict")
    state_dict = payload["actor_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("actor_state_dict must be a tensor dictionary")
    required = {"obs_normalizer._mean", "obs_normalizer._std"}
    missing = required - set(state_dict)
    if missing:
        raise ValueError(f"checkpoint missing normalizer fields: {sorted(missing)}")
    return ExportedIsaacGoalActor(
        state_dict["obs_normalizer._mean"], state_dict["obs_normalizer._std"], state_dict
    ).eval()


def export_checkpoint(checkpoint: Path, output_dir: Path, tolerance: float) -> dict[str, object]:
    """Write TorchScript artifact and compare eager versus scripted deterministic actor."""
    policy_contract = validate_checkpoint_policy_contract(checkpoint)
    actor = build_actor_from_checkpoint(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    jit_path = output_dir / "amr4wd_navigation_policy.pt"
    scripted = torch.jit.script(actor)
    scripted.save(str(jit_path))
    loaded = torch.jit.load(str(jit_path), map_location="cpu").eval()
    samples = torch.tensor(
        [
            [0.20, 0.00, 1.00, 0.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
            [0.65, 0.35, 0.94, 0.10, -0.15, 0.20, 0.35, 0.70, 1.00, 1.00, 0.85, 0.45, 0.25],
            [0.90, -0.70, 0.71, -0.20, 0.30, 0.90, 0.80, 0.55, 0.30, 0.20, 0.35, 0.65, 0.85],
            [0.40, 1.00, 0.00, 0.00, 0.00, 0.15, 0.30, 0.70, 1.00, 1.00, 1.00, 0.65, 0.25],
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        eager = actor(samples)
        exported = loaded(samples)
    max_abs_error = float(torch.max(torch.abs(eager - exported)).item())
    if max_abs_error > tolerance:
        raise RuntimeError(f"TorchScript parity failed: {max_abs_error} > {tolerance}")
    metadata = deployment_metadata()
    metadata.update(
        {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": _sha256(checkpoint),
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "checkpoint_policy_contract": policy_contract,
            "torchscript": str(jit_path.resolve()),
            "training_iteration": int(torch.load(checkpoint, map_location="cpu", weights_only=False)["iter"]),
            "parity_reference": "eager reconstruction from checkpoint actor_state_dict",
            "parity_sample_count": int(samples.shape[0]),
            "parity_max_abs_error": max_abs_error,
            "parity_tolerance": tolerance,
        }
    )
    metadata_path = output_dir / "amr4wd_navigation_policy_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"artifact": str(jit_path), "metadata": str(metadata_path), "max_abs_error": max_abs_error}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="final RSL-RL model_final.pt")
    parser.add_argument("--output_dir", default="exported_models/amr4wd_navigation")
    parser.add_argument("--parity_tolerance", type=float, default=1.0e-6)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    print(json.dumps(export_checkpoint(checkpoint, ROOT / args.output_dir, args.parity_tolerance)))


if __name__ == "__main__":
    main()

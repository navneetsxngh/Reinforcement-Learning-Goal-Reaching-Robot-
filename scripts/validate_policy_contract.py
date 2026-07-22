"""Fail fast when an Isaac checkpoint lacks current AMR4WD action metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.isaac_lab.deployment_contract import validate_checkpoint_policy_contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {args.checkpoint}")
    metadata = validate_checkpoint_policy_contract(args.checkpoint)
    print(json.dumps(metadata, indent=2))
    print("POLICY_CONTRACT_PASS")


if __name__ == "__main__":
    main()

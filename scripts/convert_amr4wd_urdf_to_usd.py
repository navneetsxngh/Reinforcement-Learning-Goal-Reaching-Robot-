"""Convert the AMR4WD URDF into a non-fixed-base Isaac Sim USD asset.

Run only with Isaac Lab's embedded Python.  The converter preserves fixed
sensor/electronics links and the four continuous wheel joints.  Dynamics gains
are deliberately left for the Isaac Lab task, where torque limits are explicit.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = ROOT / "reports" / "amr4wd_conversion_trace.txt"


def trace(message: str) -> None:
    """Persist conversion milestones when Isaac Sim closes before stdout flushes."""
    with TRACE_PATH.open("a", encoding="utf-8") as file:
        file.write(message + "\n")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--force", action="store_true", help="Regenerate USD even when it already exists.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
TRACE_PATH.write_text("module-start\n", encoding="utf-8")
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
trace("app-started")


def main() -> Path:
    """Convert URDF and print the exact USD path for downstream task configs."""
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    trace("converter-imported")

    urdf_path = ROOT / "assets" / "amr4wd_research_platform.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(urdf_path)
    converter = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(urdf_path),
            usd_dir=str(urdf_path.parent),
            usd_file_name="amr4wd_research_platform.usd",
            force_usd_conversion=args.force,
            fix_base=False,
            merge_fixed_joints=False,
            # Keep converted asset passive. Runtime task supplies versioned
            # velocity-control gains and bounded wheel targets explicitly.
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
            ),
        )
    )
    trace("converter-finished")
    usd_path = Path(converter.usd_path)
    if not usd_path.is_file():
        raise RuntimeError(f"URDF conversion reported success but USD is absent: {usd_path}")
    print(f"AMR4WD USD created: {usd_path}")
    return usd_path


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        (ROOT / "reports" / "amr4wd_conversion_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        trace("app-closing")
        simulation_app.close(wait_for_replicator=False, skip_cleanup=True)

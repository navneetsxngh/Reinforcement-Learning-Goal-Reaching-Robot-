"""Isaac Lab configuration constants for AMR4WD asset inspection and future tasks."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AMR4WD_URDF_PATH = PROJECT_ROOT / "assets" / "amr4wd_research_platform.urdf"
AMR4WD_USD_PATH = PROJECT_ROOT / "assets" / "amr4wd_research_platform.usd"
AMR4WD_WHEEL_JOINTS = (
    "front_left_wheel_joint",
    "front_right_wheel_joint",
    "rear_left_wheel_joint",
    "rear_right_wheel_joint",
)
AMR4WD_LEFT_WHEEL_JOINTS = ("front_left_wheel_joint", "rear_left_wheel_joint")
AMR4WD_RIGHT_WHEEL_JOINTS = ("front_right_wheel_joint", "rear_right_wheel_joint")
AMR4WD_WHEEL_RADIUS_M = 0.130
AMR4WD_TRACK_WIDTH_M = 0.470
AMR4WD_WHEELBASE_M = 0.430
AMR4WD_RESET_BASE_HEIGHT_M = 0.230
AMR4WD_WHEEL_EFFORT_LIMIT_NM = 18.0
AMR4WD_WHEEL_VELOCITY_LIMIT_RAD_S = 28.0
# Four fixed wheels must overcome tire scrub during skid steering.  A gain of 2
# was sufficient for straight motion but stalled differential turns in PhysX.
# Ten stays inside the 18 N m motor limit while enabling skid-steer motion.
AMR4WD_WHEEL_VELOCITY_DAMPING_NMS_PER_RAD = 10.0

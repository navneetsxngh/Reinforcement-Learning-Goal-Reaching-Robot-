"""Guard against accidentally restoring legacy robot assets or references."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_ASSETS = {
    "amr4wd_research_platform.urdf",
    "amr4wd_research_platform.usd",
}
LEGACY_ASSETS = {
    "robot.urdf",
    "diff_drive_robot.usd",
}
PRODUCTION_PATHS = (
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "GUIDE.md",
    PROJECT_ROOT / "src",
    PROJECT_ROOT / "scripts",
    PROJECT_ROOT / "docs",
    PROJECT_ROOT / "hardware",
)
LEGACY_REFERENCE_MARKERS = (
    "assets/robot.urdf",
    "assets\\robot.urdf",
    "diff_drive_robot.usd",
    "DiffDriveGoal",
    "DiffDriveObstacle",
    "direct_obstacle_goal",
)


def _production_text_files() -> list[Path]:
    files: list[Path] = []
    for path in PRODUCTION_PATHS:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                file
                for file in path.rglob("*")
                if file.is_file() and file.suffix.lower() in {".py", ".md", ".cmd", ".yaml", ".yml"}
            )
    return files


def test_only_canonical_robot_assets_exist() -> None:
    asset_names = {path.name for path in (PROJECT_ROOT / "assets").glob("*.urdf")}
    asset_names.update(path.name for path in (PROJECT_ROOT / "assets").glob("*.usd"))
    assert CANONICAL_ASSETS <= asset_names
    assert LEGACY_ASSETS.isdisjoint(asset_names)


def test_production_files_do_not_reference_legacy_robot() -> None:
    violations: list[str] = []
    for file in _production_text_files():
        text = file.read_text(encoding="utf-8", errors="ignore")
        for marker in LEGACY_REFERENCE_MARKERS:
            if marker in text:
                violations.append(f"{file.relative_to(PROJECT_ROOT)}: {marker}")
    assert not violations, "Legacy robot references found:\n" + "\n".join(violations)

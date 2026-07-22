"""Tests for offline remote source handoff bundle."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

from scripts.build_remote_handoff import build_handoff, collect_files


def test_collection_has_current_robot_and_excludes_legacy_assets() -> None:
    files = {path.as_posix() for path in collect_files()}
    assert "assets/amr4wd_research_platform.urdf" in files
    assert "assets/amr4wd_research_platform.usd" in files
    assert "assets/robot.urdf" not in files
    assert "assets/diff_drive_robot.usd" not in files
    assert not any("__pycache__" in path for path in files)
    assert not any(path.endswith((".pt", ".pth", ".pyc")) for path in files)


def test_bundle_contains_hash_manifest(tmp_path: Path) -> None:
    archive, external_manifest = build_handoff(tmp_path / "handoff.zip")
    manifest = json.loads(external_manifest.read_text(encoding="utf-8"))
    assert manifest["file_count"] > 20
    assert len(manifest["archive_sha256"]) == 64
    with ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        assert "HANDOFF_MANIFEST.json" in names
        assert "scripts/run_amr4wd_acceptance.cmd" in names
        assert "src/isaac_lab/direct_goal_env.py" in names
        internal = json.loads(bundle.read("HANDOFF_MANIFEST.json"))
    assert internal["file_count"] == manifest["file_count"]

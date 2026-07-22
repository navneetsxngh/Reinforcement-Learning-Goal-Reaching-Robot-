"""Build a verified source-only ZIP for manual transfer to remote Isaac PC.

No network connection is used. Existing checkpoints, logs, evaluation evidence,
virtual environments, caches, and educational media remain outside the bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "handoff" / "amr4wd_remote_source.zip"

INCLUDE_PATHS = (
    "assets",
    "configs",
    "docs",
    "hardware",
    "reports/AMR4WD_READINESS.md",
    "reports/LOCAL_VERIFICATION_2026-07-17.md",
    "scripts",
    "src",
    "tests",
    ".gitignore",
    "GUIDE.md",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
)

EXCLUDED_PARTS = {
    ".git",
    ".idea",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "RLenv",
    "__pycache__",
    "checkpoints",
    "exported_models",
    "logs",
}
EXCLUDED_SUFFIXES = {".bak", ".log", ".pt", ".pth", ".pyc", ".tmp"}
def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _eligible(relative: Path) -> bool:
    """Return whether source file is safe and needed in handoff bundle."""
    if any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    return relative.suffix.lower() not in EXCLUDED_SUFFIXES


def collect_files(root: Path = ROOT) -> list[Path]:
    """Collect deterministic, project-relative handoff file list."""
    files: set[Path] = set()
    for item in INCLUDE_PATHS:
        candidate = root / item
        if not candidate.exists():
            continue
        if candidate.is_file():
            relative = candidate.relative_to(root)
            if _eligible(relative):
                files.add(relative)
            continue
        for path in candidate.rglob("*"):
            if path.is_file():
                relative = path.relative_to(root)
                if _eligible(relative):
                    files.add(relative)
    return sorted(files, key=lambda value: value.as_posix().casefold())


def build_handoff(output: Path, root: Path = ROOT) -> tuple[Path, Path]:
    """Write ZIP plus external JSON manifest and return both paths."""
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    files = collect_files(root)
    if not files:
        raise RuntimeError("No handoff files found")
    required = {
        Path("assets/amr4wd_research_platform.urdf"),
        Path("assets/amr4wd_research_platform.usd"),
        Path("src/isaac_lab/direct_goal_env.py"),
        Path("scripts/run_amr4wd_acceptance.cmd"),
    }
    missing = required.difference(files)
    if missing:
        raise RuntimeError(f"Required handoff files missing: {sorted(map(str, missing))}")

    entries: list[dict[str, object]] = []
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in files:
            payload = (root / relative).read_bytes()
            archive.writestr(relative.as_posix(), payload)
            entries.append(
                {
                    "path": relative.as_posix(),
                    "bytes": len(payload),
                    "sha256": _sha256_bytes(payload),
                }
            )
        internal_manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "purpose": "manual source transfer to remote Isaac PC; no SSH used",
            "file_count": len(entries),
            "files": entries,
        }
        archive.writestr(
            "HANDOFF_MANIFEST.json",
            json.dumps(internal_manifest, indent=2).encode("utf-8"),
        )

    external_manifest = output.with_suffix(".manifest.json")
    manifest = {
        **internal_manifest,
        "archive": output.name,
        "archive_bytes": output.stat().st_size,
        "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    external_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output, external_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    archive, manifest = build_handoff(args.output)
    print(f"HANDOFF_ARCHIVE={archive}")
    print(f"HANDOFF_MANIFEST={manifest}")


if __name__ == "__main__":
    main()

"""Turn measured robot calibration rows into an auditable sim-to-real summary."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, pstdev


REQUIRED_COLUMNS = {
    "run_id",
    "command_linear_mps",
    "command_angular_rad_s",
    "measured_linear_mps",
    "measured_angular_rad_s",
    "command_to_motion_latency_s",
    "position_error_m",
    "yaw_error_rad",
    "wheel_radius_m",
    "wheel_separation_m",
    "payload_kg",
    "battery_voltage",
}


def _float(row: dict[str, str], field: str) -> float:
    """Read one finite numeric CSV field with a useful failure."""
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"run {row.get('run_id', '<unknown>')}: invalid {field!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"run {row.get('run_id', '<unknown>')}: non-finite {field!r}")
    return value


def analyze_rows(rows: list[dict[str, str]], min_runs: int = 20) -> dict[str, object]:
    """Validate physical samples and calculate conservative measured ranges."""
    if len(rows) < min_runs:
        raise ValueError(f"Need at least {min_runs} physical runs; found {len(rows)}.")
    missing = REQUIRED_COLUMNS - set(rows[0])
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    parsed = [{field: _float(row, field) for field in REQUIRED_COLUMNS} for row in rows]
    linear_gains = [
        row["measured_linear_mps"] / row["command_linear_mps"]
        for row in parsed
        if abs(row["command_linear_mps"]) >= 0.05
    ]
    angular_gains = [
        row["measured_angular_rad_s"] / row["command_angular_rad_s"]
        for row in parsed
        if abs(row["command_angular_rad_s"]) >= 0.10
    ]
    if not linear_gains or not angular_gains:
        raise ValueError("Need non-zero linear and angular command samples to estimate motor gains.")
    latencies = [row["command_to_motion_latency_s"] for row in parsed]
    position_errors = [row["position_error_m"] for row in parsed]
    yaw_errors = [row["yaw_error_rad"] for row in parsed]
    return {
        "sample_count": len(parsed),
        "source": "physical calibration measurements",
        "measured_geometry": {
            "wheel_radius_m_median": median(row["wheel_radius_m"] for row in parsed),
            "wheel_separation_m_median": median(row["wheel_separation_m"] for row in parsed),
        },
        "measured_dynamics": {
            "linear_motor_gain_range": [min(linear_gains), max(linear_gains)],
            "angular_motor_gain_range": [min(angular_gains), max(angular_gains)],
            "latency_s_range": [min(latencies), max(latencies)],
            "latency_s_median": median(latencies),
        },
        "measured_observation_error": {
            "position_error_m_std": pstdev(position_errors),
            "yaw_error_rad_std": pstdev(yaw_errors),
        },
        "operating_conditions": {
            "payload_kg_range": [min(row["payload_kg"] for row in parsed), max(row["payload_kg"] for row in parsed)],
            "battery_voltage_range": [min(row["battery_voltage"] for row in parsed), max(row["battery_voltage"] for row in parsed)],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-runs", type=int, default=20)
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    summary = analyze_rows(rows, min_runs=args.min_runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

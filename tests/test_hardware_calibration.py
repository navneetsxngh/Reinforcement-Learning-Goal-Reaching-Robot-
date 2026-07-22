from __future__ import annotations

from scripts.analyze_hardware_calibration import analyze_rows


def _row(index: int) -> dict[str, str]:
    command_linear = 0.2 if index % 2 == 0 else -0.2
    command_angular = 0.4 if index % 3 else -0.4
    return {
        "run_id": str(index),
        "command_linear_mps": str(command_linear),
        "command_angular_rad_s": str(command_angular),
        "measured_linear_mps": str(command_linear * 0.95),
        "measured_angular_rad_s": str(command_angular * 1.05),
        "command_to_motion_latency_s": "0.08",
        "position_error_m": "0.02",
        "yaw_error_rad": "0.03",
        "wheel_radius_m": "0.13",
        "wheel_separation_m": "0.47",
        "payload_kg": "0.0",
        "battery_voltage": "12.0",
    }


def test_analyze_rows_requires_enough_real_measurements() -> None:
    rows = [_row(index) for index in range(20)]
    result = analyze_rows(rows)
    assert result["sample_count"] == 20
    assert result["measured_dynamics"]["linear_motor_gain_range"] == [0.95, 0.95]

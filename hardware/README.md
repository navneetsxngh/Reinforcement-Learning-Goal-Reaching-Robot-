# AMR4WD physical calibration and acceptance gate

This folder contains no fabricated measurements. Complete this gate before claiming real-world sim-to-real validation.

Nominal simulation geometry is a 0.13 m wheel radius and 0.47 m track width. Those values are design inputs, not proof of the assembled robot; measure the physical platform.

## Mandatory safety

1. A hardware e-stop cuts motor power independently from Jetson/ROS/policy software.
2. The motor controller stops all four wheels when commands become stale.
3. First tests run with wheels lifted from the floor.
4. Floor tests use a bounded 2.5 m x 2.5 m area, low speed, an observer, and a clear stop path.
5. The 13-input policy output goes through a calibrated four-wheel controller and safety layer. Never wire neural output directly to high-current motor hardware.
6. LiDAR/odometry timestamps and validity are monitored; stale or invalid sensor input must stop the robot.

## Collect at least 20 calibration runs

Record real values in `calibration_measurements.csv`: commands, measured motion, latency, position/yaw error, wheel geometry, payload, and battery voltage. Include forward, reverse, rotation, left/right arcs, payload changes, and several battery states.

```powershell
python scripts\analyze_hardware_calibration.py `
  --input hardware\calibration_measurements.csv `
  --output reports\hardware_calibration_summary.json
```

The analyzer rejects fewer than 20 rows. Use measured ranges to replace or refine Isaac randomization bounds.

## Acceptance conditions

- E-stop and watchdog stop all four motors in every test.
- Camera, IMU, LiDAR, and odometry frames are calibrated and timestamp-synchronized.
- Latency and wheel geometry feed the simulator randomization.
- At least 20 bounded physical goal-navigation trials are recorded.
- Success, collision, near-miss, goal error, control rate, and end-to-end latency are reported honestly.

Only then may the project claim hardware-validated sim-to-real performance.

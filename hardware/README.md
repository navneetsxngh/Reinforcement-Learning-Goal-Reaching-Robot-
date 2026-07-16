# Physical robot calibration and acceptance gate

This folder intentionally contains **no fabricated robot data**. Complete this
process before claiming real-world sim-to-real validation.

## Mandatory safety setup

1. Hardware e-stop cuts motor power independently from Jetson/Raspberry Pi.
2. Motor-driver watchdog stops motors on stale command.
3. First command tests run with wheels lifted off floor.
4. Floor tests use taped 2.5 m × 2.5 m area, low speed, human observer, clear path.
5. Policy output goes through `src/ros2/safety_node.py`; never connect policy
   output directly to motor driver.

## Collect 20 or more calibration runs

Fill one row per run in `calibration_measurements.csv`.

- `command_*`: command sent after safety clipping.
- `measured_*`: odometry or external-motion-capture result.
- `command_to_motion_latency_s`: timestamped actuator response delay.
- `position_error_m` and `yaw_error_rad`: final pose error versus reference.
- wheel geometry, payload, and battery voltage: actual measured values.

Use forward, reverse, left/right turns, several battery states, and both light
and expected payload conditions. Do not use unsafe speeds.

## Generate measured sim-to-real ranges

```powershell
python scripts\analyze_hardware_calibration.py `
  --input hardware\calibration_measurements.csv `
  --output reports\hardware_calibration_summary.json
```

Script refuses fewer than 20 valid physical runs. Commit generated summary only
when its values came from recorded hardware measurements.

## Hardware acceptance conditions

- At least 20 calibration rows, including reverse and turning behavior.
- E-stop test stops motors in every trial.
- Command watchdog test stops motors after configured timeout.
- Latency and geometry measurements used to set Isaac Lab randomization ranges.
- At least 20 bounded physical goal-reaching trials recorded separately.
- Success rate, collisions, near-misses, goal error, and end-to-end latency
  reported honestly.

Only after every item passes can project claim **hardware-validated sim-to-real**.

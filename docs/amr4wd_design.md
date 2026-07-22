# AMR4WD Research Platform

`assets/amr4wd_research_platform.urdf` is a buildable research-AMR reference,
not a manufacturer CAD model.  It imports into Isaac Sim as
`assets/amr4wd_research_platform.usd` plus `assets/configuration/` layers.

## Mechanical contract

| Item | Value |
|---|---:|
| Lower-deck footprint | 0.52 m × 0.46 m |
| Four wheel centers | ±0.215 m fore/aft, ±0.235 m left/right |
| Wheel radius | 0.130 m |
| Wheel track | 0.470 m |
| Wheelbase | 0.430 m |
| Base reset height | 0.230 m |
| Drive type | Four-wheel skid steer |

Four continuous joints are driven independently:

- `front_left_wheel_joint`, `rear_left_wheel_joint`
- `front_right_wheel_joint`, `rear_right_wheel_joint`

Normal navigation maps normalized body twist to one left-side wheel-velocity
target and one right-side target, duplicated front/rear. PhysX enforces bounded
velocity and effort. This is four-wheel differential drive / skid steer, not
Ackermann steering.

## Visible components

- Silver 2020-style corner extrusions and black lower/top plates.
- Four rubber tire and rim assemblies with visible fixed gearbox cans.
- Exposed Jetson AGX Orin envelope, battery pack, and power board.
- Cylindrical LiDAR housing, forward stereo-camera housing, IMU frame, and
  rear Wi-Fi antennas.

## Sensor frames

The URDF contains rigid attachment frames:

- `lidar_frame`
- `camera_frame`
- `imu_frame`

They are physical, correctly named attachment locations.  They are not yet
RTX LiDAR, camera, or IMU simulation objects.  Isaac Lab task configuration
must attach those sensors and define update rate, noise, intrinsics, range,
and ROS 2 topics before perception training or sim-to-real claims.

## Historical remote Isaac evidence

`reports/amr4wd_isaac_verification.json` records:

- Isaac Lab 2.3.2 and Isaac Sim 5.1.
- Exact four wheel joint names.
- Three sensor frame names.
- An earlier direct-effort probe caused 1.068 m root movement on PhysX ground.

That earlier motion is asset evidence only. It does not validate current
`amr4wd_body_twist_v1` velocity controller. Run the current manual-motion matrix
and retain its report before training.

## Rebuild USD

On remote Windows:

```bat
scripts\convert_amr4wd_urdf_to_usd.cmd
scripts\verify_amr4wd_isaac.cmd
```

USD conversion emits small root USD plus required authored layers under
`assets/configuration/`.  Commit both locations together.

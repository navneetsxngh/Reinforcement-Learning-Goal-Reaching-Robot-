# Remaining work and limits

No blocker remains for reproducible Isaac Lab simulation, PPO training,
checkpoint loading, nominal evaluation, rendering, video capture, or TorchScript
export. Automated acceptance passed on 2026-07-17.

Remaining limitations:

1. Obstacle-rich success is below production quality. Final overall success was
   86.67%; dense layouts still produce collisions and timeouts.
2. Robot is a simulation-ready engineering model, not manufacturer-validated
   CAD/dynamics. Mass, inertia, friction, motors, delays, and sensors need real
   system identification.
3. Real hardware has not been driven. E-stop, motor-current limits, low-level
   watchdog, encoder direction, wheel radius/track, and sensor calibration remain
   mandatory.
4. Exported TorchScript parity passed, but Jetson/ROS 2 end-to-end latency and
   TensorRT optimization have not been measured.
5. Local Lenovo PC has CPU-only PyTorch and cannot replace remote Isaac GPU
   runtime. PyBullet remains optional and its two tests are skipped locally.
6. Remote 12 GB VRAM is below NVIDIA's 16 GB basic recommendation; 32 training
   environments worked, but larger visual/sensor workloads may exceed memory.

Physical deployment must not be called complete until `hardware/README.md`
acceptance tests pass.

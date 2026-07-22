# Verified Isaac stack

The production AMR4WD task was smoke-tested with:

- Windows 11;
- NVIDIA Isaac Sim 5.1;
- NVIDIA Isaac Lab 2.3.2;
- RSL-RL supplied through the Isaac Lab environment;
- NVIDIA RTX 5070 Ti Laptop GPU with 12 GB VRAM.

Verified 2026-07-16 against the official Isaac Lab release page and quickstart. Version 2.3.2 is the stable 2.x release paired with Isaac Sim 5.1; the 3.0/develop line targets Isaac Sim 6.0 and is still an Ubuntu-only beta, so it is not a compatible in-place upgrade for this Windows project.

- https://github.com/isaac-sim/IsaacLab/releases
- https://isaac-sim.github.io/IsaacLab/main/source/setup/quickstart.html

Do not install this stack through the root `requirements.txt`. Use the Isaac Lab installer and its bundled Python runtime, then launch project scripts through `D:\IsaacLab\isaaclab.bat -p`.

The GPU is below NVIDIA's higher-memory recommendation, so the project defaults to 32 environments and should be reduced if memory pressure appears.

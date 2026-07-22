# AMR4WD environment design

Authoritative implementation: `src/isaac_lab/direct_goal_env.py`.

## Task registration

Canonical Gym task ID: `Isaac-AMR4WD-Navigation-Direct-v0`.

Importing `src.isaac_lab` registers string entry points for the DirectRLEnv,
its configuration, and RSL-RL runner configuration. This matches Isaac Lab
2.3.2 task metadata consumed by `gym.make` and `--task` tooling. Run the static
gate on any project Python environment:

```powershell
python scripts\verify_isaac_task_registration.py `
  --output artifacts\verification\task_registration.json
```

Static PASS proves registry metadata and checked-in class declarations. It
explicitly does not prove Isaac imports, `gym.make`, rendering, or PhysX. The
runtime gate below supplies that evidence on the Isaac PC by instantiating
`Isaac-AMR4WD-Navigation-Direct-v0` through `gym.make`.

## Task

Robot starts at a sampled 2D pose and must reach a sampled goal in an 8 m by
8 m arena. Up to six kinematic cuboid obstacles change by episode. No path is
provided to policy.

## Timing and parallelism

| Setting | Value |
|---|---:|
| Physics step | 1/120 s |
| Decimation | 6 |
| Policy step | 1/20 s |
| Episode duration | 24 s |
| Nominal maximum steps | 480 |
| Default environments | 32 |
| Environment spacing | 10 m |

## Observation contract

Policy tensor shape is `[num_envs, 13]`:

1. Goal distance divided by `2 * arena_half_extent`.
2. Sine of goal bearing in robot frame.
3. Cosine of goal bearing in robot frame.
4. Body forward velocity divided by 1.2 m/s.
5. Body yaw rate divided by 2.5 rad/s.
6. Eight normalized obstacle ranges at 45-degree increments.

Per-episode bias has standard deviation 0.010. Per-step observation noise has
standard deviation 0.008. Final observation is clipped to `[-1.5, 1.5]`.

## Action contract

Policy tensor shape is `[num_envs, 2]`:

- `action[0]`: normalized body linear velocity.
- `action[1]`: normalized body angular velocity.

Actions are clipped to `[-1, 1]` and low-pass delayed. Nominal mapping:

```text
v       = 1.2 * action[0] m/s
omega   = 2.5 * action[1] rad/s
left    = (v - omega * 0.47 / 2) / 0.13 rad/s
right   = (v + omega * 0.47 / 2) / 0.13 rad/s
wheel order = front-left, front-right, rear-left, rear-right
```

Commands are clamped to `14 rad/s`; PhysX solver cap is `28 rad/s`, effort cap is
`18 Nm`, and implicit velocity damping starts at `2.0`. Independent wheel motor
response multipliers are sampled in `[0.82, 1.18]`. Remote motion tests must
verify wheel sign, rise time, overshoot, stop distance, and tune damping before PPO.

Every checkpoint directory must contain `policy_contract.json` with
`action_contract_version=amr4wd_body_twist_v1`. Evaluation/export reject legacy
effort checkpoints even though both policies have two outputs.

## Reset and randomization

`_reset_idx(env_ids)` updates only selected tensor rows and simulation objects.
It samples start and goal inside arena, requires at least 2 m separation, clears
root/joint velocities and action history, then randomizes:

- start position and heading;
- goal position;
- active obstacle count and placement;
- four motor multipliers;
- action-lag alpha in `[0.50, 0.75]`;
- observation bias/noise;
- friction in `[0.65, 1.25]`.

Obstacle curriculum begins with zero obstacles and adds difficulty every 8,000
common steps up to six. Early headings face roughly toward goal; later levels
sample full heading range. Evaluation mode samples one to six obstacles.

## Termination model

Natural termination:

- distance below 0.35 m;
- collision with active obstacle rectangle plus 0.34 m robot radius;
- arena boundary exit;
- base height below 0.10 m.

Truncation:

- episode time limit.

Terminal position, distance, success, collision, boundary/fall and timeout are
stored before reset for evaluator consumption.

## Verified runtime status and remaining design limits

- Exact scenario restore and three-retry bound passed runtime fingerprint checks.
- Independent one-of-N reset passed with zero neighbor state change.
- Registered task passed rendered 1/4-environment and headless 16-environment gates.
- Per-term and episode metrics reached TensorBoard during 1,600 PPO iterations.
- Obstacle ranges remain analytic rectangle rays, not physical RTX LiDAR output.
- Light remains fixed; lighting domain randomization is not implemented.

## Runtime verification commands

Commands used on Isaac PC:

```powershell
cd C:\Users\dhira\rl-goal-reaching-body-twist-v1
D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py --num_envs 1 --steps 120 --checkpoint models\isaac_lab\best_model.pt --viewport_screenshot artifacts\evaluation\rendered_1_env.png --output artifacts\verification\direct_task_1_env_rendered.json
D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py --num_envs 4 --steps 120 --checkpoint models\isaac_lab\best_model.pt --viewport_screenshot artifacts\evaluation\rendered_4_envs.png --output artifacts\verification\direct_task_4_envs_rendered.json
D:\IsaacLab\isaaclab.bat -p scripts\verify_isaac_lab_direct_task.py --headless --num_envs 16 --steps 240 --checkpoint models\isaac_lab\best_model.pt --output artifacts\verification\direct_task_16_envs_headless.json
```

`--viewport_screenshot` is optional and accepted only for an interactive
non-headless launch. Capture uses the active Isaac Sim 5.1 viewport and fails
if no PNG is produced; requesting capture never counts as successful capture.

Required runtime shapes:

```text
observations [num_envs, 13]
actions      [num_envs, 2]
rewards      [num_envs]
terminated   [num_envs]
truncated    [num_envs]
```

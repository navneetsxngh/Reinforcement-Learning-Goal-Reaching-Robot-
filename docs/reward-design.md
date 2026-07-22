# Reward design

Authoritative formula: `AMR4WDNavigationEnv._get_rewards()`.

| Term | Formula or condition | Weight | Intended behavior | Main risk |
|---|---|---:|---|---|
| Progress | previous distance minus current distance | 8.0 | Move toward goal | Noisy distance can create variance |
| Moving away | positive part of negative progress | -2.0 | Discourage retreat | Can inhibit necessary detours |
| Success | distance below 0.35 m | +20.0 | Finish task | May arrive too fast |
| Collision | rectangle collision mask | -15.0 | Avoid obstacles | Large penalty can suppress exploration |
| Invalid state | non-finite robot/task/action state | -20.0 | Reject corrupt transitions safely | Requires root-cause diagnosis, not masking |
| Boundary/fall | outside arena or low base | -8.0 | Stay in valid workspace | Edge avoidance may become overly conservative |
| Timeout | final time-limit step | -2.0 | Complete within episode | Sparse signal for long stalls |
| Step | every step | -0.01 | Prefer shorter paths | Can encourage unsafe shortcuts |
| Smoothness | squared action change | -0.01 | Reduce command jerk | Too strong can slow corrections |
| Steering | squared body yaw rate | -0.008 | Limit excessive turning | Can block obstacle avoidance |
| Command magnitude | squared normalized actions | -0.002 | Reduce unnecessary speed/turn demand | Can cause weak movement |
| Stationary | speed below 0.035 m/s while not at goal | -0.025 | Avoid stalling | Contact/slip may be misclassified |
| Forward aligned | positive forward speed times positive bearing cosine | +0.03 | Efficient forward travel | Can oppose reverse recovery |

## Interpretation

Reward trains behavior; it is not a guaranteed planner or safety rule. Collision,
boundary and timeout remain termination logic. Action clipping and hardware
safety must remain outside learned policy.

Potential reward-hacking checks:

- oscillating forward/back to exploit progress;
- spinning to align without useful displacement;
- stalling because movement costs exceed expected progress;
- cutting close to obstacle corners;
- racing into goal with excessive terminal speed;
- selecting easy early-curriculum behavior that fails later layouts.

## Instrumentation status

Current environment accumulates individual terms in `_episode_reward_sums` and
publishes reset-scoped means through `extras["log"]`. Source instrumentation is
present. Isaac/RSL-RL runtime and TensorBoard delivery have not been re-run on
current revision, so term curves remain unproven.

Implemented per-episode tags:

```text
Episode_Reward/progress
Episode_Reward/moving_away
Episode_Reward/success
Episode_Reward/collision
Episode_Reward/boundary
Episode_Reward/timeout
Episode_Reward/invalid_state
Episode_Reward/step
Episode_Reward/action_smoothness
Episode_Reward/excessive_steering
Episode_Reward/energy
Episode_Reward/stationary
Episode_Reward/forward_velocity
Episode_Termination/success
Episode_Termination/collision
Episode_Termination/boundary
Episode_Termination/timeout
Episode_Termination/invalid_state
```

Final report must retain actual emitted names rather than renaming collected data.

## Validation procedure

1. Unit-test each term with controlled tensors.
2. Run stationary, forward, reverse, turning, collision, success and timeout
   trajectories.
3. Confirm finite term values and exact aggregate sum.
4. Plot term magnitudes during smoke training.
5. Change a weight only when recorded behavior supports that change.
6. Re-run every previous scenario after any reward change.

Local regression command:

```powershell
cd "C:\Users\Lenovo\Desktop\Reinforcement Learning Project"
.\RLenv\Scripts\python.exe -m pytest -q tests\test_rewards.py tests\test_navigation_geometry.py
```

This command tests lightweight reward/geometry modules. It does not prove Isaac
runtime reward behavior.

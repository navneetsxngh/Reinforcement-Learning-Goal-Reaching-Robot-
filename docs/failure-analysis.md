# Failure analysis

Final evaluation contains 16 persistent failures among 120 scenarios.

| Failure class | Rate | Interpretation |
|---|---:|---|
| Collision | 5.83% | Policy commits to unsafe gaps or turns late in dense layouts |
| Timeout/insufficient progress | 6.67% | Policy stalls, circles, or cannot select a useful detour |
| Boundary exit | 0.83% | Recovery turn leaves arena |
| Invalid state | 0.00% | No NaN/Inf physics failure in evaluation |

Known hard named cases:

- `random_start_heading_target`: collision;
- `obstacle_blocking_direct_path`: timeout.

Dense six-obstacle video attempts also exposed timeouts and collisions. These
videos are retained rather than hidden. Nominal navigation is strong (95%), but
obstacle robustness is not production-ready.

Recommended next training stage:

1. increase obstacle curriculum duration and successful detour examples;
2. add clearance-aware reward without overwhelming goal-progress reward;
3. use short observation history or recurrent policy for partial observability;
4. compare range-ray resolution above eight directions;
5. re-evaluate on new seeds and require an explicit obstacle-success gate.

Classical or hybrid planners may outperform this reactive policy in maze-like
layouts. Current A* path is evaluation-only and never controls the robot.

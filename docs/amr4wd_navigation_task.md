# AMR4WD randomized navigation task

Every episode samples a robot pose, goal, heading, and obstacle layout. After the open-field curriculum level, at least one block is placed near the direct start-to-goal corridor, encouraging PPO to discover a detour instead of memorizing a fixed route.

The curriculum starts with the robot facing roughly toward the goal in open space. Level 1 adds off-path blocks, level 2 introduces partially blocking layouts and wider headings, and later levels use direct detours, fully random headings, and up to six blocks. Evaluation uses unseen random seeds, fully random headings, and the one-to-six obstacle range.

Observation order:

1. normalized goal distance;
2. sine of robot-frame goal bearing;
3. cosine of robot-frame goal bearing;
4. normalized forward velocity;
5. normalized yaw rate;
6. eight obstacle ranges from front counter-clockwise in 45-degree increments.

The action is normalized `[linear_velocity, angular_velocity]` under `amr4wd_body_twist_v1`. Values are clipped to `[-1, 1]`, scaled to `1.2 m/s` and `2.5 rad/s`, then converted to bounded front-left, front-right, rear-left, rear-right wheel-velocity targets using `r=0.13 m` and `L=0.47 m`.

Failures reset the episode; PPO does not store or replay a literal path. Its parameters improve from batches of rewarded and penalized experience. Random layouts, noise, and dynamics discourage memorization.

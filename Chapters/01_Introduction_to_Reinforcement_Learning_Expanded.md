# Chapter 1 - Introduction to Reinforcement Learning

## Learning How Agents Make Sequential Decisions Through Interaction

**Prerequisites:** none. **Study time:** 4-6 hours. **How to use:** read one section, inspect its figure, answer its knowledge check, then run tested code.

## Contents

- 1. What Is Reinforcement Learning?
- 2. Agent-Environment Interaction Loop
- 3. State Versus Observation
- 4. Actions
- 5. Rewards
- 6. Episodes, Termination and Truncation
- 7. Policy
- 8. Exploration Versus Exploitation
- 9. Reward Versus Return
- 10. Value Function and Q Function
- 11. Model-Based Versus Model-Free RL
- 12. Markov Decision Process Intuition
- 13. The GridWorld Learning Environment
- 14. Modernized GridWorld Code
- 15. Walk Through One Complete Episode
- 16. Code-to-Theory Mapping
- 17. Connection to Differential-Drive Robot Project
- 18. Common Misconceptions
- 19. Knowledge Checks
- 20. Exercises
- 21. Chapter Summary

## Concept map

Observation -> Policy -> Action -> Environment -> Reward and next observation

## 1. What Is Reinforcement Learning?

Reinforcement Learning, or RL, teaches a decision maker by consequences. It tries an action, sees what changes, and receives a number called reward. This differs from image classification, where a correct answer is supplied for every example. RL must discover useful action sequences. A puppy learning fetch is an analogy: treats encourage actions that eventually bring the ball back. The analogy is imperfect because a puppy has instincts and a human teacher; an RL agent only receives numbers. Riding a bicycle is another analogy: early steering errors can matter later. Our robot learns to reach a charging station by choosing wheel commands over many steps. Simulation matters because repeated unsafe trial and error on physical hardware can damage equipment or people. RL is useful when decisions affect later situations; it is not automatically better than rules, planning, or classical control [1].

![Figure 2. Agent-environment loop: actions leave the agent; observation and reward return.](../assets/chapter01/02_agent_environment_loop.png)

*Figure 2. Agent-environment loop: actions leave the agent; observation and reward return. Original illustration generated for this chapter using the GPT Image model.*

## 2. Agent-Environment Interaction Loop

Agent is the learner. Environment is everything it interacts with. At time t, environment provides observation; policy selects action; environment transitions and returns reward plus next observation. In gentle notation: s_t -> a_t -> r_(t+1), s_(t+1). Subscript t means current numbered step. For differential-drive robot, agent is policy software, environment is room, observation is goal direction and sensors, action is linear/angular velocity, and reward can measure safe progress. Episode is one start-to-goal attempt; terminal state ends task naturally.

![Figure 3. True world state can include information absent from robot observation.](../assets/chapter01/03_state_vs_observation.png)

*Figure 3. True world state can include information absent from robot observation. Original illustration generated for this chapter using the GPT Image model.*

## 3. State Versus Observation

State means complete situation needed to predict what happens next. Observation means information actually available to agent. In simple GridWorld, they can match: agent row/column and goal row/column. On real robot they differ. True state could include exact pose, floor friction, motor temperature, obstacles, and battery condition. Observation might be noisy encoder values, IMU, LiDAR, camera image, and estimated pose. Hidden or noisy information creates partial observability, the basic intuition behind a POMDP. Common confusion: state is not reward. State describes situation; reward evaluates consequence.

![Figure 4. Episode can end by success, failure, or an external time limit.](../assets/chapter01/04_episode_timeline.png)

*Figure 4. Episode can end by success, failure, or an external time limit. Original illustration generated for this chapter using the GPT Image model.*

## 4. Actions

Action is choice that changes future state. GridWorld uses countable discrete actions: up, down, left, right. Robot control is usually continuous: action [0.5, -0.2] can mean 0.5 m/s forward and -0.2 rad/s clockwise. Physical actions are bounded; software clips commands to safe limits. DQN is naturally associated with selecting from a finite action list. PPO can represent continuous action distributions. This chapter only gives orientation, not algorithm derivations.

![Figure 5. Discrete grid choices compared with bounded continuous robot controls.](../assets/chapter01/05_discrete_vs_continuous.png)

*Figure 5. Discrete grid choices compared with bounded continuous robot controls. Original illustration generated for this chapter using the GPT Image model.*

## 5. Rewards

Reward is one scalar feedback number from one transition. Positive, negative, or zero reward can all be useful. Dense reward gives frequent feedback, such as distance reduction. Sparse reward gives only goal success. A robot reward may combine progress, goal bonus, step penalty, collision penalty, boundary penalty, and smooth-action penalty. Reward is neither goal nor supervised label. Reward hacking happens when formula can be maximized without desired behavior: robot circles near target, spins for heading score, refuses to move because movement penalty dominates, or crashes to stop losses. Reward engineering is iterative: inspect actual paths, not only formula.

![Figure 6. Immediate rewards accumulate into return.](../assets/chapter01/06_reward_vs_return.png)

*Figure 6. Immediate rewards accumulate into return. Original illustration generated for this chapter using the GPT Image model.*

## 6. Episodes, Termination and Truncation

Episode begins with reset and initial observation. Every action creates a time step. Modern Gymnasium reset returns observation, info. step returns observation, reward, terminated, truncated, info [2]. terminated means natural task ending: goal reached or final collision. truncated means outside limit ended episode: maximum steps or manual simulation stop. done = terminated or truncated is convenient for control flow, but learning algorithms may need difference for correct value estimates [3].

![Figure 7. Known safe route versus trying uncertain route.](../assets/chapter01/07_exploration_vs_exploitation.png)

*Figure 7. Known safe route versus trying uncertain route. Original illustration generated for this chapter using the GPT Image model.*

## 7. Policy

Policy is decision rule. Deterministic policy always chooses same action for same input. Stochastic policy gives probabilities: at GridWorld state (2, 1), Right 0.60, Down 0.25, Up 0.10, Left 0.05; probabilities sum to one. pi(a|s) means probability of action a in state s. Policy can be lookup table, human rule, or neural network. Robot policy transforms observation vector into a bounded velocity command.

![Figure 8. Policy maps an observation to an action.](../assets/chapter01/08_policy_pipeline.png)

*Figure 8. Policy maps an observation to an action. Original illustration generated for this chapter using the GPT Image model.*

## 8. Exploration Versus Exploitation

Exploration tries uncertain choices; exploitation uses current best choice. Restaurant analogy: return to favorite restaurant or try a new one. With epsilon = 0.1, a common epsilon-greedy rule selects best action 90 percent of time and explores 10 percent; exact distribution varies by implementation. Early training needs more exploration; later training often needs less. Physical robots need guarded exploration, which is why extensive simulation is normal.

![Figure 9. State value versus action value at a navigation junction.](../assets/chapter01/09_value_vs_q_value.png)

*Figure 9. State value versus action value at a navigation junction. Original illustration generated for this chapter using the GPT Image model.*

## 9. Reward Versus Return

Reward is immediate. Return is future accumulation. G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ... . G_t and R use reward points. gamma has no unit and normally lies from 0 to 1. For rewards 1, 1, 10 and gamma 0.9: 1 + 0.9*1 + 0.9^2*10 = 10.0. With gamma 0, only immediate reward matters. With gamma 0.99, distant outcomes matter much more. Discounting helps prioritize timely results and keeps endless sums controlled [1].

![Figure 10. Planning with a model versus learning from experience.](../assets/chapter01/10_model_based_vs_model_free.png)

*Figure 10. Planning with a model versus learning from experience. Original illustration generated for this chapter using the GPT Image model.*

## 10. Value Function and Q Function

V^pi(s) asks: how good is this situation if policy pi is followed? Q^pi(s,a) asks: how good is taking this action in this situation, then following pi? They are expected future returns, not immediate reward. At junction, Q values Up 1.5, Down -0.2, Left 0.7, Right 3.8 make a greedy choice Right. DQN approximates Q-values with neural network [4]. PPO commonly learns policy plus critic value estimate. Both values depend on rewards, dynamics, and policy.

![Figure 11. GridWorld path: four right moves followed by four down moves.](../assets/chapter01/11_gridworld.png)

*Figure 11. GridWorld path: four right moves followed by four down moves. Original illustration generated for this chapter using the GPT Image model.*

## 11. Model-Based Versus Model-Free RL

A model predicts next state and reward. Model-based RL learns or uses such model to plan ahead, like checking map before driving. Model-free RL learns policy or values directly from experience; Q-learning, DQN, and PPO are standard examples. Model-based methods may use experience efficiently but can suffer from wrong model predictions. Knowing robot kinematics does not automatically make policy model-based. Hybrid robots often use learned policy above conventional low-level controller.

![Figure 12. Learning progression from GridWorld to real robot.](../assets/chapter01/12_learning_progression.png)

*Figure 12. Learning progression from GridWorld to real robot. Original illustration generated for this chapter using the GPT Image model.*

## 12. Markov Decision Process Intuition

An MDP writes task as M = (S, A, P, R, gamma): states, actions, transition dynamics, rewards, discount. Markov property says current state contains information needed for future; full history is unnecessary. Robot position alone may fail this: same position with different velocity can lead to different next position. Add heading and speed to make state more predictive. This is a useful modeling assumption, not magic truth.

## 13. The GridWorld Learning Environment

GridWorld is a teaching laboratory. It removes wheel motors, sensors, and continuous physics, leaving interaction loop visible. Five-by-five grid has start, goal, action mapping, boundary handling, reset, step, reward, and render. Its simplicity makes bugs obvious before a robot simulator adds complexity.

## 14. Modernized GridWorld Code

Code below keeps NumPy and Matplotlib only. Explicit constants avoid mysterious numbers. Validation rejects invalid sizes and positions. Maximum steps creates truncation. Info dictionary carries debugging details. Deterministic seed parameter makes later randomization reproducible. The code was tested by the build script; the specified eight moves reach target and return 9.3.

## 15. Walk Through One Complete Episode

Actions Right, Right, Right, Right, Down, Down, Down, Down move from (0, 0) to (4, 4). First seven non-goal moves each give -0.1. Final goal move gives +10.0. Undiscounted return is 7*(-0.1)+10.0 = 9.3. The final transition is terminated True; no transition is truncated in this successful path.

## 16. Code-to-Theory Mapping

environment.reset begins episode. observation is information available to agent. action is decision. environment.step(action) performs transition. reward is immediate feedback. terminated is natural ending; truncated is external ending. total_reward is undiscounted episode return. render is visual debugging. Understand these ideas; do not memorize code mechanically.

## 17. Connection to Differential-Drive Robot Project

Grid cell becomes continuous robot pose. Up/down/left/right become linear and angular velocity. Exact grid position becomes estimated pose or sensor observation. Boundary becomes physical workspace. Goal cell becomes goal region. New difficulty comes from wheel dynamics, noise, delays, friction, partial observations, safety, and sim-to-real gap. Core loop remains agent, environment, observation, action, reward, policy, episode, return. Progression: GridWorld -> 2D kinematics -> Isaac Sim -> Isaac Lab -> real robot. Isaac Lab supports GPU-accelerated robot learning workflows and separates environment concerns such as actions, observations, rewards, and resets [5].

## 18. Common Misconceptions

Incorrect: reward is state. Correct: state describes situation; reward scores transition. Incorrect: agent learns after one success. Correct: learning needs many varied episodes. Incorrect: high one-step reward proves good policy. Correct: long-term safety and success matter. Incorrect: observation always contains full state. Correct: robotics sensors are partial/noisy. Incorrect: model-free means no physics. Correct: algorithm need not use learned model; robot can still obey physics. Incorrect: RL always beats control. Correct: simple thresholds, complete-map planning, inverse kinematics, or labeled data can be better. Incorrect: simulation policy automatically works on hardware. Correct: validate and reduce sim-to-real gap.

## 19. Knowledge Checks

Recall: What does an agent receive after action? Concept: Why can termination and truncation differ? Robot application: Why clip wheel commands? Recall: What is gamma? Concept: Why can a policy be stochastic? Robot application: Why train exploration in simulation? Answer key appears after exercises.

## 20. Exercises

Beginner: change goal; find shortest actions; add stay action; change step penalty; explain continuous wheel action. Intermediate: randomize start with seed; add maximum episode length; add obstacle; record transitions; calculate discounted return; compare policies. Challenge: random policy; plot five episodes; add Manhattan distance; design progress reward; identify reward hacking; turn class into Gymnasium environment. For every exercise: state objective, make one change, predict behavior, then test. Hint: keep a known successful path as regression test.

## 21. Chapter Summary

You should now explain agent, environment, state, observation, action, reward, episode, return, policy, V value, Q value, exploration, exploitation, model-based/model-free RL, discrete/continuous actions, termination, and truncation. Next chapters add mathematics of MDPs, Python tools, and differential-drive kinematics. Five essentials: RL learns from interaction; reward differs from return; observation may be incomplete; policy selects actions; safe robot RL starts in simulation.

## Modernized GridWorld code

Purpose: implement the exact interaction API explained above. Expected output: final position `(4, 4)` and undiscounted return `9.3`.

```python
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class GridWorld:
    """Small deterministic GridWorld with a modern Gymnasium-like API."""

    size: int = 5
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (4, 4)
    max_steps: int = 20

    UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

    def __post_init__(self) -> None:
        if self.size < 2 or self.max_steps < 1:
            raise ValueError("size >= 2 and max_steps >= 1 are required")
        for position in (self.start, self.goal):
            if not all(0 <= value < self.size for value in position):
                raise ValueError("start and goal must be inside the grid")
        self.agent_position = self.start
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[tuple[int, int], dict[str, Any]]:
        """Start a new episode and return observation plus diagnostic info."""
        del seed
        self.agent_position, self.steps = self.start, 0
        return self.agent_position, {"steps": self.steps, "goal": self.goal}

    def step(self, action: int) -> tuple[tuple[int, int], float, bool, bool, dict[str, Any]]:
        """Apply one discrete move using modern terminated/truncated flags."""
        moves = {self.UP: (-1, 0), self.DOWN: (1, 0), self.LEFT: (0, -1), self.RIGHT: (0, 1)}
        if action not in moves:
            raise ValueError("action must be UP, DOWN, LEFT, or RIGHT")
        row, column = self.agent_position
        row_change, column_change = moves[action]
        self.agent_position = (
            int(np.clip(row + row_change, 0, self.size - 1)),
            int(np.clip(column + column_change, 0, self.size - 1)),
        )
        self.steps += 1
        terminated = self.agent_position == self.goal
        truncated = self.steps >= self.max_steps and not terminated
        reward = 10.0 if terminated else -0.1
        info = {"steps": self.steps}
        return self.agent_position, reward, terminated, truncated, info


environment = GridWorld()
observation, info = environment.reset(seed=7)
actions = [GridWorld.RIGHT] * 4 + [GridWorld.DOWN] * 4
total_reward = 0.0

for step_number, action in enumerate(actions, start=1):
    observation, reward, terminated, truncated, info = environment.step(action)
    total_reward += reward
    print(step_number, observation, reward, terminated, truncated)
    if terminated or truncated:
        break

print(f"Undiscounted episode return: {total_reward:.1f}")
```

## Complete episode table

| Step | Action | Previous position | Reward | Terminated | Truncated |
|---:|---|---|---:|---|---|
| 1 | RIGHT | (0, 0) | -0.1 | False | False |
| 2 | RIGHT | (0, 1) | -0.1 | False | False |
| 3 | RIGHT | (0, 2) | -0.1 | False | False |
| 4 | RIGHT | (0, 3) | -0.1 | False | False |
| 5 | DOWN | (0, 4) | -0.1 | False | False |
| 6 | DOWN | (1, 4) | -0.1 | False | False |
| 7 | DOWN | (2, 4) | -0.1 | False | False |
| 8 | DOWN | (3, 4) | 10.0 | True | False |

## Quick quiz

1. What is the agent?
2. State one difference between state and observation.
3. Why is reward not return?
4. What flag indicates a time-limit end?
5. Which actions fit DQN most directly?

## Answer key

1. Decision maker. 2. Observation may be partial/noisy. 3. Return includes future rewards. 4. `truncated`. 5. Finite discrete actions.

## References

See `references/chapter01_references.md`.

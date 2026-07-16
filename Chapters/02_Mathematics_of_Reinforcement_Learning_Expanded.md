# Chapter 2 - Mathematics of Reinforcement Learning

## Beginner guide to MDPs, returns, Bellman backups, and learning updates

**Prerequisites:** Chapter 1. **Study time:** 4-6 hours.

## Learning objective

Learn how RL describes a decision problem using an MDP, how future reward becomes return, and how value estimates improve. This chapter uses small numbers before neural networks or robot simulators.

## 1. Why mathematics helps

Math is a precise language for asking: if robot is here and takes this action, what may happen next, and how good is that over time? It does not replace intuition. It prevents hidden assumptions. A differential-drive robot later uses same ideas with positions, wheel speeds, and sensor observations.

## 2. Markov Decision Process

An MDP is written M = (S, A, P, R, gamma). S is possible states, such as robot location and heading. A is available actions, such as turning or moving forward. P is transition rule: probability of next state after action. R is reward rule. gamma is discount factor. Markov property means current state contains information needed to predict future. Position alone may be insufficient if current speed changes next position; include speed when it matters.

## 3. Return

Reward is one immediate score. Return is sum of current and future rewards. G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ... . G_t and R use reward points. gamma has no unit. For rewards 1, 1, 10 and gamma 0.9, return is 1 + 0.9*1 + 0.9^2*10 = 10.0. gamma near zero prefers immediate reward; gamma near one values distant goal more.

## 4. Bellman idea

Bellman idea rewrites long return one step at a time: value now equals immediate reward plus discounted estimated value later. In deterministic world, Q(s,a) = r + gamma V(next_state). It is like route planning: score first road segment, then add expected quality of rest of route.

## 5. Policy evaluation and improvement

Policy evaluation asks how good a fixed decision rule is. Policy improvement changes rule by selecting actions with better estimated values. Repeat evaluation and improvement, and policy can improve. Do not mix them: first measure current rule, then decide whether to change it.

## 6. Dynamic programming

Dynamic programming knows environment model P and R. It repeatedly backs values up from next states. Value iteration chooses best action during each backup. Policy iteration alternates evaluation then improvement. This is excellent for small known worlds, but a real robot often does not know exact floor friction or transition probabilities.

## 7. Monte Carlo and TD

Monte Carlo waits for complete episode, then learns from actual return. TD learning updates after one transition: V(s) = V(s) + alpha [r + gamma V(s_next) - V(s)]. alpha is unitless learning rate. Bracket is TD error, or surprise. Monte Carlo needs episode end; TD can learn while robot is still moving.

## 8. Robot connection

For goal-reaching robot, state might include relative goal distance, bearing, and speed. Action could be linear and angular velocity. Transition is changed pose after small time step. Reward can reward safe progress. Same math remains; only state/action spaces become larger and often continuous.

## 9. Common mistakes

Do not confuse transition probability with reward. Do not treat gamma as learning rate. Do not use gamma=1 for endless tasks without checking return. Do not claim value is immediate reward. Do not treat one value-iteration sweep as final answer.

## 10. Exercises

Beginner: calculate return for rewards [-1, -1, 10] using gamma 0.9. Intermediate: add an obstacle state and collision reward. Challenge: change transition model so forward action succeeds 80 percent of time, then calculate expected backup.

## Summary

MDP defines decision world. Return values future reward. Bellman backup connects one step to future. Dynamic programming uses known model. Monte Carlo waits for full episode. TD learns from one transition. Chapter 3 turns this math into Python tools and standard RL libraries.

## Worked numerical example

Tiny navigation world has states `start`, `middle`, `goal`. Forward from start gives reward -1 and reaches middle. Forward from middle gives +10 and reaches goal. With gamma 0.9, return from start is `-1 + 0.9*10 = 8.0` reward points.

## Notebook

Run [02_Mathematics_of_Reinforcement_Learning.ipynb](../Notebooks/02_Mathematics_of_Reinforcement_Learning.ipynb). Notebook includes Markdown explanation before every code cell, then executable examples for MDP definition, discounted return, Bellman backup, value iteration, and TD update.

## References

1. Sutton, R. S., and Barto, A. G. *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. https://mitpress.mit.edu/9780262039246/reinforcement-learning/
2. Gymnasium Documentation. *Environment API*. Accessed 15 July 2026. https://gymnasium.farama.org/api/env/

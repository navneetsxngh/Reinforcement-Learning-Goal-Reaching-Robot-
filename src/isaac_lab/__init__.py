"""Remote-only NVIDIA Isaac Lab task package for differential-drive goal reaching.

The executable PhysX task is :mod:`direct_goal_env`; its RSL-RL PPO setup is
:mod:`rsl_rl_goal_cfg`.  Isaac Lab imports remain remote-only because they need
Isaac Sim and an NVIDIA GPU.  See this folder's README for current commands.
"""

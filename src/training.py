"""PPO training preparation using Stable-Baselines3.

This module builds the model and callbacks but does NOT start training here.
The user calls train_ppo(config) later, after installing the heavy dependencies
(gymnasium, stable-baselines3, torch, tensorboard).

Callback frequency fix:
    checkpoint_freq and eval_freq are measured in ENVIRONMENT TIMESTEPS, not in
    callback calls. A value of 10000 means "every 10000 env steps", not "every 4
    steps". This is guaranteed by custom callbacks that key on
    `self.num_timesteps` (the true env-step counter maintained by SB3), instead of
    relying on SB3's call-count-based save_freq/eval_freq, which would divide by
    n_steps and round.

Reproducibility: sets Python, numpy, and torch seeds; the env also takes a seed.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np

from .config import ProjectConfig
from .environment import GoalReachingEnv


def set_seeds(seed: int) -> None:
    """Seed Python random, numpy, and torch (if installed) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # heavy optional dependency

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        # torch not installed yet; seeds for python+numpy still set.
        pass


def build_env(config: ProjectConfig, render_mode: str | None = None) -> GoalReachingEnv:
    """Construct a GoalReachingEnv from a ProjectConfig.

    render_mode: override EnvConfig.render_mode for this env (use None for training,
    "matplotlib" for visualization). Training envs should not render.
    """
    from dataclasses import replace

    env_config = config.env
    if render_mode is not None:
        # Frozen dataclass: replace with a copy carrying the requested render_mode.
        env_config = replace(env_config, render_mode=render_mode)
    return GoalReachingEnv(
        env_config=env_config,
        reward_config=config.reward,
        dr_config=config.domain_randomization,
        robot_params=config.robot,
    )


def should_trigger(
    num_timesteps: int, every: int, last_trigger: int
) -> tuple[bool, int]:
    """Decide whether a timestep-keyed callback should fire now.

    Inputs:
        num_timesteps: current total env steps (SB3 `self.num_timesteps`).
        every: trigger period in env steps (e.g. 10000).
        last_trigger: env-step count at which the callback last fired (0 at start).
    Output: (fire_now, new_last_trigger). Fires when num_timesteps has reached or
    passed last_trigger + every. new_last_trigger advances by `every` so the next
    fire happens exactly `every` steps later, regardless of how many extra steps
    accumulated since the last check.
    """
    if every <= 0:
        raise ValueError("every must be positive")
    if num_timesteps >= last_trigger + every:
        return True, last_trigger + every
    return False, last_trigger


class TimedCheckpointCallback:
    """Stable-Baselines3 callback that saves a checkpoint every N env timesteps.

    Uses num_timesteps (true env steps) so `save_every_timesteps=10000` means
    10000 env steps between checkpoints, not 10000 callback calls.
    """

    def __init__(self, save_every_timesteps: int, save_path: str, name_prefix: str = "ppo") -> None:
        if save_every_timesteps <= 0:
            raise ValueError("save_every_timesteps must be positive")
        self.save_every_timesteps = save_every_timesteps
        self.save_path = Path(save_path)
        self.name_prefix = name_prefix
        self._last_trigger = 0

    def _on_training_start(self, model: Any) -> None:
        """Create the save directory and reset the trigger counter."""
        self.save_path.mkdir(parents=True, exist_ok=True)
        self._last_trigger = 0

    def _on_step(self, model: Any) -> bool:
        """Save a checkpoint if enough env timesteps have elapsed."""
        fire, new_last = should_trigger(
            int(model.num_timesteps), self.save_every_timesteps, self._last_trigger
        )
        if fire:
            self._last_trigger = new_last
            model.save(str(self.save_path / f"{self.name_prefix}_{int(model.num_timesteps)}_steps"))
        return True  # returning True keeps training running


class TimedEvalCallback:
    """Stable-Baselines3 callback that evaluates the policy every N env timesteps.

    Runs `n_eval_episodes` on a separate eval env, tracks the best mean reward,
    and saves the best model to `best_model_save_path`. Uses num_timesteps so
    `eval_every_timesteps=10000` means 10000 env steps between evaluations.
    """

    def __init__(
        self,
        eval_env: GoalReachingEnv,
        eval_every_timesteps: int,
        n_eval_episodes: int,
        best_model_save_path: str,
    ) -> None:
        if eval_every_timesteps <= 0:
            raise ValueError("eval_every_timesteps must be positive")
        if n_eval_episodes <= 0:
            raise ValueError("n_eval_episodes must be positive")
        self.eval_env = eval_env
        self.eval_every_timesteps = eval_every_timesteps
        self.n_eval_episodes = n_eval_episodes
        self.best_model_save_path = Path(best_model_save_path)
        self._last_trigger = 0
        self._best_mean_reward = -np.inf

    def _on_training_start(self, model: Any) -> None:
        """Create the best-model directory and reset counters."""
        self.best_model_save_path.mkdir(parents=True, exist_ok=True)
        self._last_trigger = 0
        self._best_mean_reward = -np.inf

    def _on_step(self, model: Any) -> bool:
        """Evaluate and save best model if enough env timesteps have elapsed."""
        fire, new_last = should_trigger(
            int(model.num_timesteps), self.eval_every_timesteps, self._last_trigger
        )
        if fire:
            self._last_trigger = new_last
            self._run_evaluation(model)
        return True

    def _run_evaluation(self, model: Any) -> None:
        """Run eval episodes and save the model if it beats the best mean reward."""
        # Lazy import to avoid a hard dependency for module inspection.
        from .evaluation import evaluate_policy

        metrics = evaluate_policy(
            model, self.eval_env, n_episodes=self.n_eval_episodes, deterministic=True
        )
        mean_reward = float(metrics["mean_reward"])
        if mean_reward > self._best_mean_reward:
            self._best_mean_reward = mean_reward
            model.save(str(self.best_model_save_path / "best_model"))


def make_callbacks(config: ProjectConfig) -> list[Any]:
    """Build SB3-compatible callbacks keyed on env timesteps.

    Returns a list of two objects with `_on_training_start(model)` and
    `_on_step(model)` methods, wrapped so Stable-Baselines3 can call them.
    checkpoint_freq and eval_freq are interpreted as env timesteps exactly.
    """
    # SB3 callbacks must subclass BaseCallback; import lazily so this module can
    # be imported without stable_baselines3 installed.
    from stable_baselines3.common.callbacks import BaseCallback

    model_dir = Path(config.training.model_dir)
    eval_env = build_env(config, render_mode=None)

    timed_checkpoint = TimedCheckpointCallback(
        save_every_timesteps=config.training.checkpoint_freq,
        save_path=str(model_dir / "checkpoints"),
        name_prefix="ppo",
    )
    timed_eval = TimedEvalCallback(
        eval_env=eval_env,
        eval_every_timesteps=config.training.eval_freq,
        n_eval_episodes=config.training.n_eval_episodes,
        best_model_save_path=str(model_dir / "best"),
    )

    class _CheckpointAdapter(BaseCallback):
        """Adapter so SB3 can drive TimedCheckpointCallback."""

        def _on_training_start(self) -> None:
            super()._on_training_start()
            timed_checkpoint._on_training_start(self.model)

        def _on_step(self) -> bool:
            return timed_checkpoint._on_step(self.model)

    class _EvalAdapter(BaseCallback):
        """Adapter so SB3 can drive TimedEvalCallback."""

        def _on_training_start(self) -> None:
            super()._on_training_start()
            timed_eval._on_training_start(self.model)

        def _on_step(self) -> bool:
            return timed_eval._on_step(self.model)

    # Expose the underlying timed config for tests/inspection.
    _CheckpointAdapter.timed = timed_checkpoint  # type: ignore[attr-defined]
    _EvalAdapter.timed = timed_eval  # type: ignore[attr-defined]
    return [_CheckpointAdapter(), _EvalAdapter()]


def train_ppo(config: ProjectConfig) -> None:
    """Build and train a PPO model on GoalReachingEnv. Saves the final model.

    Steps: set seeds, create training env, build PPO(MlpPolicy), attach callbacks,
    run model.learn(total_timesteps), save to model_dir/ppo_final.zip.
    Callbacks fire every checkpoint_freq/eval_freq ENV timesteps (not calls).
    Does NOT run here; the user invokes this after installing dependencies.
    """
    set_seeds(config.training.seed)
    config.ensure_dirs()

    from stable_baselines3 import PPO

    env = build_env(config, render_mode=None)
    model = PPO(
        policy=config.training.policy,
        env=env,
        learning_rate=config.training.learning_rate,
        n_steps=config.training.n_steps,
        batch_size=config.training.batch_size,
        gamma=config.training.gamma,
        seed=config.training.seed,
        tensorboard_log=config.training.log_dir,
        verbose=1,
    )
    model.learn(
        total_timesteps=config.training.total_timesteps,
        callback=make_callbacks(config),
        progress_bar=False,
    )
    model.save(Path(config.training.model_dir) / "ppo_final")
    env.close()
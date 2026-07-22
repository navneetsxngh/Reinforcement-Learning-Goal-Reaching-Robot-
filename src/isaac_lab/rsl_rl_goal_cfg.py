"""RSL-RL PPO configuration for AMR4WD randomized-obstacle navigation."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class AMR4WDPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO settings for the 13-observation, four-wheel AMR policy."""

    num_steps_per_env = 48
    max_iterations = 1600
    save_interval = 50
    experiment_name = "amr4wd_navigation_isaac_lab"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="src.isaac_lab.tracking_ppo:TrackingPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

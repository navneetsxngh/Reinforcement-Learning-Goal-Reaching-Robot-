"""RSL-RL PPO extension that exposes measured policy KL to TensorBoard."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO


class TrackingPPO(PPO):
    """Preserve upstream PPO behavior while returning mean minibatch KL."""

    def update(self) -> dict[str, float]:
        kl_samples: list[torch.Tensor] = []
        original_get_kl = self.actor.get_kl_divergence

        def tracked_get_kl(old_distribution_params, distribution_params):
            kl = original_get_kl(old_distribution_params, distribution_params)
            kl_samples.append(torch.mean(kl.detach()))
            return kl

        self.actor.get_kl_divergence = tracked_get_kl
        try:
            losses = super().update()
        finally:
            self.actor.get_kl_divergence = original_get_kl
        if not kl_samples:
            raise RuntimeError(
                "PPO produced no KL samples; adaptive schedule/desired_kl configuration changed"
            )
        losses["kl"] = float(torch.stack(kl_samples).mean().item())
        return losses

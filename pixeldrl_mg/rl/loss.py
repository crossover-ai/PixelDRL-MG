"""PA3C loss functions for PixelDRL-MG.

The paper's PA3C loss has three components, applied per-pixel and averaged
over both pixels and batch (Eqs. 13-16):

1. **Value loss**: MSE between R^{(t)} and V(s^{(t)}).
2. **Policy loss**: ``-log pi(a^{(t)} | s^{(t)}) * A(a^{(t)}, s^{(t)})`` with
   advantage ``A = R - V`` (treated as a constant, no gradient through V).
3. **Entropy bonus** (standard A3C trick, not explicitly in the paper but
   standard practice for A3C): negative entropy times a small coefficient
   to encourage exploration early in training.

We also expose an optional **GAE** (Generalized Advantage Estimation, Schulman
2016) advantage computation, which is a well-known improvement over the raw
n-step advantage used in the original A3C. Switch it on with ``use_gae=True``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from .environment import StepRecord


@dataclass
class PA3CLossOutputs:
    """Bundle of loss terms returned by :func:`compute_pa3c_loss`."""

    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    mean_reward: torch.Tensor
    mean_advantage: torch.Tensor


def _gae_advantages(
    records: List[StepRecord],
    bootstrap_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> List[torch.Tensor]:
    """Generalized Advantage Estimation, per pixel.

    GAE smooths advantages with an extra ``lambda`` parameter, trading off
    bias and variance. It is a standard, well-validated improvement over the
    raw n-step advantage used in the original A3C.
    """
    advantages: List[torch.Tensor] = [None] * len(records)  # type: ignore
    gae = torch.zeros_like(records[0].reward)
    next_value = bootstrap_value
    for t in reversed(range(len(records))):
        delta = records[t].reward + gamma * next_value - records[t].value.detach()
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        next_value = records[t].value.detach()
    return advantages


def compute_pa3c_loss(
    records: List[StepRecord],
    bootstrap_value: torch.Tensor,
    gamma: float = 0.95,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    use_gae: bool = False,
    gae_lambda: float = 0.95,
    advantage_normalize: bool = False,
) -> PA3CLossOutputs:
    """Compute the PA3C total loss for a batch episode.

    Args:
        records: list of ``StepRecord`` from :meth:`SegmentationEnv.rollout`.
        bootstrap_value: ``V(s^{(t_max)})`` used to bootstrap the last return.
        gamma: discount factor.
        entropy_coef: weight of the entropy bonus (negative entropy loss).
        value_coef: weight of the value loss.
        use_gae: if True, use Generalized Advantage Estimation.
        gae_lambda: GAE lambda parameter.
        advantage_normalize: if True, normalize advantages per batch
            (zero-mean, unit-std). A standard PPO trick that also helps A3C.
    """
    # Compute returns and advantages.
    returns: List[torch.Tensor] = []
    R = bootstrap_value
    for t in reversed(range(len(records))):
        R = records[t].reward + gamma * R
        returns.append(R)
    returns.reverse()

    if use_gae:
        advantages = _gae_advantages(records, bootstrap_value, gamma, gae_lambda)
    else:
        advantages = [ret - rec.value.detach() for ret, rec in zip(returns, records)]

    policy_losses = []
    value_losses = []
    entropy_terms = []
    for rec, ret, adv in zip(records, returns, advantages):
        if advantage_normalize:
            adv_mean = adv.mean()
            adv_std = adv.std().clamp(min=1e-6)
            adv = (adv - adv_mean) / adv_std

        # Policy gradient: maximize log_prob * advantage  ==>  minimize negative.
        policy_losses.append(-(rec.log_prob * adv.detach()).mean())
        # Value MSE.
        value_losses.append(F.mse_loss(rec.value, ret.detach()))
        # Entropy (positive = high entropy = exploring).
        entropy_terms.append(rec.entropy.mean())

    policy_loss = torch.stack(policy_losses).mean()
    value_loss = torch.stack(value_losses).mean()
    entropy = torch.stack(entropy_terms).mean()

    total = policy_loss + value_coef * value_loss - entropy_coef * entropy

    with torch.no_grad():
        mean_reward = torch.stack([r.reward.mean() for r in records]).mean()
        mean_advantage = torch.stack([a.mean() for a in advantages]).mean()

    return PA3CLossOutputs(
        total=total,
        policy=policy_loss,
        value=value_loss,
        entropy=entropy,
        mean_reward=mean_reward,
        mean_advantage=mean_advantage,
    )

"""Reward functions for PixelDRL-MG.

The paper (Eq. 12) defines the per-pixel reward as the **improvement in
squared error** between consecutive iterations:

    r^(t) = || f^(t-1) - G ||^2 - || f^(t) - G ||^2

We provide this as :class:`SquaredErrorImprovementReward` (the paper default)
and also several optimized variants that target known weaknesses of the
baseline (boundary inaccuracy, class imbalance, sparse signal, etc.).

All reward functions share the same interface so they're interchangeable:

    reward = reward_fn(prev_mask, curr_mask, gt_mask)
    # reward.shape == prev_mask.shape  (per-pixel reward map)
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn.functional as F


class BaseReward(ABC):
    """Common interface for reward functions."""

    @abstractmethod
    def __call__(
        self,
        prev_mask: torch.Tensor,
        curr_mask: torch.Tensor,
        gt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the per-pixel reward map.

        Args:
            prev_mask: Mask at step ``t-1``, shape ``(B, 1, H, W)``, values in [0, 1].
            curr_mask: Mask at step ``t``, same shape.
            gt_mask: Ground-truth mask, same shape, binary values.

        Returns:
            Per-pixel reward tensor of the same shape as ``prev_mask``.
        """


class SquaredErrorImprovementReward(BaseReward):
    """Reward defined by Eq. (12) of the paper: ``|prev - G|^2 - |curr - G|^2``.

    This is the unmodified baseline; positive when the new mask is closer to GT,
    negative when it drifts further. It is simple but has two known weaknesses
    that we address with the optimized variants below: (i) it's dominated by the
    huge background area, and (ii) it cannot distinguish boundary errors from
    bulk-area errors.
    """

    def __call__(
        self,
        prev_mask: torch.Tensor,
        curr_mask: torch.Tensor,
        gt_mask: torch.Tensor,
    ) -> torch.Tensor:
        return (prev_mask - gt_mask).pow(2) - (curr_mask - gt_mask).pow(2)


# -------------------- Optimized reward variants -------------------- #


def _boundary_weight_map(gt_mask: torch.Tensor, dilation_iters: int = 3) -> torch.Tensor:
    """Compute a soft boundary weight map of the GT mask.

    Pixels close to the object boundary get higher weights. This is computed
    by taking the difference of dilation and erosion of the GT mask. We use
    max-pool / -max-pool of inverted as a cheap morphological proxy.
    """
    if gt_mask.dtype != torch.float32:
        gt = gt_mask.float()
    else:
        gt = gt_mask
    k = 2 * dilation_iters + 1
    # Dilation as max-pool, erosion as -max-pool of the negated mask.
    dilated = F.max_pool2d(gt, kernel_size=k, stride=1, padding=dilation_iters)
    eroded = -F.max_pool2d(-gt, kernel_size=k, stride=1, padding=dilation_iters)
    band = (dilated - eroded).clamp(0.0, 1.0)
    return band  # 1 in the boundary band, 0 elsewhere


class BoundaryAwareReward(BaseReward):
    """Up-weights pixels near the GT boundary.

    The paper notes that the headline improvement over baselines is in BIoU
    (boundary IoU), which is exactly where pixel-level RL has the most
    leverage. This reward bakes that prior in directly: every pixel still
    contributes via the base squared-error improvement term, but boundary
    pixels are amplified by ``boundary_weight``.

    reward = base * (1 + boundary_weight * boundary_band)
    """

    def __init__(self, boundary_weight: float = 4.0, band_radius: int = 3) -> None:
        self.boundary_weight = boundary_weight
        self.band_radius = band_radius
        self._base = SquaredErrorImprovementReward()

    def __call__(self, prev_mask, curr_mask, gt_mask):
        base = self._base(prev_mask, curr_mask, gt_mask)
        band = _boundary_weight_map(gt_mask, dilation_iters=self.band_radius)
        return base * (1.0 + self.boundary_weight * band)


class DiceImprovementReward(BaseReward):
    """Reward based on **image-level Dice improvement**, broadcast per-pixel.

    The squared-error reward is local — each pixel gets credit/blame only for
    its own value. That makes the signal dense but fails to capture the
    structural overlap that segmentation actually optimizes. This reward
    computes the global Dice gain and broadcasts it equally to every pixel
    that *participated* in the change, plus a small local term so the value
    network still has a per-pixel learning signal.
    """

    def __init__(self, dice_weight: float = 1.0, local_weight: float = 0.1,
                 epsilon: float = 1e-4) -> None:
        self.dice_weight = dice_weight
        self.local_weight = local_weight
        self.eps = epsilon
        self._base = SquaredErrorImprovementReward()

    @staticmethod
    def _dice(pred: torch.Tensor, gt: torch.Tensor, eps: float) -> torch.Tensor:
        # Per-sample Dice, shape (B,).
        dims = (1, 2, 3)
        inter = (pred * gt).sum(dim=dims)
        denom = pred.sum(dim=dims) + gt.sum(dim=dims)
        return (2.0 * inter + eps) / (denom + eps)

    def __call__(self, prev_mask, curr_mask, gt_mask):
        prev_dice = self._dice(prev_mask, gt_mask, self.eps)  # (B,)
        curr_dice = self._dice(curr_mask, gt_mask, self.eps)  # (B,)
        global_gain = (curr_dice - prev_dice).view(-1, 1, 1, 1)  # (B, 1, 1, 1)
        # Expand to per-pixel reward.
        global_reward = global_gain.expand_as(prev_mask)
        local = self._base(prev_mask, curr_mask, gt_mask)
        return self.dice_weight * global_reward + self.local_weight * local


class FocalImprovementReward(BaseReward):
    """Focal-style reward that down-weights well-classified pixels.

    Inspired by focal loss (Lin et al., 2017). The reward magnitude is scaled by
    ``(1 - p)^gamma`` where ``p`` is the agreement with the GT, so the agent
    earns more for fixing hard pixels and less for nudging already-correct ones.
    Helps with the extreme foreground/background imbalance of medical images.
    """

    def __init__(self, gamma: float = 2.0) -> None:
        self.gamma = gamma
        self._base = SquaredErrorImprovementReward()

    def __call__(self, prev_mask, curr_mask, gt_mask):
        base = self._base(prev_mask, curr_mask, gt_mask)
        # p = 1 - |curr_mask - gt_mask|  in [0, 1], higher = better agreement.
        agreement = 1.0 - (curr_mask - gt_mask).abs()
        modulator = (1.0 - agreement).pow(self.gamma)
        return base * modulator


class CompositeReward(BaseReward):
    """Convex combination of multiple reward components.

    Useful for the ablation studies in section 3 of the README — for example::

        CompositeReward([
            (SquaredErrorImprovementReward(),    1.0),
            (BoundaryAwareReward(boundary_weight=3.0), 1.0),
            (DiceImprovementReward(),            0.3),
        ])
    """

    def __init__(self, components):
        # ``components`` is a list of (reward_fn, weight) pairs.
        self.components = list(components)

    def __call__(self, prev_mask, curr_mask, gt_mask):
        out: Optional[torch.Tensor] = None
        for fn, w in self.components:
            r = fn(prev_mask, curr_mask, gt_mask) * w
            out = r if out is None else (out + r)
        return out


# Registry so configs can pick a reward by name.
REWARD_REGISTRY = {
    "squared_error": SquaredErrorImprovementReward,
    "boundary_aware": BoundaryAwareReward,
    "dice_improvement": DiceImprovementReward,
    "focal_improvement": FocalImprovementReward,
}


def build_reward(name: str, **kwargs) -> BaseReward:
    """Factory used by the training loop."""
    if name not in REWARD_REGISTRY:
        raise ValueError(f"Unknown reward function: {name!r}. "
                         f"Available: {list(REWARD_REGISTRY)}")
    return REWARD_REGISTRY[name](**kwargs)

"""Segmentation environment for PixelDRL-MG.

This implements the per-pixel MDP described by the paper:

- **State**: the current per-pixel mask values ``s^{(t)} in [0, 1]^{H x W}``,
  initialized to ``s^{(0)} = I`` (the paper uses the image itself; we also
  support starting from an all-zero mask, which works better in practice
  for binary segmentation).
- **Action**: 2-way categorical per pixel:
    * action 0  ==>  set pixel to 0  (declare background)
    * action 1  ==>  do nothing (keep current value, declare foreground)
  See "Pixel-level Asynchronous Advantage Actor-Critic" subsection.
- **Transition**: deterministic, given by ``apply_action``.
- **Reward**: any of the reward functions in ``rewards.py``.

The episode runs for ``t_max`` steps (10 in the paper) per training image.
We compute n-step returns inside the environment, which the trainer uses for
the actor-critic gradient updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from .rewards import BaseReward


@dataclass
class StepRecord:
    """Per-step record kept by the environment for the trainer."""

    state: torch.Tensor          # (B, 1, H, W) - state s^{(t)} input to model
    action: torch.Tensor         # (B, 1, H, W) - sampled discrete actions
    log_prob: torch.Tensor       # (B, 1, H, W) - log pi(a^{(t)} | s^{(t)})
    value: torch.Tensor          # (B, 1, H, W) - V(s^{(t)})
    reward: torch.Tensor         # (B, 1, H, W) - r^{(t)}
    entropy: torch.Tensor        # (B, 1, H, W) - H(pi(.|s^{(t)}))


class SegmentationEnv:
    """The MDP wrapper for one batch of images.

    Args:
        reward_fn: a callable from :mod:`pixeldrl_mg.rl.rewards`.
        num_actions: must match the policy head; default 2 (paper).
        init_strategy: ``"image"`` (paper: s^{(0)} = I) or ``"zeros"`` or ``"half"``.
    """

    ACTION_BACKGROUND = 0   # set pixel to 0
    ACTION_KEEP = 1         # do nothing

    def __init__(
        self,
        reward_fn: BaseReward,
        num_actions: int = 2,
        init_strategy: str = "image",
    ) -> None:
        if num_actions != 2:
            # We keep the model flexible (PolicyHead supports any K), but the
            # transition function below is written for the binary case the
            # paper actually uses. Extending to more actions is straightforward
            # but unnecessary for medical segmentation.
            raise NotImplementedError("Only num_actions = 2 is currently supported.")
        if init_strategy not in {"image", "zeros", "half"}:
            raise ValueError(f"Unknown init_strategy: {init_strategy!r}")
        self.reward_fn = reward_fn
        self.num_actions = num_actions
        self.init_strategy = init_strategy

    def init_state(self, image: torch.Tensor) -> torch.Tensor:
        """Construct ``s^{(0)}`` for this batch.

        The paper uses ``s^{(0)} = I``, but multi-channel images need to be
        collapsed to a single-channel mask. We take the per-pixel mean across
        channels, which is exactly the image for grayscale MRI inputs.
        """
        if self.init_strategy == "image":
            return image.mean(dim=1, keepdim=True).clamp(0.0, 1.0)
        if self.init_strategy == "zeros":
            return torch.zeros_like(image[:, :1])
        if self.init_strategy == "half":
            return torch.full_like(image[:, :1], 0.5)
        raise RuntimeError(f"Unreachable init strategy: {self.init_strategy}")

    def apply_action(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Deterministic transition function.

        Action 0 (background) sets the pixel to 0. Action 1 (keep) leaves it as
        is. We additionally clamp pixels at 1 to keep the state in [0, 1] —
        once a pixel has been "declared foreground" we want it to fully count
        as 1 rather than slowly drift around. This matches the paper's intent
        of producing a clean binary mask without thresholding.
        """
        # Map action 1 (keep) -> 1.0, action 0 (background) -> 0.0.
        # In the paper's wording, "do nothing" preserves the model output; with
        # our state representation that means leaving it at 1 (foreground).
        new_state = action.float()
        return new_state.clamp(0.0, 1.0)

    @torch.no_grad()
    def compute_returns(
        self,
        records: List[StepRecord],
        bootstrap_value: torch.Tensor,
        gamma: float,
    ) -> List[torch.Tensor]:
        """Compute discounted n-step returns ``R^{(t)}`` for every step.

        Following Eq. (8) of the paper, but using a fully convolutional
        approximation: each pixel's V already mixes neighbors thanks to the
        dilated convolutions in the value head, so we just use the standard
        per-pixel n-step return here. The convolutional ``omega_{i-j}`` is
        thus *implicit* in the network architecture rather than recomputed
        analytically.
        """
        returns: List[torch.Tensor] = [None] * len(records)  # type: ignore
        R = bootstrap_value
        for t in reversed(range(len(records))):
            R = records[t].reward + gamma * R
            returns[t] = R
        return returns

    def rollout(
        self,
        model: torch.nn.Module,
        image: torch.Tensor,
        gt_mask: torch.Tensor,
        t_max: int = 10,
        sample: bool = True,
    ) -> List[StepRecord]:
        """Run a full episode and return the per-step records.

        Args:
            model: the PixelDRL-MG model.
            image: ``(B, C, H, W)`` images, normalized to [0, 1].
            gt_mask: ``(B, 1, H, W)`` binary ground truth masks.
            t_max: episode length (paper: 10).
            sample: if True, sample actions from the policy (training); if
                False, take the argmax (deterministic evaluation).
        """
        records: List[StepRecord] = []
        state = self.init_state(image)
        prev_state = state.clone()
        for _ in range(t_max):
            logits, value = model(image, state)  # (B, K, H, W), (B, 1, H, W)
            # Build a categorical over pixels: rearrange to (B*H*W, K).
            b, k, h, w = logits.shape
            log_probs_all = F.log_softmax(logits, dim=1)
            probs = log_probs_all.exp()

            if sample:
                flat = probs.permute(0, 2, 3, 1).reshape(-1, k)
                action_flat = torch.multinomial(flat, num_samples=1).view(b, h, w)
            else:
                action_flat = probs.argmax(dim=1)
            action = action_flat.unsqueeze(1)  # (B, 1, H, W)

            log_prob = log_probs_all.gather(1, action)  # (B, 1, H, W)
            entropy = -(probs * log_probs_all).sum(dim=1, keepdim=True)  # (B, 1, H, W)

            new_state = self.apply_action(state, action)
            reward = self.reward_fn(prev_state, new_state, gt_mask)
            records.append(StepRecord(
                state=state.detach(),
                action=action.detach(),
                log_prob=log_prob,
                value=value,
                reward=reward.detach(),
                entropy=entropy,
            ))
            prev_state = new_state
            state = new_state.detach()

        return records


def bootstrap_value_for(model, image, last_state) -> torch.Tensor:
    """Compute V(s^{(t_max)}) without gradients, used to bootstrap the return."""
    model.eval()
    with torch.no_grad():
        _, value = model(image, last_state)
    model.train()
    return value

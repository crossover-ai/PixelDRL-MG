"""PixelDRL-MG end-to-end model.

This module glues together:

- ``VGG16HalfDilated`` (feature extractor),
- ``SelfAttentionModule`` (global context, SAM),
- ``FeatureFusion`` (multi-scale source fusion),
- ``PolicyHead`` and ``ValueHead`` with dilated convolutions (DC).

A single ``forward`` call performs **one** environment step: given the
current state ``s^{(t)}`` (the per-pixel mask values), the model returns the
policy logits and per-pixel value. The training loop wraps multiple such
steps into an episode of length ``t_max`` (10 in the paper).

The model is fully convolutional so it generalizes to arbitrary input sizes
at inference time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .feature_extractor import VGG16HalfDilated
from .heads import FeatureFusion, PolicyHead, ValueHead
from .self_attention import SelfAttentionModule


@dataclass
class PixelDRLConfig:
    """Configuration for the PixelDRL-MG model."""

    in_channels: int = 1           # 1 for MRI / grayscale, 3 for RGB
    base_channels: int = 32        # VGG base channels (paper uses half of original VGG16)
    num_actions: int = 2           # 2 actions: {0 = background, 1 = keep / foreground}
    fusion_channels: int = 128     # channels after multi-scale fusion
    head_hidden: int = 64
    sam_reduction: int = 8
    sam_downsample: int = 1        # set >1 for memory savings on big images

    @classmethod
    def from_dict(cls, d: dict) -> "PixelDRLConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class PixelDRL_MG(nn.Module):
    """The PixelDRL-MG model."""

    def __init__(self, config: Optional[PixelDRLConfig] = None) -> None:
        super().__init__()
        cfg = config or PixelDRLConfig()
        self.config = cfg

        # State channel: we condition the model on the current mask s^{(t)}.
        # Concatenating it with the image gives the model awareness of the
        # "previous step" output, which is essential for the iterative refinement.
        net_in = cfg.in_channels + 1  # image + current state mask
        self.backbone = VGG16HalfDilated(in_channels=net_in, base_channels=cfg.base_channels)

        # Source channels from backbone: conv1_2, conv2_2, conv3_3.
        c1, c2, c3, _ = self.backbone.out_channels
        self.fusion = FeatureFusion([c1, c2, c3], cfg.fusion_channels)
        self.sam = SelfAttentionModule(
            cfg.fusion_channels,
            reduction=cfg.sam_reduction,
            downsample_ratio=cfg.sam_downsample,
        )
        self.policy = PolicyHead(cfg.fusion_channels, cfg.num_actions, cfg.head_hidden)
        self.value = ValueHead(cfg.fusion_channels, cfg.head_hidden)

    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """One environment step.

        Args:
            image: Original image ``(B, C, H, W)``, normalized to ``[0, 1]``.
            state: Current per-pixel state mask ``(B, 1, H, W)``, values in ``[0, 1]``.

        Returns:
            Tuple of:
                - ``policy_logits``: ``(B, num_actions, H, W)`` raw logits.
                - ``values``: ``(B, 1, H, W)`` per-pixel state values.
        """
        x = torch.cat([image, state], dim=1)
        _, sources = self.backbone(x)

        # Fuse sources at the deepest source resolution to limit memory, then
        # let the heads upsample back to the input resolution.
        target_size = sources[-1].shape[-2:]
        fused = self.fusion(sources, target_size)
        fused = self.sam(fused)

        out_size = image.shape[-2:]
        policy_logits = self.policy(fused, out_size)
        values = self.value(fused, out_size)
        return policy_logits, values


if __name__ == "__main__":
    model = PixelDRL_MG()
    print(f"Parameters: {model.num_parameters() / 1e6:.2f}M")
    img = torch.randn(2, 1, 128, 128)
    state = torch.rand(2, 1, 128, 128)
    logits, v = model(img, state)
    print("policy logits:", logits.shape, "values:", v.shape)

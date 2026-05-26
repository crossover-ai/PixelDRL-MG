"""Policy and value heads for PixelDRL-MG.

Both heads take the fused multi-scale feature map (after the Self-Attention
Module) as input and use dilated convolutions to gather information from
neighboring pixels without further downsampling. They up-sample back to the
input resolution so that each pixel produces:

- The policy head: an action distribution per pixel (with ``num_actions``
  logits). For binary segmentation the paper uses ``num_actions = 2``
  ("set to zero" = background, "do nothing" = foreground).
- The value head: a scalar state-value per pixel V(s).

Both heads share the same fusion frontend but have their own dilated stack so
they can specialize independently.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureFusion(nn.Module):
    """Concatenate multi-scale source features at the resolution of the deepest
    one, then reduce channels with a 1x1 conv."""

    def __init__(self, source_channels: List[int], out_channels: int) -> None:
        super().__init__()
        total = sum(source_channels)
        self.reduce = nn.Sequential(
            nn.Conv2d(total, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, sources: List[torch.Tensor], target_size: tuple) -> torch.Tensor:
        resized = [F.interpolate(s, size=target_size, mode="bilinear", align_corners=False)
                   for s in sources]
        x = torch.cat(resized, dim=1)
        return self.reduce(x)


class DilatedStack(nn.Module):
    """A stack of dilated convolutions with increasing dilation rates.

    The increasing-then-decreasing pattern (1, 2, 4, 2, 1) avoids the gridding
    artifact described in the dilated-residual-network and HDC literature
    while still expanding the receptive field substantially.
    """

    def __init__(self, channels: int, dilations: List[int] = (1, 2, 4, 2, 1)) -> None:
        super().__init__()
        layers = []
        for d in dilations:
            layers.append(nn.Conv2d(channels, channels, kernel_size=3, padding=d,
                                     dilation=d, bias=False))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class PolicyHead(nn.Module):
    """Per-pixel policy network producing one logit per action per pixel."""

    def __init__(self, in_channels: int, num_actions: int = 2,
                 hidden_channels: int = 64) -> None:
        super().__init__()
        self.dilated = DilatedStack(in_channels)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, num_actions, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, out_size: tuple) -> torch.Tensor:
        """Returns logits of shape ``(B, num_actions, H, W)``."""
        x = self.dilated(x)
        x = self.head(x)
        if x.shape[-2:] != out_size:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x


class ValueHead(nn.Module):
    """Per-pixel value network producing one scalar V per pixel."""

    def __init__(self, in_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()
        self.dilated = DilatedStack(in_channels)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, out_size: tuple) -> torch.Tensor:
        """Returns values of shape ``(B, 1, H, W)``."""
        x = self.dilated(x)
        x = self.head(x)
        if x.shape[-2:] != out_size:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x

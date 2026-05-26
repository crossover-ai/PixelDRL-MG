"""VGG16 feature extractor for PixelDRL-MG.

The paper uses the first 23 layers of VGG16 (conv1-1 to conv4-3) with:
- Half the channel count of the original VGG16 (32, 64, 128, 256 instead of 64, 128, 256, 512).
- 3x3 dilated convolutions (dilation=1 is the standard convolutional setup; the paper
  uses dilation to enlarge the receptive field starting from conv layers; here we apply
  dilation > 1 in later blocks per the standard "dilated VGG" recipe).

We expose three multi-scale source layers (conv1-2, conv2-2, conv3-3) which the paper
concatenates after the Self-Attention Module to feed the policy and value heads.

Reference:
    Liu et al., "Pixel level deep reinforcement learning for accurate and robust
    medical image segmentation," Scientific Reports 15, 8213 (2025).
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(in_ch: int, out_ch: int, dilation: int = 1) -> nn.Sequential:
    """A single Conv-BN-ReLU block with optional dilation.

    Padding is set to `dilation` so the spatial dimensions are preserved for the
    standard 3x3 kernel.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class VGG16HalfDilated(nn.Module):
    """Half-channel dilated VGG16 used as the front-end feature extractor.

    The output is a feature map at 1/4 of the input resolution by default
    (after two max-pools). We additionally collect the multi-scale source
    feature maps used by the policy/value heads via skip connections.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        # Block 1 (conv1-1, conv1-2) -> output stride 1
        self.conv1_1 = _conv_block(in_channels, c1, dilation=1)
        self.conv1_2 = _conv_block(c1, c1, dilation=1)
        self.pool1 = nn.MaxPool2d(2, 2)  # /2

        # Block 2 (conv2-1, conv2-2) -> output stride 2
        self.conv2_1 = _conv_block(c1, c2, dilation=1)
        self.conv2_2 = _conv_block(c2, c2, dilation=1)
        self.pool2 = nn.MaxPool2d(2, 2)  # /4

        # Block 3 (conv3-1, conv3-2, conv3-3) -> output stride 4
        self.conv3_1 = _conv_block(c2, c3, dilation=1)
        self.conv3_2 = _conv_block(c3, c3, dilation=1)
        self.conv3_3 = _conv_block(c3, c3, dilation=1)
        # We do NOT pool here; we replace pooling with dilation in block 4 (a la dilated-VGG)
        # to preserve resolution while enlarging the receptive field.

        # Block 4 (conv4-1, conv4-2, conv4-3) with dilation=2 (no extra downsampling)
        self.conv4_1 = _conv_block(c3, c4, dilation=2)
        self.conv4_2 = _conv_block(c4, c4, dilation=2)
        self.conv4_3 = _conv_block(c4, c4, dilation=2)

        self.out_channels: List[int] = [c1, c2, c3, c4]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run the feature extractor.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Tuple of:
                - ``main``: the deepest feature map (at 1/4 the input resolution).
                - ``sources``: list of multi-scale source feature maps
                  ``[conv1_2, conv2_2, conv3_3]`` to be concatenated in the heads.
        """
        x = self.conv1_1(x)
        x = self.conv1_2(x)
        src1 = x  # full resolution
        x = self.pool1(x)

        x = self.conv2_1(x)
        x = self.conv2_2(x)
        src2 = x  # /2 resolution
        x = self.pool2(x)

        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.conv3_3(x)
        src3 = x  # /4 resolution

        x = self.conv4_1(x)
        x = self.conv4_2(x)
        x = self.conv4_3(x)
        main = x  # /4 resolution (no further downsampling, dilated)

        return main, [src1, src2, src3]


if __name__ == "__main__":
    # Quick shape sanity-check.
    net = VGG16HalfDilated(in_channels=1, base_channels=32)
    x = torch.randn(2, 1, 256, 256)
    main, srcs = net(x)
    print("main:", main.shape, "sources:", [s.shape for s in srcs])

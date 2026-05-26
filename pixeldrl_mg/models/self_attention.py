"""Self-Attention Module (SAM) for PixelDRL-MG.

This implements the global-information attention block described by Eq. (1) of the
paper:

    M_att = Softmax(W * f_att + f_att)

We follow the Non-Local Neural Networks (Wang et al., CVPR 2018) formulation
which the paper cites as inspiration. To keep memory sane on high-resolution
medical images, we expose an optional spatial downsampling factor for the
attention computation, then upsample the attention map back. Set
``downsample_ratio=1`` to recover the exact behavior.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionModule(nn.Module):
    """Lightweight non-local self-attention block.

    Args:
        in_channels: number of channels in the input feature map.
        reduction: channel reduction ratio for the query/key/value projections.
        downsample_ratio: if > 1, attention is computed on a spatially
            downsampled feature map (then upsampled back). This trades a tiny
            amount of accuracy for a quadratic reduction in memory usage,
            which is critical because the original O(HW x HW) attention
            matrix is the dominant memory cost for medical images.
    """

    def __init__(self, in_channels: int, reduction: int = 8, downsample_ratio: int = 1) -> None:
        super().__init__()
        if reduction < 1 or in_channels % reduction != 0:
            # Fall back to a safe value if the user passed an incompatible reduction.
            reduction = max(1, in_channels // 8) or 1
        self.inter_channels = max(in_channels // reduction, 1)
        self.in_channels = in_channels
        self.downsample_ratio = max(1, int(downsample_ratio))

        self.theta = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.phi = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.g = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.out_conv = nn.Conv2d(self.inter_channels, in_channels, kernel_size=1)

        # Zero-init the output projection so SAM starts as identity (the paper
        # describes a residual connection f_att + W*f_att). This is a standard
        # stabilization trick from the Non-Local paper.
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention. Returns a tensor of the same shape as ``x``."""
        b, c, h, w = x.shape

        # Optionally downsample for cheaper attention.
        if self.downsample_ratio > 1:
            x_ds = F.avg_pool2d(x, kernel_size=self.downsample_ratio)
        else:
            x_ds = x
        _, _, h_ds, w_ds = x_ds.shape

        theta = self.theta(x_ds).view(b, self.inter_channels, -1)  # (B, C', N)
        phi = self.phi(x_ds).view(b, self.inter_channels, -1)      # (B, C', N)
        g = self.g(x_ds).view(b, self.inter_channels, -1)          # (B, C', N)

        # (B, N, N) attention map. Use scaled dot-product like Transformer.
        scale = self.inter_channels ** -0.5
        attn = torch.bmm(theta.permute(0, 2, 1), phi) * scale
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(g, attn.permute(0, 2, 1))  # (B, C', N)
        out = out.view(b, self.inter_channels, h_ds, w_ds)
        out = self.out_conv(out)

        if self.downsample_ratio > 1:
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)

        # Residual connection as in the paper: f_att + W * f_att.
        return x + out


if __name__ == "__main__":
    sam = SelfAttentionModule(64, reduction=8, downsample_ratio=2)
    print(sam(torch.randn(2, 64, 64, 64)).shape)

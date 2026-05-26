"""Segmentation evaluation metrics for PixelDRL-MG.

Implements the six metrics used by the paper: DICE, PPV, Sensitivity, IoU,
Boundary IoU, and 95% Hausdorff Distance. All functions accept ``torch`` or
``numpy`` inputs; we convert internally to numpy for the distance-based
metrics because ``scipy`` is the standard implementation.

A small ``epsilon`` is used to avoid divide-by-zero, matching the paper's
``1e-4``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

EPSILON = 1e-4


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _binarize(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (x > threshold).astype(np.uint8)


def dice_score(pred: np.ndarray, gt: np.ndarray, eps: float = EPSILON) -> float:
    pred = _binarize(pred)
    gt = _binarize(gt)
    tp = float((pred & gt).sum())
    denom = float(pred.sum() + gt.sum())
    return (2.0 * tp + eps) / (denom + eps)


def positive_predictive_value(pred: np.ndarray, gt: np.ndarray, eps: float = EPSILON) -> float:
    pred = _binarize(pred)
    gt = _binarize(gt)
    tp = float((pred & gt).sum())
    fp = float((pred & ~gt.astype(bool)).sum())
    return (tp + eps) / (tp + fp + eps)


def sensitivity(pred: np.ndarray, gt: np.ndarray, eps: float = EPSILON) -> float:
    pred = _binarize(pred)
    gt = _binarize(gt)
    tp = float((pred & gt).sum())
    fn = float((~pred.astype(bool) & gt).sum())
    return (tp + eps) / (tp + fn + eps)


def iou_score(pred: np.ndarray, gt: np.ndarray, eps: float = EPSILON) -> float:
    pred = _binarize(pred)
    gt = _binarize(gt)
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    return (inter + eps) / (union + eps)


def boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02,
                  eps: float = EPSILON) -> float:
    """Boundary IoU (Cheng et al., CVPR 2021).

    A pixel is considered part of the boundary if it lies within ``d`` pixels
    of the binary mask edge, where ``d = ceil(dilation_ratio * diagonal)``.
    """
    from scipy.ndimage import binary_erosion  # type: ignore

    pred = _binarize(pred)
    gt = _binarize(gt)
    h, w = pred.shape[-2], pred.shape[-1]
    d = max(1, int(round(dilation_ratio * np.sqrt(h * h + w * w))))
    struct = np.ones((3, 3), dtype=bool)

    def _boundary(mask):
        eroded = mask.copy().astype(bool)
        for _ in range(d):
            eroded = binary_erosion(eroded, structure=struct)
        return (mask.astype(bool) & ~eroded).astype(np.uint8)

    if pred.ndim == 2:
        pb = _boundary(pred)
        gb = _boundary(gt)
    else:
        # Handle (N, H, W) by computing per-slice and accumulating.
        pb = np.stack([_boundary(p) for p in pred])
        gb = np.stack([_boundary(g) for g in gt])
    inter = float((pb & gb).sum())
    union = float((pb | gb).sum())
    return (inter + eps) / (union + eps)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95% Hausdorff distance between the binary masks' boundaries."""
    from scipy.ndimage import distance_transform_edt  # type: ignore

    pred = _binarize(pred)
    gt = _binarize(gt)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        # The conventional fallback when one mask is empty.
        h, w = pred.shape[-2], pred.shape[-1]
        return float(np.sqrt(h * h + w * w))

    # Symmetric surface distance.
    dt_to_pred = distance_transform_edt(~pred.astype(bool))
    dt_to_gt = distance_transform_edt(~gt.astype(bool))
    surface_pred = pred.astype(bool) & ~_inner(pred)
    surface_gt = gt.astype(bool) & ~_inner(gt)
    d_p_to_g = dt_to_gt[surface_pred]
    d_g_to_p = dt_to_pred[surface_gt]
    if len(d_p_to_g) == 0 and len(d_g_to_p) == 0:
        return 0.0
    all_d = np.concatenate([d_p_to_g, d_g_to_p])
    return float(np.percentile(all_d, 95))


def _inner(mask: np.ndarray) -> np.ndarray:
    """Inner pixels (mask minus its 1-pixel boundary)."""
    from scipy.ndimage import binary_erosion  # type: ignore
    return binary_erosion(mask.astype(bool), structure=np.ones((3, 3), dtype=bool))


@dataclass
class MetricAccumulator:
    """Accumulates batch-wise metrics for a whole evaluation pass."""

    dice: List[float] = field(default_factory=list)
    ppv: List[float] = field(default_factory=list)
    sen: List[float] = field(default_factory=list)
    iou: List[float] = field(default_factory=list)
    biou: List[float] = field(default_factory=list)
    hd95: List[float] = field(default_factory=list)

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """Add a batch of predictions and ground truths.

        Both tensors should be ``(B, 1, H, W)`` or ``(B, H, W)``.
        """
        pred_np = _to_numpy(pred).squeeze(1) if pred.ndim == 4 else _to_numpy(pred)
        gt_np = _to_numpy(gt).squeeze(1) if gt.ndim == 4 else _to_numpy(gt)
        for p, g in zip(pred_np, gt_np):
            self.dice.append(dice_score(p, g))
            self.ppv.append(positive_predictive_value(p, g))
            self.sen.append(sensitivity(p, g))
            self.iou.append(iou_score(p, g))
            self.biou.append(boundary_iou(p, g))
            self.hd95.append(hd95(p, g))

    def summary(self) -> Dict[str, float]:
        def mean(xs: List[float]) -> float:
            return float(np.mean(xs)) if xs else float("nan")
        return {
            "dice": mean(self.dice),
            "ppv": mean(self.ppv),
            "sen": mean(self.sen),
            "iou": mean(self.iou),
            "biou": mean(self.biou),
            "hd95": mean(self.hd95),
        }

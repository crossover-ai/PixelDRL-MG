"""Evaluator that runs the model over a dataloader and reports metrics."""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from ..rl.environment import SegmentationEnv
from .metrics import MetricAccumulator


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    env: SegmentationEnv,
    dataloader: DataLoader,
    device: torch.device,
    t_max: int = 10,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Run a full evaluation pass and return averaged metrics.

    The model is rolled out deterministically (``sample=False``, argmax) for
    ``t_max`` steps and the final mask is used to compute the metrics.
    """
    model.eval()
    accumulator = MetricAccumulator()
    autocast = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast
    for image, gt in dataloader:
        image = image.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        if use_amp and device.type == "cuda":
            with autocast(device_type="cuda", dtype=torch.float16):
                records = env.rollout(model, image, gt, t_max=t_max, sample=False)
        else:
            records = env.rollout(model, image, gt, t_max=t_max, sample=False)
        # The final state after the last action.
        final_action = records[-1].action.float()
        accumulator.update(final_action, gt)
    return accumulator.summary()

"""Training loop for PixelDRL-MG.

Features:

- Single-GPU and multi-GPU (``torch.nn.parallel.DistributedDataParallel``).
- Mixed precision (``torch.amp.autocast`` + ``GradScaler``) for throughput and
  half the memory footprint on Ampere+ GPUs.
- Gradient accumulation, so the effective batch size can be raised without
  changing ``batch_size`` (helpful because the original paper uses bs=2 due
  to GPU memory).
- Gradient clipping (standard A3C hygiene).
- Cosine and step LR schedulers.
- Periodic evaluation and best-checkpoint saving.

All knobs come from a single ``TrainerConfig`` dataclass so they're easy to
serialize and log.
"""
from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..evaluation import evaluate
from ..rl import (
    SegmentationEnv,
    bootstrap_value_for,
    build_reward,
    compute_pa3c_loss,
)
from ..utils import save_checkpoint, setup_logger


@dataclass
class TrainerConfig:
    """Training-loop hyperparameters."""

    # Episode and PA3C parameters (paper defaults).
    t_max: int = 10
    gamma: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    use_gae: bool = False
    gae_lambda: float = 0.95
    advantage_normalize: bool = False

    # Optimization.
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    max_epochs: int = 200

    # LR schedule.
    lr_scheduler: str = "step"           # "step" | "cosine" | "none"
    lr_step_every: int = 25              # epochs
    lr_step_gamma: float = 0.9
    cosine_min_lr: float = 1e-6

    # Reward.
    reward_name: str = "squared_error"
    reward_kwargs: dict = field(default_factory=dict)

    # Mixed precision.
    use_amp: bool = True

    # Distributed / IO.
    distributed: bool = False
    log_every: int = 20
    eval_every: int = 5
    save_dir: str = "./checkpoints"


class Trainer:
    """The PixelDRL-MG trainer."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        device: torch.device,
        config: TrainerConfig,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.logger = setup_logger()

        self.reward_fn = build_reward(config.reward_name, **config.reward_kwargs)
        self.env = SegmentationEnv(reward_fn=self.reward_fn)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = self._build_scheduler()
        self.scaler = self._build_scaler()
        self.best_dice = -math.inf
        self.global_step = 0
        os.makedirs(config.save_dir, exist_ok=True)

    # -------------------- helpers -------------------- #

    def _build_scheduler(self):
        if self.config.lr_scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.lr_step_every,
                gamma=self.config.lr_step_gamma,
            )
        if self.config.lr_scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.max_epochs,
                eta_min=self.config.cosine_min_lr,
            )
        return None

    def _build_scaler(self):
        if not self.config.use_amp or self.device.type != "cuda":
            return None
        try:
            return torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):  # older PyTorch
            return torch.cuda.amp.GradScaler()

    def _autocast(self):
        if self.scaler is None:
            return nullcontext()
        try:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        except (AttributeError, TypeError):  # older PyTorch
            return torch.cuda.amp.autocast()

    # -------------------- core loop -------------------- #

    def fit(self) -> None:
        cfg = self.config
        self.logger.info("Starting training: %s", asdict(cfg))
        for epoch in range(cfg.max_epochs):
            train_metrics = self.train_one_epoch(epoch)
            self.logger.info("Epoch %3d | train: %s", epoch, train_metrics)
            if self.scheduler is not None:
                self.scheduler.step()
            if self.val_loader is not None and (epoch + 1) % cfg.eval_every == 0:
                val_metrics = evaluate(
                    self.model, self.env, self.val_loader, self.device,
                    t_max=cfg.t_max, use_amp=cfg.use_amp,
                )
                self.logger.info("Epoch %3d |   val: %s", epoch, val_metrics)
                if val_metrics["dice"] > self.best_dice:
                    self.best_dice = val_metrics["dice"]
                    self._save("best.pt", epoch, val_metrics)
            self._save("last.pt", epoch, train_metrics)
        self.logger.info("Training finished. Best Dice: %.4f", self.best_dice)

    def train_one_epoch(self, epoch: int) -> dict:
        self.model.train()
        cfg = self.config
        running = {"loss": 0.0, "policy": 0.0, "value": 0.0,
                   "entropy": 0.0, "reward": 0.0}
        steps = 0
        t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)
        for batch_idx, (image, gt) in enumerate(self.train_loader):
            image = image.to(self.device, non_blocking=True)
            gt = gt.to(self.device, non_blocking=True)

            with self._autocast():
                records = self.env.rollout(self.model, image, gt, t_max=cfg.t_max,
                                            sample=True)
                bootstrap = bootstrap_value_for(self.model, image,
                                                 records[-1].action.float())
                losses = compute_pa3c_loss(
                    records, bootstrap,
                    gamma=cfg.gamma,
                    entropy_coef=cfg.entropy_coef,
                    value_coef=cfg.value_coef,
                    use_gae=cfg.use_gae,
                    gae_lambda=cfg.gae_lambda,
                    advantage_normalize=cfg.advantage_normalize,
                )
                total = losses.total / cfg.grad_accum_steps

            # Backward (with AMP if available).
            if self.scaler is not None:
                self.scaler.scale(total).backward()
            else:
                total.backward()

            do_step = ((batch_idx + 1) % cfg.grad_accum_steps == 0
                       or batch_idx + 1 == len(self.train_loader))
            if do_step:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip_norm)
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            # Accumulate metrics.
            running["loss"] += float(losses.total)
            running["policy"] += float(losses.policy)
            running["value"] += float(losses.value)
            running["entropy"] += float(losses.entropy)
            running["reward"] += float(losses.mean_reward)
            steps += 1
            self.global_step += 1

            if self.global_step % cfg.log_every == 0:
                self.logger.info(
                    "  step %6d | loss=%.4f policy=%.4f value=%.4f H=%.4f r=%.4f lr=%.1e",
                    self.global_step,
                    losses.total.item(),
                    losses.policy.item(),
                    losses.value.item(),
                    losses.entropy.item(),
                    losses.mean_reward.item(),
                    self.optimizer.param_groups[0]["lr"],
                )

        for k in running:
            running[k] /= max(1, steps)
        running["epoch_time_sec"] = time.time() - t0
        return running

    def _save(self, name: str, epoch: int, metrics: dict) -> None:
        path = os.path.join(self.config.save_dir, name)
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": (
                    self.model.module.state_dict()
                    if isinstance(self.model, nn.parallel.DistributedDataParallel)
                    else self.model.state_dict()
                ),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": (
                    self.scheduler.state_dict() if self.scheduler is not None else None
                ),
                "scaler_state": self.scaler.state_dict() if self.scaler is not None else None,
                "config": asdict(self.config),
                "metrics": metrics,
                "best_dice": self.best_dice,
            },
            path,
        )

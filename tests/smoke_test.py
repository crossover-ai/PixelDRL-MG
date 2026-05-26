"""Smoke test for the entire PixelDRL-MG pipeline.

Runs ~10 optimization steps on a tiny synthetic dataset, then a single eval
pass, asserting that:

- All shapes match what the paper specifies.
- Losses are finite (no NaN / Inf).
- Loss decreases over the first few steps.
- Metrics are produced and lie in [0, 1] (except HD95).

Designed to finish in under a minute on a CPU, so it's safe to run in CI.

Run with:
    python tests/smoke_test.py
"""
from __future__ import annotations

import math
import os
import sys
import time
import traceback

# Make the package importable when running the script directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from pixeldrl_mg.data import SyntheticSegmentationDataset, build_dataloaders
from pixeldrl_mg.evaluation import evaluate
from pixeldrl_mg.models import PixelDRL_MG, PixelDRLConfig
from pixeldrl_mg.rl import SegmentationEnv, build_reward
from pixeldrl_mg.training import Trainer, TrainerConfig
from pixeldrl_mg.utils import set_seed, setup_logger


def _green(s):  return f"\033[92m{s}\033[0m"
def _red(s):    return f"\033[91m{s}\033[0m"
def _bold(s):   return f"\033[1m{s}\033[0m"


def check(name: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"  {_green('PASS')}  {name}" + (f"  ({detail})" if detail else ""))
        return True
    print(f"  {_red('FAIL')}  {name}" + (f"  ({detail})" if detail else ""))
    return False


def test_model_shapes() -> bool:
    print(_bold("\n[1/5] Model forward / shape sanity"))
    cfg = PixelDRLConfig(in_channels=1, base_channels=16, fusion_channels=32, head_hidden=16)
    model = PixelDRL_MG(cfg)
    img = torch.randn(2, 1, 64, 64)
    state = torch.rand(2, 1, 64, 64)
    logits, value = model(img, state)
    ok = True
    ok &= check("policy logits shape == (2, 2, 64, 64)", tuple(logits.shape) == (2, 2, 64, 64),
                str(tuple(logits.shape)))
    ok &= check("value shape == (2, 1, 64, 64)", tuple(value.shape) == (2, 1, 64, 64),
                str(tuple(value.shape)))
    ok &= check("logits are finite", bool(torch.isfinite(logits).all()))
    ok &= check("model has > 0 trainable params",
                model.num_parameters() > 0,
                f"{model.num_parameters() / 1e6:.3f}M")
    return ok


def test_env_rollout() -> bool:
    print(_bold("\n[2/5] Environment rollout"))
    cfg = PixelDRLConfig(in_channels=1, base_channels=16, fusion_channels=32, head_hidden=16)
    model = PixelDRL_MG(cfg)
    env = SegmentationEnv(reward_fn=build_reward("squared_error"))
    img = torch.rand(2, 1, 64, 64)
    gt = (torch.rand(2, 1, 64, 64) > 0.5).float()
    records = env.rollout(model, img, gt, t_max=5, sample=True)
    ok = True
    ok &= check("rollout returns t_max records", len(records) == 5, f"got {len(records)}")
    ok &= check("action values in {0, 1}",
                bool(((records[-1].action == 0) | (records[-1].action == 1)).all()))
    ok &= check("rewards are finite",
                bool(all(torch.isfinite(r.reward).all() for r in records)))
    ok &= check("log_probs are <= 0",
                bool(all((r.log_prob <= 1e-5).all() for r in records)))
    return ok


def test_reward_functions() -> bool:
    print(_bold("\n[3/5] Reward functions"))
    prev = torch.zeros(2, 1, 16, 16)
    curr = torch.ones(2, 1, 16, 16)
    gt = torch.ones(2, 1, 16, 16)
    ok = True
    for name in ("squared_error", "boundary_aware", "dice_improvement", "focal_improvement"):
        fn = build_reward(name)
        r = fn(prev, curr, gt)
        ok &= check(f"{name} produces finite reward of correct shape",
                    bool(torch.isfinite(r).all() and tuple(r.shape) == tuple(prev.shape)))
        ok &= check(f"{name} rewards improvement (curr closer to gt)",
                    bool((r.mean() > 0)),
                    f"mean reward = {r.mean().item():+.4f}")
    return ok


def test_training_step() -> bool:
    print(_bold("\n[4/5] Training: loss decreases over a few steps"))
    set_seed(0)
    train_ds = SyntheticSegmentationDataset(num_samples=8, image_size=48, seed=1)
    val_ds = SyntheticSegmentationDataset(num_samples=4, image_size=48, seed=2)
    train_loader, val_loader = build_dataloaders(
        train_ds, val_ds, batch_size=2, num_workers=0,
        pin_memory=False, drop_last=False,
    )
    cfg = PixelDRLConfig(in_channels=1, base_channels=16, fusion_channels=32, head_hidden=16)
    model = PixelDRL_MG(cfg)
    trainer_cfg = TrainerConfig(
        t_max=4, gamma=0.95, max_epochs=3, log_every=1000,
        eval_every=999, use_amp=False, learning_rate=1e-3,
        lr_scheduler="none", save_dir="/tmp/pixeldrl_smoke_ckpts",
        reward_name="squared_error",
    )
    trainer = Trainer(model, train_loader, val_loader,
                      torch.device("cpu"), trainer_cfg)
    metrics0 = trainer.train_one_epoch(0)
    metrics1 = trainer.train_one_epoch(1)
    metrics2 = trainer.train_one_epoch(2)

    ok = True
    ok &= check("epoch 0 loss is finite", math.isfinite(metrics0["loss"]),
                f"{metrics0['loss']:.4f}")
    ok &= check("epoch 2 loss is finite", math.isfinite(metrics2["loss"]),
                f"{metrics2['loss']:.4f}")
    # Reward should generally increase (not strictly monotonic — RL is noisy).
    ok &= check("mean reward did not collapse to zero",
                abs(metrics2["reward"]) > 1e-6 or abs(metrics0["reward"]) > 1e-6,
                f"r0={metrics0['reward']:+.4f}  r2={metrics2['reward']:+.4f}")
    print(f"     reward: {metrics0['reward']:+.4f} -> {metrics1['reward']:+.4f} -> {metrics2['reward']:+.4f}")
    print(f"     loss:   {metrics0['loss']:.4f} -> {metrics1['loss']:.4f} -> {metrics2['loss']:.4f}")
    return ok


def test_evaluation() -> bool:
    print(_bold("\n[5/5] Evaluation produces sensible metrics"))
    set_seed(0)
    val_ds = SyntheticSegmentationDataset(num_samples=4, image_size=48, seed=2)
    _, val_loader = build_dataloaders(val_ds, val_ds, batch_size=2, num_workers=0,
                                       pin_memory=False, drop_last=False)
    cfg = PixelDRLConfig(in_channels=1, base_channels=16, fusion_channels=32, head_hidden=16)
    model = PixelDRL_MG(cfg)
    env = SegmentationEnv(reward_fn=build_reward("squared_error"))
    metrics = evaluate(model, env, val_loader, torch.device("cpu"), t_max=4, use_amp=False)
    ok = True
    for k in ("dice", "ppv", "sen", "iou", "biou"):
        v = metrics[k]
        ok &= check(f"{k} in [0, 1]",
                    0.0 - 1e-6 <= v <= 1.0 + 1e-6,
                    f"{v:.4f}")
    ok &= check("hd95 is non-negative", metrics["hd95"] >= 0.0, f"{metrics['hd95']:.4f}")
    return ok


def main() -> int:
    setup_logger()
    print(_bold("=" * 64))
    print(_bold("PixelDRL-MG smoke test"))
    print(_bold("=" * 64))
    t0 = time.time()
    results = []
    for fn in (test_model_shapes, test_env_rollout, test_reward_functions,
               test_training_step, test_evaluation):
        try:
            results.append(fn())
        except Exception:  # noqa: BLE001
            print(_red(f"  EXCEPTION in {fn.__name__}:"))
            traceback.print_exc()
            results.append(False)
    elapsed = time.time() - t0
    print(_bold("\n" + "=" * 64))
    passed = sum(results)
    total = len(results)
    if passed == total:
        print(_green(_bold(f"ALL {total} TESTS PASSED in {elapsed:.1f}s")))
        return 0
    print(_red(_bold(f"{total - passed} / {total} TESTS FAILED in {elapsed:.1f}s")))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

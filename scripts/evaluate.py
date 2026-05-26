"""Evaluate a trained PixelDRL-MG checkpoint.

Usage:
    python scripts/evaluate.py --config configs/cardiac.yaml \
        --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from pixeldrl_mg.data import (
    MedicalSegmentation2DDataset,
    SyntheticSegmentationDataset,
    TrainTransformConfig,
    build_dataloaders,
)
from pixeldrl_mg.evaluation import evaluate
from pixeldrl_mg.models import PixelDRL_MG, PixelDRLConfig
from pixeldrl_mg.rl import SegmentationEnv, build_reward
from pixeldrl_mg.utils import auto_device, load_checkpoint, load_yaml_config, setup_logger


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_yaml_config(args.config)
    logger = setup_logger()
    device = auto_device()

    data_cfg = config.get("data", {})
    if args.synthetic or data_cfg.get("synthetic", False):
        val_ds = SyntheticSegmentationDataset(num_samples=data_cfg.get("num_val", 8),
                                                image_size=data_cfg.get("image_size", 64))
    else:
        tcfg = TrainTransformConfig(image_size=data_cfg.get("image_size", 256))
        val_ds = MedicalSegmentation2DDataset(
            root=data_cfg.get("test_root", data_cfg.get("val_root")),
            training=False,
            transform_cfg=tcfg,
            cache_in_memory=data_cfg.get("cache_in_memory", True),
        )
    _, loader = build_dataloaders(val_ds, val_ds,
                                   batch_size=data_cfg.get("batch_size", 2),
                                   num_workers=data_cfg.get("num_workers", 2))

    model_cfg = PixelDRLConfig.from_dict(config.get("model", {}))
    model = PixelDRL_MG(model_cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    reward_fn = build_reward(config.get("trainer", {}).get("reward_name", "squared_error"))
    env = SegmentationEnv(reward_fn=reward_fn)

    metrics = evaluate(model, env, loader, device,
                        t_max=config.get("trainer", {}).get("t_max", 10),
                        use_amp=False)
    logger.info("Evaluation metrics: %s", metrics)
    print(metrics)


if __name__ == "__main__":
    main()

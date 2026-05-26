"""Entry-point script to train PixelDRL-MG.

Usage:
    python scripts/train.py --config configs/cardiac.yaml

Or override any field on the CLI:
    python scripts/train.py --config configs/cardiac.yaml \
        --override learning_rate=5e-4 reward_name=boundary_aware
"""
from __future__ import annotations

import argparse
import os
import sys

# Make the package importable when running the script directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pixeldrl_mg.data import (
    MedicalSegmentation2DDataset,
    SyntheticSegmentationDataset,
    TrainTransformConfig,
    build_dataloaders,
)
from pixeldrl_mg.models import PixelDRL_MG, PixelDRLConfig
from pixeldrl_mg.training import Trainer, TrainerConfig
from pixeldrl_mg.utils import auto_device, load_yaml_config, set_seed, setup_logger


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PixelDRL-MG.")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML or JSON config file.")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config fields as key=value pairs.")
    parser.add_argument("--synthetic", action="store_true",
                        help="Skip data loading and use synthetic data (for testing).")
    return parser.parse_args()


def _apply_overrides(config: dict, overrides):
    for kv in overrides:
        if "=" not in kv:
            continue
        key, value = kv.split("=", 1)
        # Best-effort type cast.
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                continue
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            value = value.lower() == "true"
        # Walk dotted keys.
        target = config
        parts = key.split(".")
        for p in parts[:-1]:
            target = target.setdefault(p, {})
        target[parts[-1]] = value
    return config


def main() -> None:
    args = _parse_args()
    config = load_yaml_config(args.config)
    config = _apply_overrides(config, args.override)

    set_seed(config.get("seed", 0))
    logger = setup_logger()
    device = auto_device()
    logger.info("Using device: %s", device)

    # Datasets.
    data_cfg = config.get("data", {})
    if args.synthetic or data_cfg.get("synthetic", False):
        logger.info("Using synthetic dataset.")
        train_ds = SyntheticSegmentationDataset(num_samples=data_cfg.get("num_train", 32),
                                                 image_size=data_cfg.get("image_size", 64))
        val_ds = SyntheticSegmentationDataset(num_samples=data_cfg.get("num_val", 8),
                                                image_size=data_cfg.get("image_size", 64))
    else:
        tcfg = TrainTransformConfig(
            image_size=data_cfg.get("image_size", 256),
            random_flip_h=data_cfg.get("random_flip_h", True),
            random_flip_v=data_cfg.get("random_flip_v", False),
            random_rotate_90=data_cfg.get("random_rotate_90", True),
            intensity_jitter=data_cfg.get("intensity_jitter", 0.1),
        )
        train_ds = MedicalSegmentation2DDataset(
            root=data_cfg["train_root"],
            training=True,
            transform_cfg=tcfg,
            cache_in_memory=data_cfg.get("cache_in_memory", True),
            limit=data_cfg.get("train_limit"),
        )
        val_ds = MedicalSegmentation2DDataset(
            root=data_cfg["val_root"],
            training=False,
            transform_cfg=tcfg,
            cache_in_memory=data_cfg.get("cache_in_memory", True),
            limit=data_cfg.get("val_limit"),
        )
    train_loader, val_loader = build_dataloaders(
        train_ds, val_ds,
        batch_size=data_cfg.get("batch_size", 2),
        num_workers=data_cfg.get("num_workers", 4),
    )

    # Model.
    model_cfg = PixelDRLConfig.from_dict(config.get("model", {}))
    model = PixelDRL_MG(model_cfg).to(device)
    logger.info("Model parameters: %.2fM", model.num_parameters() / 1e6)

    # Trainer.
    train_cfg_dict = config.get("trainer", {})
    valid = {k: v for k, v in train_cfg_dict.items() if k in TrainerConfig.__dataclass_fields__}
    trainer_cfg = TrainerConfig(**valid)
    trainer = Trainer(model, train_loader, val_loader, device, trainer_cfg)
    trainer.fit()


if __name__ == "__main__":
    main()

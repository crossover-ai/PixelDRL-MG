"""Small utilities used across the project."""
from __future__ import annotations

import logging
import os
import random
from typing import Any, Dict

import numpy as np
import torch


def setup_logger(name: str = "pixeldrl_mg", level: int = logging.INFO) -> logging.Logger:
    """Configure a simple stderr logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(handler)
    return logger


def set_seed(seed: int) -> None:
    """Make all random sources deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_yaml_config(path: str) -> Dict[str, Any]:
    """Tiny YAML reader. Falls back to JSON if PyYAML is unavailable."""
    if path.endswith(".json"):
        import json
        with open(path, "r") as fh:
            return json.load(fh)
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to read .yaml configs; install pyyaml.") from exc
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, map_location=None) -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)

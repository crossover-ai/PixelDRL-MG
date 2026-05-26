"""Datasets for PixelDRL-MG.

This module provides:

- :class:`MedicalSegmentation2DDataset`: a general 2D dataset that loads
  image/mask pairs from disk. It supports the file layout::

      <root>/
          images/   *.png, *.jpg, *.npy, *.nii, *.nii.gz
          masks/    *.png, *.jpg, *.npy, *.nii, *.nii.gz  (same basename)

  This works for the Cardiac (MSD Task02) and Brain (LGG) datasets used in the
  paper after the simple preprocessing the paper describes:

    "the Cardiac dataset's 3D images are converted into 2D images by taking
     transverse sections in a slice-by-slice manner ... negative samples
     ... are removed from both datasets."

- :class:`SyntheticSegmentationDataset`: in-memory random data for unit
  tests and the smoke test, so the rest of the pipeline can be verified
  without external data.

- :func:`build_dataloaders`: convenience function that wires up
  ``DataLoader`` with sensible defaults for large-scale training (pinned
  memory, persistent workers, prefetching).
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}
VOLUME_EXTS = {".nii", ".nii.gz"}


def _list_pairs(root: str) -> List[Tuple[str, str]]:
    """List ``(image_path, mask_path)`` pairs by matching basenames."""
    image_dir = os.path.join(root, "images")
    mask_dir = os.path.join(root, "masks")
    if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
        raise FileNotFoundError(
            f"Expected sub-directories 'images/' and 'masks/' under {root}"
        )
    pairs: List[Tuple[str, str]] = []
    masks = {os.path.splitext(f)[0]: f for f in os.listdir(mask_dir)
             if os.path.splitext(f)[1].lower() in IMAGE_EXTS}
    for img_name in sorted(os.listdir(image_dir)):
        stem, ext = os.path.splitext(img_name)
        if ext.lower() not in IMAGE_EXTS:
            continue
        if stem in masks:
            pairs.append((os.path.join(image_dir, img_name),
                          os.path.join(mask_dir, masks[stem])))
    if not pairs:
        raise RuntimeError(f"No image/mask pairs found under {root}")
    return pairs


def _load_image(path: str) -> np.ndarray:
    """Load an image as a float32 numpy array in ``[0, 1]``.

    Lazy-imports PIL / nibabel only when needed so the package doesn't pull
    them in for tests that use the synthetic dataset.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path).astype(np.float32)
    elif ext in VOLUME_EXTS:
        import nibabel as nib  # type: ignore
        arr = np.asarray(nib.load(path).get_fdata()).astype(np.float32)
    else:
        from PIL import Image  # type: ignore
        arr = np.asarray(Image.open(path)).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]            # (H, W) -> (1, H, W)
    elif arr.ndim == 3 and arr.shape[-1] in {1, 3, 4}:
        arr = arr.transpose(2, 0, 1)     # (H, W, C) -> (C, H, W)
    # Normalize per-image: min-max to [0, 1].
    mn, mx = arr.min(), arr.max()
    if mx > mn:
        arr = (arr - mn) / (mx - mn)
    return arr.astype(np.float32)


def _load_mask(path: str) -> np.ndarray:
    """Load a binary mask as a float32 numpy array of 0s and 1s."""
    arr = _load_image(path)
    # If multi-channel, take the max across channels.
    if arr.shape[0] > 1:
        arr = arr.max(axis=0, keepdims=True)
    return (arr > 0.5).astype(np.float32)


@dataclass
class TrainTransformConfig:
    """Simple augmentation configuration."""

    image_size: int = 256                # final spatial size (H == W)
    random_flip_h: bool = True
    random_flip_v: bool = False
    random_rotate_90: bool = True
    intensity_jitter: float = 0.1        # brightness/contrast jitter strength


def _resize(arr: np.ndarray, size: int, is_mask: bool) -> np.ndarray:
    """Nearest-neighbor resize for masks, bilinear for images (via torch)."""
    t = torch.from_numpy(arr)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    mode = "nearest" if is_mask else "bilinear"
    align = None if is_mask else False
    t = torch.nn.functional.interpolate(t, size=(size, size), mode=mode,
                                         align_corners=align)
    return t.squeeze(0).numpy()


class _Augment:
    """Tiny set of augmentations applied jointly to image and mask."""

    def __init__(self, cfg: TrainTransformConfig, training: bool) -> None:
        self.cfg = cfg
        self.training = training

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if image.shape[-1] != self.cfg.image_size or image.shape[-2] != self.cfg.image_size:
            image = _resize(image, self.cfg.image_size, is_mask=False)
            mask = _resize(mask, self.cfg.image_size, is_mask=True)
        if not self.training:
            return image, mask
        if self.cfg.random_flip_h and random.random() < 0.5:
            image = image[..., ::-1].copy()
            mask = mask[..., ::-1].copy()
        if self.cfg.random_flip_v and random.random() < 0.5:
            image = image[..., ::-1, :].copy()
            mask = mask[..., ::-1, :].copy()
        if self.cfg.random_rotate_90:
            k = random.randint(0, 3)
            if k:
                image = np.rot90(image, k=k, axes=(-2, -1)).copy()
                mask = np.rot90(mask, k=k, axes=(-2, -1)).copy()
        if self.cfg.intensity_jitter > 0:
            scale = 1.0 + random.uniform(-self.cfg.intensity_jitter, self.cfg.intensity_jitter)
            bias = random.uniform(-self.cfg.intensity_jitter, self.cfg.intensity_jitter)
            image = np.clip(image * scale + bias, 0.0, 1.0).astype(np.float32)
        return image, mask


class MedicalSegmentation2DDataset(Dataset):
    """General 2D medical image segmentation dataset.

    Args:
        root: directory containing ``images/`` and ``masks/`` sub-folders.
        training: if True, apply random augmentations.
        transform_cfg: see :class:`TrainTransformConfig`.
        cache_in_memory: if True, load the whole dataset into memory once.
            Recommended for the Cardiac/Brain datasets in the paper (~1k slices)
            because it gives a massive throughput boost. Disable for big
            datasets that don't fit in RAM.
        limit: optional truncation, useful for the 50-shot / 100-shot
            experiments in the paper.
    """

    def __init__(
        self,
        root: str,
        training: bool = True,
        transform_cfg: Optional[TrainTransformConfig] = None,
        cache_in_memory: bool = True,
        limit: Optional[int] = None,
    ) -> None:
        self.pairs = _list_pairs(root)
        if limit is not None:
            self.pairs = self.pairs[:limit]
        self.training = training
        self.transform_cfg = transform_cfg or TrainTransformConfig()
        self.augment = _Augment(self.transform_cfg, training=training)
        self.cache_in_memory = cache_in_memory
        self._cache: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if cache_in_memory:
            self._cache = [(_load_image(ip), _load_mask(mp)) for ip, mp in self.pairs]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cache is not None:
            image, mask = self._cache[idx]
            image, mask = image.copy(), mask.copy()
        else:
            ip, mp = self.pairs[idx]
            image = _load_image(ip)
            mask = _load_mask(mp)
        image, mask = self.augment(image, mask)
        return torch.from_numpy(image).float(), torch.from_numpy(mask).float()


class SyntheticSegmentationDataset(Dataset):
    """Tiny synthetic dataset for unit and smoke tests.

    Generates simple geometric shapes (circles) with controllable noise so the
    rest of the pipeline can be verified without any data files.
    """

    def __init__(
        self,
        num_samples: int = 64,
        image_size: int = 64,
        in_channels: int = 1,
        seed: int = 0,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.in_channels = in_channels
        self.rng = np.random.default_rng(seed)
        self._samples = [self._make_sample(i) for i in range(num_samples)]

    def _make_sample(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        h = w = self.image_size
        yy, xx = np.mgrid[0:h, 0:w]
        # Place 1 or 2 circles at random.
        mask = np.zeros((h, w), dtype=np.float32)
        n_circles = self.rng.integers(1, 3)
        for _ in range(n_circles):
            cy = self.rng.integers(h // 4, 3 * h // 4)
            cx = self.rng.integers(w // 4, 3 * w // 4)
            r = self.rng.integers(h // 10, h // 4)
            mask = np.maximum(mask, ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.float32))
        # Image = mask + Gaussian noise.
        image = mask + 0.2 * self.rng.standard_normal((h, w)).astype(np.float32)
        image = np.clip(image, 0.0, 1.0)
        image = np.stack([image] * self.in_channels, axis=0)
        mask = mask[None, :, :]
        return image, mask

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, mask = self._samples[idx]
        return torch.from_numpy(image).float(), torch.from_numpy(mask).float()


def build_dataloaders(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset],
    batch_size: int = 2,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    distributed: bool = False,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build ``DataLoader``s with sensible defaults for large-scale training."""
    sampler_train = None
    sampler_val = None
    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        sampler_train = DistributedSampler(train_dataset, shuffle=True)
        if val_dataset is not None:
            sampler_val = DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler_train is None),
        sampler=sampler_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=sampler_val,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=num_workers > 0,
            prefetch_factor=4 if num_workers > 0 else None,
        )
    return train_loader, val_loader

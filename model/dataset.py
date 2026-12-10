"""Dataset and DataLoader construction for the crop classification task.

Expected directory layout::

    data/
      train/<class_name>/*.jpg
      val/<class_name>/*.jpg
      test/<class_name>/*.jpg

Only the training split is augmented; validation and test splits use a
deterministic resize + normalization pipeline so that metrics are stable.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:  # package import (python -m model.train)
    from .config import CLASS_NAMES, DATA_DIR, IMAGE_SIZE, MEAN, STD
except ImportError:  # direct script execution
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.config import CLASS_NAMES, DATA_DIR, IMAGE_SIZE, MEAN, STD


def build_transforms(
    train: bool,
    img_size: int = IMAGE_SIZE,
    augment: bool = True,
) -> transforms.Compose:
    """Return the preprocessing pipeline for a given split.

    Args:
        train: whether this pipeline is used for training.
        img_size: square input size fed to the network.
        augment: enable random augmentation (only meaningful for train).
    """
    normalize = transforms.Normalize(MEAN, STD)

    if train and augment:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    img_size, scale=(0.70, 1.0), ratio=(0.8, 1.25)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05
                ),
                transforms.ToTensor(),
                normalize,
                transforms.RandomErasing(
                    p=0.10, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random"
                ),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _align_class_order(dataset: datasets.ImageFolder) -> datasets.ImageFolder:
    """Remap ImageFolder's alphabetical targets to the H1 frozen class order."""
    old_classes = list(dataset.classes)
    if old_classes == CLASS_NAMES:
        return dataset
    if set(old_classes) != set(CLASS_NAMES):
        raise ValueError(
            "class folders do not match knowledge/label_map.json:\n"
            f"  found:    {old_classes}\n"
            f"  expected: {CLASS_NAMES}"
        )

    old_to_new = {name: CLASS_NAMES.index(name) for name in old_classes}
    dataset.samples = [(path, old_to_new[old_classes[idx]]) for path, idx in dataset.samples]
    dataset.targets = [old_to_new[old_classes[idx]] for idx in dataset.targets]
    dataset.classes = list(CLASS_NAMES)
    dataset.class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    return dataset


def build_dataset(
    split: str,
    data_dir: str | Path = DATA_DIR,
    img_size: int = IMAGE_SIZE,
    augment: bool = True,
) -> datasets.ImageFolder:
    """Build an ``ImageFolder`` for ``train`` / ``val`` / ``test``."""
    split = split.lower()
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split!r}")

    root = Path(data_dir) / split
    if not root.is_dir():
        raise FileNotFoundError(f"split directory not found: {root}")

    dataset = datasets.ImageFolder(
        root=root,
        transform=build_transforms(
            train=(split == "train"), img_size=img_size, augment=augment
        ),
    )
    return _align_class_order(dataset)


def build_dataloaders(
    data_dir: str | Path = DATA_DIR,
    batch_size: int = 32,
    img_size: int = IMAGE_SIZE,
    augment: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return ``(train_loader, val_loader, test_loader)``."""
    train_ds = build_dataset("train", data_dir, img_size, augment=augment)
    val_ds = build_dataset("val", data_dir, img_size, augment=False)
    test_ds = build_dataset("test", data_dir, img_size, augment=False)

    pin_memory = torch.cuda.is_available()
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader

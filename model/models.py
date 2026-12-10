"""Model definitions for the three comparison experiments.

Experiment 1 -- BaselineCNN:
    The 3-layer convolutional network from the Chapter 10 example
    (32 -> 64 -> 128 channels, ReLU + MaxPool, Dropout), no BatchNorm and no
    data augmentation.  Establishes the performance floor.

Experiment 2 -- ImprovedCNN:
    Identical 3-layer topology, but each convolution is followed by
    BatchNorm, and training adds augmentation, label smoothing and a cosine
    learning-rate schedule.  Isolates the gain of normalization/augmentation
    from architectural capacity.

Experiment 3 -- MobileNetV2 (transfer learning):
    ImageNet-pretrained MobileNetV2 with a new 15-way classifier head,
    fine-tuned end-to-end.  Lightweight depthwise-separable convolutions give
    the best accuracy/latency trade-off for the final deployed system.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import Dict, Tuple

import torch
import torch.nn as nn

try:
    from .config import NUM_CLASSES
except ImportError:  # direct script execution
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.config import NUM_CLASSES


class BaselineCNN(nn.Module):
    """Three-block VGG-style CNN (32/64/128) without BatchNorm."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.30):
        super().__init__()

        def block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ImprovedCNN(nn.Module):
    """Same 32/64/128 topology as BaselineCNN, with Conv-BN-ReLU blocks."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.30):
        super().__init__()

        def block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_mobilenet_v2(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """ImageNet-pretrained MobileNetV2 with a fresh classification head."""
    from torchvision import models

    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = models.mobilenet_v2(weights=weights)
    except Exception as exc:  # offline fallback
        print(f"[warn] could not load pretrained weights ({exc}); using random init")
        model = models.mobilenet_v2(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


MODEL_ZOO = {
    "baseline": BaselineCNN,
    "improved": ImprovedCNN,
    "mobilenet_v2": build_mobilenet_v2,
}


def build_model(
    name: str,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.30,
    pretrained: bool = True,
) -> Tuple[nn.Module, str]:
    """Instantiate a model by name and return ``(model, description)``."""
    name = name.lower()
    if name == "baseline":
        return BaselineCNN(num_classes, dropout), "baseline CNN (no BN)"
    if name == "improved":
        return ImprovedCNN(num_classes, dropout), "improved CNN (+BN, +aug)"
    if name in {"mobilenet_v2", "mobilenetv2", "mobilenet"}:
        return (
            build_mobilenet_v2(num_classes, pretrained=pretrained),
            "MobileNetV2 transfer learning",
        )
    raise ValueError(f"unknown model: {name!r}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total_parameters, trainable_parameters)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_summary(model: nn.Module, input_size=(1, 3, 224, 224)) -> str:
    """Human-readable layer table and parameter count."""
    lines = [f"{'Layer (type)':<42}{'Output Shape':<22}{'Param #':>12}"]
    lines.append("-" * 76)
    total = 0
    for name, module in model.named_modules():
        if not list(module.children()):  # leaf modules only
            params = sum(p.numel() for p in module.parameters(recurse=False))
            total += params
            lines.append(f"{name:<42}{'':<22}{params:>12,}")
    lines.append("-" * 76)
    lines.append(f"Total parameters: {total:,}")
    lines.append(f"Model size (float32): {total * 4 / 1024**2:.2f} MB")
    try:
        with torch.no_grad():
            dummy = torch.zeros(*input_size)
            out = model(dummy)
        lines.append(f"Output shape: {tuple(out.shape)}")
    except Exception as exc:  # pragma: no cover
        lines.append(f"(output shape check failed: {exc})")
    return "\n".join(lines)


def model_info(model: nn.Module) -> Dict[str, int]:
    total, trainable = count_parameters(model)
    return {"total_params": total, "trainable_params": trainable}

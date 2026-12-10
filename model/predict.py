"""Single-image inference API handed over to Member C (node H3).

Contract (frozen at H1)::

    predict(image_path: str) -> dict with keys
        top1_key, top1_cn, confidence, is_confident, top3, inference_time_ms

The model is loaded lazily and cached, so importing this module is cheap for
the Streamlit app.  All preprocessing (RGB conversion, resize, ImageNet
normalization) lives here and is identical to the validation pipeline used
during training.

CLI smoke test::

    python -m model.predict ../data/test/corn/xxx.jpg
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .config import CHECKPOINT_DIR, CN_NAMES, CONFIDENCE_THRESHOLD, IMAGE_SIZE, MEAN, STD
    from .dataset import build_transforms
    from .models import build_model
except ImportError:  # direct script execution
    from model.config import CHECKPOINT_DIR, CN_NAMES, CONFIDENCE_THRESHOLD, IMAGE_SIZE, MEAN, STD
    from model.dataset import build_transforms
    from model.models import build_model

_DEFAULT_CHECKPOINT = CHECKPOINT_DIR
_MODEL_CACHE: Dict[str, dict] = {}


def _load_bundle(checkpoint_path: Optional[str | Path] = None) -> dict:
    """Load (and cache) the model bundle from a checkpoint."""
    path = Path(checkpoint_path) if checkpoint_path else _DEFAULT_CHECKPOINT
    cache_key = str(path.resolve())
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if not path.is_file():
        raise FileNotFoundError(
            f"model checkpoint not found: {path}. "
            "Train a model first (python -m model.train ...) or pass checkpoint_path."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)

    model, _ = build_model(
        ckpt["model_name"],
        num_classes=len(ckpt["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    torch.set_num_threads(min(4, os.cpu_count() or 1))

    img_size = int(ckpt.get("img_size", IMAGE_SIZE))
    transform = build_transforms(train=False, img_size=img_size, augment=False)
    class_names = list(ckpt["class_names"])
    cn_names = dict(ckpt.get("cn_names", CN_NAMES))

    bundle = {
        "model": model,
        "device": device,
        "transform": transform,
        "class_names": class_names,
        "cn_names": cn_names,
        "img_size": img_size,
        "checkpoint_path": str(path.resolve()),
        "model_name": ckpt["model_name"],
        "val_acc": float(ckpt.get("val_acc", float("nan"))),
    }
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def predict(
    image_path: str,
    checkpoint_path: Optional[str | Path] = None,
    *,
    top_k: int = 3,
) -> dict:
    """Classify one crop image and return the frozen H3 response dictionary.

    Args:
        image_path: path to a JPEG/PNG image (any size, any common mode).
        checkpoint_path: optional override for the ``.pt`` checkpoint; defaults
            to ``crop_ai_project/model/best_model.pth``.
        top_k: number of ranked predictions to return (default 3).

    Returns:
        {
          "top1_key": str, "top1_cn": str, "confidence": float,
          "is_confident": bool,
          "top3": [{"key", "cn_name", "prob"}, ...],
          "inference_time_ms": float
        }
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")

    # Load (or fetch from cache) before timing so that the first call does not
    # report the multi-second weight-loading cost as inference time.
    bundle = _load_bundle(checkpoint_path)
    start = time.perf_counter()
    image = Image.open(path).convert("RGB")
    tensor = bundle["transform"](image).unsqueeze(0).to(bundle["device"])

    with torch.inference_mode():
        logits = bundle["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu()

    k = max(1, min(top_k, len(bundle["class_names"])))
    top_probs, top_idx = torch.topk(probs, k=k)
    top_probs = top_probs.tolist()
    top_idx = top_idx.tolist()

    top3 = [
        {
            "key": bundle["class_names"][idx],
            "cn_name": bundle["cn_names"].get(
                bundle["class_names"][idx], bundle["class_names"][idx]
            ),
            "prob": round(float(prob), 6),
        }
        for idx, prob in zip(top_idx, top_probs)
    ]

    confidence = float(top_probs[0])
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return {
        "top1_key": top3[0]["key"],
        "top1_cn": top3[0]["cn_name"],
        "confidence": confidence,
        "is_confident": confidence >= CONFIDENCE_THRESHOLD,
        "top3": top3,
        "inference_time_ms": round(elapsed_ms, 2),
    }


def get_model_info(checkpoint_path: Optional[str | Path] = None) -> dict:
    """Metadata useful for the UI footer / debugging."""
    bundle = _load_bundle(checkpoint_path)
    return {
        "model_name": bundle["model_name"],
        "checkpoint_path": bundle["checkpoint_path"],
        "img_size": bundle["img_size"],
        "num_classes": len(bundle["class_names"]),
        "class_names": bundle["class_names"],
        "val_acc": bundle["val_acc"],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run inference on one or more images")
    parser.add_argument("images", nargs="+", help="image path(s)")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    for image_path in args.images:
        result = predict(image_path, checkpoint_path=args.checkpoint)
        print(json.dumps(result, ensure_ascii=False, indent=2))

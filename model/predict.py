"""
成员 B / 端到端联调推理封装 (严格遵循 H3 接口契约 5.3)
加载 model/best_model.pth (MobileNetV2, 15 类农作物)，对外暴露无状态函数 predict(image_path)。
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Union

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 默认权重路径：优先查找 model/best_model.pth，其次查找项目根目录 best_model.pth
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
DEFAULT_MODEL_PATH = _THIS_DIR / "best_model.pth"
if not DEFAULT_MODEL_PATH.exists() and (_PROJECT_ROOT / "best_model.pth").exists():
    DEFAULT_MODEL_PATH = _PROJECT_ROOT / "best_model.pth"

CONFIDENCE_THRESHOLD = 0.50

_CACHE: Dict[str, Any] = {}


def _resolve_model_path(model_path: Union[str, Path, None] = None) -> Path:
    if model_path is not None:
        return Path(model_path)
    env_path = os.environ.get("CROP_MODEL_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_MODEL_PATH


def _load_bundle(model_path: Union[str, Path, None] = None) -> Dict[str, Any]:
    path = _resolve_model_path(model_path)
    key = str(path.resolve())
    if key in _CACHE:
        return _CACHE[key]

    if not path.exists():
        raise FileNotFoundError(
            f"未找到模型权重文件：{path}。请将成员 B 交付的 best_model.pth 放入 model/ 目录。"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(path), map_location=device, weights_only=False)

    class_names: List[str] = ckpt["class_names"]
    cn_names: Dict[str, str] = ckpt.get("cn_names", {k: k for k in class_names})
    img_size: int = int(ckpt.get("img_size", 224))
    mean = ckpt.get("mean", (0.485, 0.456, 0.406))
    std = ckpt.get("std", (0.229, 0.224, 0.225))
    dropout = float(ckpt.get("args", {}).get("dropout", 0.3))
    model_name = ckpt.get("model_name", "mobilenet_v2")

    if model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, len(class_names)),
        )
    elif model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    bundle = {
        "model": model,
        "device": device,
        "class_names": class_names,
        "cn_names": cn_names,
        "preprocess": preprocess,
        "val_acc": ckpt.get("val_acc"),
        "model_name": model_name,
        "img_size": img_size,
    }
    _CACHE[key] = bundle
    return bundle


def predict(
    image_path: Union[str, Path, Image.Image],
    threshold: float = CONFIDENCE_THRESHOLD,
    model_path: Union[str, Path, None] = None,
) -> Dict[str, Any]:
    """
    对单张图片执行推理，返回符合 H3 契约的标准字典。

    Args:
        image_path: 图片文件路径或 PIL.Image.Image 对象
        threshold: 低置信度兜底阈值，默认 0.50
        model_path: 可选自定义权重路径

    Returns:
        {
            "top1_key": str,
            "top1_cn": str,
            "confidence": float,
            "is_confident": bool,
            "top3": [{"key": str, "cn_name": str, "prob": float}, ...],
            "inference_time_ms": float,
        }
    """
    bundle = _load_bundle(model_path)
    model = bundle["model"]
    device = bundle["device"]
    class_names = bundle["class_names"]
    cn_names = bundle["cn_names"]
    preprocess = bundle["preprocess"]

    if isinstance(image_path, Image.Image):
        img = image_path.convert("RGB")
    else:
        img = Image.open(image_path).convert("RGB")

    t0 = time.perf_counter()
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu()
        top_probs, top_indices = torch.topk(probs, k=min(3, len(class_names)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top3 = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        k = class_names[idx]
        top3.append(
            {
                "key": k,
                "cn_name": cn_names.get(k, k),
                "prob": round(float(prob), 4),
            }
        )

    top1 = top3[0]
    return {
        "top1_key": top1["key"],
        "top1_cn": top1["cn_name"],
        "confidence": top1["prob"],
        "is_confident": bool(top1["prob"] >= threshold),
        "top3": top3,
        "inference_time_ms": round(elapsed_ms, 2),
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("用法: python model/predict.py <图片路径>")
        sys.exit(1)
    res = predict(sys.argv[1])
    print(json.dumps(res, ensure_ascii=False, indent=2))

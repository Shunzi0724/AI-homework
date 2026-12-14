"""Member C Mock inference module following the frozen H3 contract."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict

MOCK_CLASSES = [
    ("rice", "水稻"),
    ("corn", "玉米"),
    ("wheat", "小麦"),
    ("sorghum", "高粱"),
    ("soybean", "大豆"),
    ("peanut", "花生"),
    ("pea", "豌豆"),
    ("tomato", "番茄"),
    ("potato", "马铃薯"),
    ("pepper", "辣椒"),
    ("rapeseed", "油菜"),
    ("cabbage", "甘蓝"),
    ("cotton", "棉花"),
    ("sunflower", "向日葵"),
    ("cucumber", "黄瓜"),
]


def predict(image_path: str, threshold: float = 0.50) -> Dict[str, Any]:
    t0 = time.perf_counter()
    stem = Path(image_path).stem.lower()
    idx1 = None
    for i, (k, cn) in enumerate(MOCK_CLASSES):
        if k in stem or cn in stem:
            idx1 = i
            break
    if idx1 is None:
        idx1 = int(hashlib.md5(stem.encode("utf-8")).hexdigest(), 16) % len(MOCK_CLASSES)

    low_conf = any(tag in stem for tag in ("noncrop", "dark", "blur", "noise"))
    p1, p2, p3 = (0.342, 0.215, 0.148) if low_conf else (0.914, 0.052, 0.019)
    idx2 = (idx1 + 3) % len(MOCK_CLASSES)
    idx3 = (idx1 + 7) % len(MOCK_CLASSES)
    time.sleep(0.02)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    k1, cn1 = MOCK_CLASSES[idx1]
    k2, cn2 = MOCK_CLASSES[idx2]
    k3, cn3 = MOCK_CLASSES[idx3]
    return {
        "top1_key": k1,
        "top1_cn": cn1,
        "confidence": p1,
        "is_confident": p1 >= threshold,
        "top3": [
            {"key": k1, "cn_name": cn1, "prob": p1},
            {"key": k2, "cn_name": cn2, "prob": p2},
            {"key": k3, "cn_name": cn3, "prob": p3},
        ],
        "inference_time_ms": elapsed_ms,
    }

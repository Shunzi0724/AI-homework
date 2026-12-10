"""H3 acceptance smoke test for the frozen predict() contract.

Run from ``crop_ai_project/`` after ``model/best_model.pth`` exists::

    python -m model.smoke_test

It verifies the exact response keys/types, the confidence threshold flag and
the <1 s latency requirement on several test images, and prints the JSON that
Member C's Streamlit UI will receive.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.predict import get_model_info, predict

REQUIRED_KEYS = {
    "top1_key",
    "top1_cn",
    "confidence",
    "is_confident",
    "top3",
    "inference_time_ms",
}


def main() -> int:
    info = get_model_info()
    print("model info:", json.dumps(info, ensure_ascii=False, indent=2))

    samples = []
    for cls_dir in sorted((PROJECT_ROOT / "data" / "test").iterdir()):
        if cls_dir.is_dir():
            images = sorted(cls_dir.glob("*.jpg"))
            if images:
                samples.append(images[0])
    samples = samples[:5]

    failures = 0
    for image in samples:
        result = predict(str(image))
        missing = REQUIRED_KEYS - set(result)
        extra = set(result) - REQUIRED_KEYS
        ok = not missing and not extra
        ok &= isinstance(result["top1_key"], str)
        ok &= isinstance(result["top1_cn"], str)
        ok &= 0.0 <= float(result["confidence"]) <= 1.0
        ok &= isinstance(result["is_confident"], bool)
        ok &= len(result["top3"]) == 3
        ok &= all({"key", "cn_name", "prob"} == set(item) for item in result["top3"])
        ok &= result["inference_time_ms"] < 1000.0
        failures += 0 if ok else 1
        print(f"[{'OK' if ok else 'FAIL'}] {image.name}: {json.dumps(result, ensure_ascii=False)}")

    print(f"\n{len(samples) - failures}/{len(samples)} samples passed the H3 contract checks")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Global configuration shared by training, evaluation and inference.

The class order is loaded from H1's frozen ``knowledge/label_map.json`` (ordered
by ``id``), not from ImageFolder's alphabetical order.  ``dataset.py`` remaps
ImageFolder targets to this frozen order so that the class index stored in
checkpoints always agrees with the team contract.

If the label map is missing (e.g. running this module standalone), a built-in
fallback with the same 15 keys is used.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHECKPOINT_DIR = PROJECT_ROOT / "model" / "best_model.pth"
LABEL_MAP_PATH = PROJECT_ROOT / "knowledge" / "label_map.json"

# ImageNet statistics: required by the pretrained MobileNetV2 and used by all
# models for a fair comparison (the same normalization must be applied at
# inference time in predict.py).
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_FALLBACK_NAMES = [
    "rice",
    "corn",
    "wheat",
    "sorghum",
    "soybean",
    "peanut",
    "pea",
    "tomato",
    "potato",
    "pepper",
    "rapeseed",
    "cabbage",
    "cotton",
    "sunflower",
    "cucumber",
]

_FALLBACK_CN = {
    "rice": "水稻",
    "corn": "玉米",
    "wheat": "小麦",
    "sorghum": "高粱",
    "soybean": "大豆",
    "peanut": "花生",
    "pea": "豌豆",
    "tomato": "番茄",
    "potato": "马铃薯",
    "pepper": "辣椒",
    "rapeseed": "油菜",
    "cabbage": "甘蓝",
    "cotton": "棉花",
    "sunflower": "向日葵",
    "cucumber": "黄瓜",
}


def load_label_map(path: Path = LABEL_MAP_PATH):
    """Return ``(class_names, cn_names)`` in frozen id order."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = sorted(payload["classes"], key=lambda c: int(c["id"]))
        names = [c["key"] for c in entries]
        cn_names = {c["key"]: c.get("cn_name", c["key"]) for c in entries}
        if len(names) != 15 or len(set(names)) != 15:
            raise ValueError("label_map must contain 15 unique keys")
        return names, cn_names
    except FileNotFoundError:
        return list(_FALLBACK_NAMES), dict(_FALLBACK_CN)


CLASS_NAMES, CN_NAMES = load_label_map()

NUM_CLASSES = len(CLASS_NAMES)
CONFIDENCE_THRESHOLD = 0.50

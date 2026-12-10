"""Align trained checkpoints to H1's frozen class order.

The first training run used ``ImageFolder``'s alphabetical class order
(cabbage, corn, ...), while the team contract (``knowledge/label_map.json``)
orders classes by ``id`` (rice, corn, wheat, ...).  Because only the final
linear layer depends on class order, we can remap it exactly:

    new_weight[i] = old_weight[old_index_of(CLASS_NAMES[i])]

This is mathematically identical to retraining with the frozen order and does
not change any prediction.  The script backs up the original checkpoint once.

Run from ``crop_ai_project/``::

    python -m model.align_class_order
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from model.config import CLASS_NAMES, CN_NAMES, REPORTS_DIR

MODELS = ["baseline", "improved", "mobilenet_v2"]
FINAL_LAYERS = {
    "baseline": ("classifier.3.weight", "classifier.3.bias"),
    "improved": ("classifier.3.weight", "classifier.3.bias"),
    "mobilenet_v2": ("classifier.1.weight", "classifier.1.bias"),
}


def align_checkpoint(path: Path) -> bool:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old_names = list(ckpt["class_names"])
    if old_names == CLASS_NAMES:
        print(f"{path}: already in frozen order")
        return False
    if set(old_names) != set(CLASS_NAMES):
        raise ValueError(f"{path}: class sets differ, cannot align")

    model_name = ckpt["model_name"]
    weight_key, bias_key = FINAL_LAYERS[model_name]
    state = ckpt["model_state_dict"]
    weight, bias = state[weight_key], state[bias_key]
    if weight.shape[0] != len(old_names) or bias.shape[0] != len(old_names):
        raise ValueError(f"{path}: unexpected final layer shape {tuple(weight.shape)}")

    perm = [old_names.index(name) for name in CLASS_NAMES]
    state[weight_key] = weight[perm].clone()
    state[bias_key] = bias[perm].clone()
    ckpt["class_names"] = list(CLASS_NAMES)
    ckpt["cn_names"] = dict(CN_NAMES)
    ckpt["class_order_aligned"] = True
    ckpt["class_order_original"] = old_names

    backup = path.with_suffix(".orig.pt")
    if not backup.exists():
        shutil.copy2(path, backup)
    torch.save(ckpt, path)
    print(f"{path}: remapped {len(perm)} output rows to frozen label_map order")
    return True


def main() -> int:
    changed = 0
    for name in MODELS:
        path = REPORTS_DIR / "checkpoints" / name / "best.pt"
        if path.is_file():
            changed += int(align_checkpoint(path))
        else:
            print(f"{path}: not found (skipped)")
    print(f"aligned {changed} checkpoint(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

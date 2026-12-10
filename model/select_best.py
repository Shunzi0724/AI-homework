"""Select the production checkpoint using validation accuracy only.

Model selection must not look at the test set.  This script compares the
``best_val_acc`` recorded in each experiment's ``train_summary.json`` and
copies the winning ``best.pt`` to ``model/best_model.pth`` (the default path
used by ``predict.py``).

Run from ``crop_ai_project/``::

    python -m model.select_best
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.config import CHECKPOINT_DIR, REPORTS_DIR

CANDIDATES = ["baseline", "improved", "mobilenet_v2"]


def main() -> int:
    summaries = {}
    for key in CANDIDATES:
        path = REPORTS_DIR / "checkpoints" / key / "train_summary.json"
        if path.is_file():
            summaries[key] = json.loads(path.read_text(encoding="utf-8"))

    if not summaries:
        raise SystemExit("no train_summary.json found; train at least one model first")

    best_key = max(summaries, key=lambda k: summaries[k]["best_val_acc"])
    best_src = REPORTS_DIR / "checkpoints" / best_key / "best.pt"
    if not best_src.is_file():
        raise SystemExit(f"missing checkpoint: {best_src}")

    CHECKPOINT_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, CHECKPOINT_DIR)

    selection = {
        "selected_model": best_key,
        "selection_criterion": "highest validation accuracy (test set untouched)",
        "candidates": {
            k: {
                "best_val_acc": summaries[k]["best_val_acc"],
                "best_epoch": summaries[k]["best_epoch"],
                "params": summaries[k]["total_params"],
            }
            for k in summaries
        },
        "checkpoint": str(CHECKPOINT_DIR),
    }
    (REPORTS_DIR / "model_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Selected {best_key} with val acc {summaries[best_key]['best_val_acc']:.4f}")
    print(f"Copied -> {CHECKPOINT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

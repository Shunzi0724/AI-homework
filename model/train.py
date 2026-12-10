"""Training entry point for all three comparison experiments.

Examples (run from ``crop_ai_project/``)::

    python -m model.train --model baseline    --epochs 20 --out-dir reports/checkpoints/baseline
    python -m model.train --model improved    --epochs 30 --out-dir reports/checkpoints/improved
    python -m model.train --model mobilenet_v2 --epochs 15 --lr 3e-4 --out-dir reports/checkpoints/mobilenet_v2

The best checkpoint (by validation accuracy) is written to
``<out-dir>/best.pt``; a full training history is written to
``<out-dir>/history.csv`` and learning curves to ``<out-dir>/training_curves.png``.

The checkpoint is self-describing: it stores the model name, class order,
image size and normalization constants, so ``evaluate.py`` / ``predict.py``
need no extra metadata files.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from tqdm.auto import tqdm
except ImportError:  # lightweight fallback
    def tqdm(x, **kwargs):
        return x

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __package__ in (None, ""):
    from model.config import CLASS_NAMES, CN_NAMES, DATA_DIR, MEAN, STD, NUM_CLASSES
    from model.dataset import build_dataloaders
    from model.models import build_model, model_info, model_summary
else:
    from .config import CLASS_NAMES, CN_NAMES, DATA_DIR, MEAN, STD, NUM_CLASSES
    from .dataset import build_dataloaders
    from .models import build_model, model_info, model_summary

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a crop classification model")
    p.add_argument("--model", required=True, choices=["baseline", "improved", "mobilenet_v2"])
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "checkpoints")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd"])
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--label-smoothing", type=float, default=0.10)
    p.add_argument("--no-augment", action="store_true", help="disable training augmentation")
    p.add_argument("--no-pretrained", action="store_true", help="random-init MobileNetV2")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--patience", type=int, default=10, help="early-stopping patience")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_optimizer(model: nn.Module, args: argparse.Namespace):
    name = args.optimizer.lower()
    if name == "adam":
        return Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if name == "adamw":
        return AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if name == "sgd":
        return SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
            nesterov=True,
        )
    raise ValueError(name)


def run_epoch(model, loader, criterion, optimizer, device, train: bool, desc: str = ""):
    """One pass over ``loader``; returns ``(loss, accuracy, num_samples)``."""
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0
    iterator = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True) if desc else loader
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, targets in iterator:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)
    return total_loss / total, correct / total, total


def save_checkpoint(path: Path, model, args, epoch, val_acc, val_loss) -> None:
    ckpt = {
        "model_name": args.model,
        "model_state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "cn_names": CN_NAMES,
        "num_classes": NUM_CLASSES,
        "img_size": args.img_size,
        "mean": MEAN,
        "std": STD,
        "val_acc": val_acc,
        "val_loss": val_loss,
        "epoch": epoch,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    torch.save(ckpt, path)


def plot_history(history, out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="val")
    axes[1].set_title("Accuracy curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.txt"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg: str = "") -> None:
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log("=" * 78)
    log(f"Experiment      : {args.model}")
    log(f"Device          : {device}")
    log(f"Epochs          : {args.epochs}   batch: {args.batch_size}   img: {args.img_size}")
    log(f"Optimizer       : {args.optimizer}   lr: {args.lr}   wd: {args.weight_decay}")
    log(f"Augmentation    : {'OFF' if args.no_augment else 'ON'}")
    log(f"Label smoothing : {args.label_smoothing}")
    log("=" * 78)

    train_loader, val_loader, _ = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        augment=not args.no_augment,
        num_workers=args.num_workers,
    )
    log(f"train batches: {len(train_loader)} | val batches: {len(val_loader)}")

    model, description = build_model(
        args.model,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
    )
    model = model.to(device)
    info = model_info(model)
    log(f"Model           : {description}")
    log(f"Parameters      : {info['total_params']:,} total / {info['trainable_params']:,} trainable")
    (out_dir / "model_summary.txt").write_text(model_summary(model), encoding="utf-8")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)

    history = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True,
            desc=f"Epoch {epoch}/{args.epochs} [train]",
        )
        val_loss, val_acc, _ = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False,
            desc=f"Epoch {epoch}/{args.epochs} [val]",
        )
        scheduler.step()

        elapsed = time.time() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time_s": elapsed,
            }
        )

        improved = val_acc > best_val_acc or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        marker = ""
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(out_dir / "best.pt", model, args, epoch, val_acc, val_loss)
            marker = "  <-- best"
        else:
            epochs_without_improvement += 1

        log(
            f"Epoch {epoch:02d}/{args.epochs}  "
            f"lr={current_lr:.2e}  "
            f"train loss={train_loss:.4f} acc={train_acc:.4f}  "
            f"val loss={val_loss:.4f} acc={val_acc:.4f}  "
            f"({elapsed:.1f}s){marker}"
        )

        if epochs_without_improvement >= args.patience:
            log(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    wall_time = time.time() - start_time
    # Per-epoch timings are robust to the machine sleeping between epochs, but
    # a suspension *inside* an epoch still inflates that epoch. Replace such
    # outliers with the median epoch time so reported training cost reflects
    # computation rather than idle/sleep time.
    import statistics

    epoch_times = [h["epoch_time_s"] for h in history]
    median_time = statistics.median(epoch_times)
    cutoff = max(300.0, median_time * 5)
    total_time = sum(t if t < cutoff else median_time for t in epoch_times)
    log("-" * 78)
    log(f"Best epoch: {best_epoch} | best val acc: {best_val_acc:.4f} | "
        f"train time: {total_time:.1f}s (wall {wall_time:.1f}s)")

    # Persist history and curves.
    import csv

    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, out_dir / "training_curves.png")

    summary = {
        "model": args.model,
        "description": description,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "total_epochs_run": len(history),
        "train_time_s": total_time,
        "wall_time_s": wall_time,
        "total_params": info["total_params"],
        "trainable_params": info["trainable_params"],
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Keep a copy of the effective config next to the checkpoint.
    (out_dir / "config.json").write_text(
        json.dumps(summary["args"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

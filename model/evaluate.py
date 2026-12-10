"""Test-set evaluation, metric export and diagnostic charts.

Run from ``crop_ai_project/``::

    python -m model.evaluate --checkpoint reports/checkpoints/mobilenet_v2/best.pt \
        --out-dir reports/eval_charts/mobilenet_v2

Outputs (in ``--out-dir``):
    metrics.json                 all scalar/per-class metrics + confusion matrix
    classification_report.txt    sklearn precision/recall/F1/support report
    predictions.csv              per-image true label, prediction, confidence
    errors.csv                   misclassified images only
    confusion_matrix.png         count heat-map
    confusion_matrix_normalized.png
    roc_curve.png                macro/micro one-vs-rest ROC + per-class AUC
    per_class_metrics.png        per-class precision/recall/F1 bars
    misclassified_examples.png   6 high-confidence errors for qualitative analysis
    error_analysis.md            automatically generated error notes
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __package__ in (None, ""):
    from model.config import DATA_DIR, IMAGE_SIZE, MEAN, STD
    from model.dataset import build_dataset, build_transforms
    from model.models import build_model
else:
    from .config import DATA_DIR, IMAGE_SIZE, MEAN, STD
    from .dataset import build_dataset, build_transforms
    from .models import build_model

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained crop classifier")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args(argv)


def load_checkpoint(path: Path, device: torch.device) -> Dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    required = {"model_name", "model_state_dict", "class_names"}
    missing = required - set(ckpt)
    if missing:
        raise KeyError(f"checkpoint missing keys: {missing}")
    return ckpt


def build_model_from_checkpoint(ckpt: Dict, device: torch.device):
    model, _ = build_model(
        ckpt["model_name"],
        num_classes=len(ckpt["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def collect_predictions(model, loader, device):
    all_probs, all_labels = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], out_path: Path,
                          normalize: bool = False) -> None:
    if normalize:
        with np.errstate(all="ignore"):
            data = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt, vmax, title = ".2f", 1.0, "Normalized confusion matrix"
    else:
        data, fmt, vmax, title = cm, "d", None, "Confusion matrix (counts)"
    plt.figure(figsize=(13, 11))
    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        vmax=vmax,
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.3,
        linecolor="white",
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.75},
    )
    plt.title(title, fontsize=14)
    plt.xlabel("Predicted label", fontsize=12)
    plt.ylabel("True label", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_roc(y_true: np.ndarray, probs: np.ndarray, classes: List[str],
             out_path: Path) -> Dict[str, float]:
    n_classes = len(classes)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    per_class_auc = {}
    all_fpr = np.linspace(0, 1, 300)
    mean_tpr = np.zeros_like(all_fpr)
    for i, name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        per_class_auc[name] = float(roc_auc_score(y_bin[:, i], probs[:, i]))
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= n_classes
    macro_auc = float(np.mean(list(per_class_auc.values())))

    micro_fpr, micro_tpr, _ = roc_curve(y_bin.ravel(), probs.ravel())
    micro_auc = float(roc_auc_score(y_bin.ravel(), probs.ravel()))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    axes[0].plot(micro_fpr, micro_tpr, label=f"micro-average (AUC={micro_auc:.4f})",
                 color="#1f77b4", lw=2.2)
    axes[0].plot(all_fpr, mean_tpr, label=f"macro-average (AUC={macro_auc:.4f})",
                 color="#d62728", lw=2.2, ls="--")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1, alpha=0.6)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Multi-class ROC (one-vs-rest)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    names = sorted(per_class_auc, key=per_class_auc.get)
    values = [per_class_auc[n] for n in names]
    colors = plt.cm.RdYlGn([(v - 0.5) / 0.5 for v in values])
    axes[1].barh(names, values, color=colors)
    axes[1].set_xlim(0.5, 1.0)
    axes[1].set_xlabel("AUC (one-vs-rest)")
    axes[1].set_title("Per-class AUC")
    for i, v in enumerate(values):
        axes[1].text(min(v + 0.005, 0.99), i, f"{v:.3f}", va="center", fontsize=7)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {"macro_auc": macro_auc, "micro_auc": micro_auc, "per_class_auc": per_class_auc}


def plot_per_class_metrics(per_class: Dict[str, Dict[str, float]], out_path: Path) -> None:
    names = list(per_class)
    precision = [per_class[n]["precision"] for n in names]
    recall = [per_class[n]["recall"] for n in names]
    f1 = [per_class[n]["f1"] for n in names]
    x = np.arange(len(names))
    width = 0.27
    plt.figure(figsize=(13, 5))
    plt.bar(x - width, precision, width, label="Precision")
    plt.bar(x, recall, width, label="Recall")
    plt.bar(x + width, f1, width, label="F1-score")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Per-class precision / recall / F1 on the test set")
    plt.legend(ncol=3)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_error_examples(samples, labels, preds, probs, classes, out_path: Path,
                        max_items: int = 6) -> List[Dict]:
    wrong = np.flatnonzero(labels != preds)
    if len(wrong) == 0:
        return []
    order = wrong[np.argsort(-probs[wrong, preds[wrong]])][:max_items]
    cols = 3
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows))
    axes = np.array(axes).reshape(-1)
    records = []
    for ax, idx in zip(axes, order):
        path, true_idx = samples[idx]
        true_idx = int(true_idx)
        pred_idx = int(preds[idx])
        conf = float(probs[idx, pred_idx])
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.axis("off")
        ax.set_title(
            f"true: {classes[true_idx]}\npred: {classes[pred_idx]} (p={conf:.2f})",
            fontsize=9, color="#b30000",
        )
        records.append(
            {
                # Keep only the file name so metrics are portable across machines.
                "path": Path(path).name,
                "true": classes[true_idx],
                "pred": classes[pred_idx],
                "confidence": conf,
            }
        )
    for ax in axes[len(order):]:
        ax.axis("off")
    fig.suptitle("High-confidence misclassified test images", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return records


@torch.inference_mode()
def benchmark_latency(model, image_path: str, img_size: int, device, repeats: int = 30) -> Dict[str, float]:
    transform = build_transforms(train=False, img_size=img_size, augment=False)
    model.eval()

    # warm-up
    with Image.open(image_path) as im:
        tensor = transform(im.convert("RGB")).unsqueeze(0).to(device)
    for _ in range(10):
        model(tensor)

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        with Image.open(image_path) as im:
            tensor = transform(im.convert("RGB")).unsqueeze(0).to(device)
        logits = model(tensor)
        torch.softmax(logits, dim=1)
        times.append((time.perf_counter() - start) * 1000.0)

    forward_times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(tensor)
        forward_times.append((time.perf_counter() - start) * 1000.0)

    return {
        "end_to_end_time_ms_mean": float(np.mean(times)),
        "end_to_end_time_ms_median": float(np.median(times)),
        "forward_time_ms_mean": float(np.mean(forward_times)),
        "forward_time_ms_median": float(np.median(forward_times)),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(args.checkpoint, device)
    classes = ckpt["class_names"]
    img_size = int(ckpt.get("img_size", IMAGE_SIZE))
    model = build_model_from_checkpoint(ckpt, device)

    dataset = build_dataset(args.split, args.data_dir, img_size=img_size, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Evaluating {ckpt['model_name']} on the {args.split} split ({len(dataset)} images)...")
    probs, labels = collect_predictions(model, loader, device)
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(labels, preds))
    top3 = float(top_k_accuracy_score(labels, probs, k=3, labels=list(range(len(classes)))))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    report = classification_report(
        labels, preds, target_names=classes, digits=4, zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))

    per_class_raw = classification_report(
        labels, preds, target_names=classes, digits=4, zero_division=0, output_dict=True
    )
    per_class = {
        c: {
            "precision": float(per_class_raw[c]["precision"]),
            "recall": float(per_class_raw[c]["recall"]),
            "f1": float(per_class_raw[c]["f1-score"]),
            "support": int(per_class_raw[c]["support"]),
        }
        for c in classes
    }

    # Correct predictions (in dataset order) produce file-level predictions.
    with open(args.out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["path", "true_label", "pred_label", "confidence"] + [f"prob_{c}" for c in classes]
        writer.writerow(header)
        for idx, (path, true_idx) in enumerate(dataset.samples):
            writer.writerow(
                [path, classes[true_idx], classes[preds[idx]], f"{probs[idx, preds[idx]]:.6f}"]
                + [f"{probs[idx, j]:.6f}" for j in range(len(classes))]
            )

    wrong_idx = np.flatnonzero(labels != preds)
    with open(args.out_dir / "errors.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true_label", "pred_label", "confidence", "true_prob"])
        for idx in wrong_idx:
            writer.writerow(
                [
                    dataset.samples[idx][0],
                    classes[int(labels[idx])],
                    classes[int(preds[idx])],
                    f"{probs[idx, preds[idx]]:.6f}",
                    f"{probs[idx, labels[idx]]:.6f}",
                ]
            )

    # Charts.
    plot_confusion_matrix(cm, classes, args.out_dir / "confusion_matrix.png")
    plot_confusion_matrix(cm, classes, args.out_dir / "confusion_matrix_normalized.png", normalize=True)
    roc = plot_roc(labels, probs, classes, args.out_dir / "roc_curve.png")
    plot_per_class_metrics(per_class, args.out_dir / "per_class_metrics.png")
    error_records = plot_error_examples(
        dataset.samples, labels, preds, probs, classes,
        args.out_dir / "misclassified_examples.png",
    )

    latency = benchmark_latency(model, dataset.samples[0][0], img_size, device)

    metrics = {
        "model": ckpt["model_name"],
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "num_images": int(len(labels)),
        "num_classes": len(classes),
        "accuracy": acc,
        "top3_accuracy": top3,
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "macro_auc": roc["macro_auc"],
        "micro_auc": roc["micro_auc"],
        "per_class_auc": roc["per_class_auc"],
        "per_class": per_class,
        "num_errors": int(len(wrong_idx)),
        "confusion_matrix": cm.tolist(),
        "class_names": classes,
        "img_size": img_size,
        "best_val_acc": float(ckpt.get("val_acc", float("nan"))),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "latency": latency,
        "error_examples": error_records,
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "classification_report.txt").write_text(
        f"Model: {ckpt['model_name']} | split: {args.split} | images: {len(labels)}\n"
        f"Accuracy: {acc:.4f} | Top-3 accuracy: {top3:.4f} | "
        f"macro P/R/F1: {p_macro:.4f}/{r_macro:.4f}/{f1_macro:.4f}\n"
        f"Macro AUC: {roc['macro_auc']:.4f} | Micro AUC: {roc['micro_auc']:.4f}\n\n"
        + report,
        encoding="utf-8",
    )

    # Auto-generated error notes for the report / PPT.
    lines = [
        f"# Error analysis -- {ckpt['model_name']} ({args.split} split)",
        "",
        f"- Test images: {len(labels)}; errors: {len(wrong_idx)}; accuracy: {acc:.4f}",
        f"- Top-3 accuracy: {top3:.4f}",
        "",
        "## Most confident errors",
        "",
    ]
    for rec in error_records:
        lines.append(
            f"- `{Path(rec['path']).name}`: true **{rec['true']}** -> predicted "
            f"**{rec['pred']}** (p={rec['confidence']:.3f})"
        )
    (args.out_dir / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(report)
    print(f"Accuracy: {acc:.4f} | Top-3: {top3:.4f} | macro F1: {f1_macro:.4f}")
    print(f"Latency (median): {latency['end_to_end_time_ms_median']:.2f} ms end-to-end, "
          f"{latency['forward_time_ms_median']:.2f} ms forward")
    print(f"Artifacts written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Collect the three experiment results into comparison tables and charts.

Prerequisite: each model has been trained and evaluated with the outputs in

    reports/checkpoints/<model>/train_summary.json
    reports/checkpoints/<model>/history.csv
    reports/eval_charts/<model>/metrics.json

Run from ``crop_ai_project/``::

    python -m model.compare_models
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORTS = PROJECT_ROOT / "reports"
CKPT_ROOT = REPORTS / "checkpoints"
EVAL_ROOT = REPORTS / "eval_charts"
OUT_DIR = REPORTS / "eval_charts"

MODELS = [
    ("baseline", "Baseline CNN"),
    ("improved", "Improved CNN"),
    ("mobilenet_v2", "MobileNetV2 (transfer)"),
]


def load_results():
    rows = []
    for key, display in MODELS:
        summary_path = CKPT_ROOT / key / "train_summary.json"
        metrics_path = EVAL_ROOT / key / "metrics.json"
        if not summary_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(
                f"missing results for {key}; train and evaluate it first.\n"
                f"  {summary_path}\n  {metrics_path}"
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "key": key,
                "name": display,
                "params_m": summary["total_params"] / 1e6,
                "best_epoch": summary["best_epoch"],
                "epochs_run": summary["total_epochs_run"],
                "train_time_min": summary["train_time_s"] / 60,
                "best_val_acc": summary["best_val_acc"],
                "test_acc": metrics["accuracy"],
                "top3_acc": metrics["top3_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "macro_auc": metrics["macro_auc"],
                "inference_ms": metrics["latency"]["end_to_end_time_ms_median"],
                "num_errors": metrics["num_errors"],
            }
        )
    return rows


def write_tables(rows) -> None:
    fieldnames = list(rows[0].keys())
    with open(OUT_DIR / "model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        "| 模型 | 参数量(M) | 最佳轮次 | 验证准确率 | 测试准确率 | Top-3准确率 | "
        "宏精确率 | 宏召回率 | 宏F1 | 宏AUC | 单图耗时(ms) | 训练耗时(min) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['params_m']:.2f} | {r['best_epoch']} | "
            f"{r['best_val_acc']:.4f} | {r['test_acc']:.4f} | {r['top3_acc']:.4f} | "
            f"{r['precision_macro']:.4f} | {r['recall_macro']:.4f} | "
            f"{r['f1_macro']:.4f} | {r['macro_auc']:.4f} | "
            f"{r['inference_ms']:.2f} | {r['train_time_min']:.1f} |"
        )
    (OUT_DIR / "model_comparison.md").write_text(
        "# 三组模型测试集结果对比\n\n" + header + "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def plot_metric_comparison(rows) -> None:
    metrics = [
        ("test_acc", "Test accuracy"),
        ("top3_acc", "Top-3 accuracy"),
        ("f1_macro", "Macro F1"),
        ("macro_auc", "Macro AUC"),
    ]
    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#9ecae1", "#fdae6b", "#74c476"]
    plt.figure(figsize=(11, 5))
    for i, r in enumerate(rows):
        values = [r[k] for k, _ in metrics]
        bars = plt.bar(x + (i - 1) * width, values, width, label=r["name"], color=colors[i])
        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2, value + 0.008,
                f"{value:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90,
            )
    plt.xticks(x, [label for _, label in metrics])
    plt.ylim(0.0, 1.06)
    plt.ylabel("Score")
    plt.title("Test-set performance of the three models")
    plt.legend(ncol=3, loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "model_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    # Latency vs accuracy trade-off.
    plt.figure(figsize=(7.2, 5))
    for i, r in enumerate(rows):
        plt.scatter(r["inference_ms"], r["test_acc"], s=120, color=colors[i], label=r["name"])
        plt.annotate(
            r["name"], (r["inference_ms"], r["test_acc"]),
            textcoords="offset points", xytext=(8, 6), fontsize=9,
        )
    plt.xlabel("Median inference time per image (ms, CPU)")
    plt.ylabel("Test accuracy")
    plt.title("Accuracy vs inference latency")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "accuracy_vs_latency.png", dpi=220, bbox_inches="tight")
    plt.close()


def plot_learning_curves() -> None:
    plt.figure(figsize=(9, 5.2))
    colors = ["#9ecae1", "#fdae6b", "#74c476"]
    for (key, display), color in zip(MODELS, colors):
        path = CKPT_ROOT / key / "history.csv"
        if not path.is_file():
            continue
        epochs, val_acc, train_acc = [], [], []
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(int(row["epoch"]))
                val_acc.append(float(row["val_acc"]))
                train_acc.append(float(row["train_acc"]))
        plt.plot(epochs, val_acc, label=f"{display} - val", color=color, lw=2)
        plt.plot(epochs, train_acc, label=f"{display} - train", color=color, lw=1, ls=":")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.02)
    plt.title("Learning curves: training vs validation accuracy")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "learning_curves_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_results()
    write_tables(rows)
    plot_metric_comparison(rows)
    plot_learning_curves()
    for r in rows:
        print(
            f"{r['name']:<26} acc={r['test_acc']:.4f} f1={r['f1_macro']:.4f} "
            f"auc={r['macro_auc']:.4f} latency={r['inference_ms']:.1f}ms"
        )
    print(f"Comparison written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

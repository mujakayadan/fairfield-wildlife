"""Generate publication-ready matplotlib figures (300 DPI PDF and PNG).

Reads ml/results/eval_summary.json (and ml/results/dataset_audit.json) and writes:
  - paper/figures/class_distribution.pdf (+ .png)
  - paper/figures/test_confusion_matrix.pdf (+ .png)
  - paper/figures/latency_comparison.pdf (+ .png)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

ML_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ML_DIR / "results"
FIGURES_DIR = ML_DIR.parent / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save_fig(fig: plt.Figure, stem: str) -> None:
    """Save figure as both 300 DPI PDF and PNG."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", format="pdf", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def plot_class_distribution(audit: dict[str, Any]) -> None:
    """Plot per-class instance counts and per-split class proportions."""
    classes: list[str] = audit["classes"]
    splits = ["train", "valid", "test"]
    split_labels = ["Train (5,106 imgs)", "Valid (487 imgs)", "Test (243 imgs)"]
    colors = ["#2b5c8f", "#e68a00", "#2ca02c"]

    counts = {
        sp: [audit["splits"][sp]["class_instance_counts"][c] for c in classes]
        for sp in splits
    }
    totals = {sp: max(sum(counts[sp]), 1) for sp in splits}
    pcts = {sp: [100.0 * v / totals[sp] for v in counts[sp]] for sp in splits}

    x = np.arange(len(classes))
    width = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for i, (sp, lbl, col) in enumerate(zip(splits, split_labels, colors)):
        offset = (i - 1) * width
        bars = ax1.bar(x + offset, counts[sp], width, label=lbl, color=col, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c.capitalize() for c in classes])
    ax1.set_ylabel("Annotated Bounding Boxes")
    ax1.set_title("(a) Class Instance Counts by Split")
    ax1.set_ylim(0, max(max(counts[sp]) for sp in splits) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper left")

    for i, (sp, lbl, col) in enumerate(zip(splits, split_labels, colors)):
        offset = (i - 1) * width
        bars = ax2.bar(x + offset, pcts[sp], width, label=lbl, color=col, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([c.capitalize() for c in classes])
    ax2.set_ylabel("Share of Split Annotations (%)")
    ax2.set_title("(b) Class Proportion Across Splits")
    ax2.set_ylim(0, max(max(pcts[sp]) for sp in splits) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(pad=1.5)
    save_fig(fig, "class_distribution")


def plot_confusion_matrix(eval_summary: dict[str, Any]) -> None:
    """Plot column-normalized confusion matrix with raw counts on held-out test set."""
    cm_info = eval_summary["test_set"]["pytorch"]["confusion_matrix"]
    labels = [lbl.capitalize() for lbl in cm_info["labels"]]
    raw = np.asarray(cm_info["matrix"], dtype=np.float64)

    # Normalize by ground-truth column sums (Ultralytics: rows=predicted, cols=ground_truth)
    col_sums = raw.sum(axis=0, keepdims=True)
    norm = np.divide(raw, col_sums, out=np.zeros_like(raw), where=col_sums > 0)

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Recall (per Ground-Truth Column)")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Ground Truth Class")
    ax.set_ylabel("Predicted Class")
    ax.set_title(
        "Held-Out Test Set Confusion Matrix (n = 243 images, YOLOv8s)"
    )

    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            val = norm[i, j]
            cnt = int(raw[i, j])
            txt_color = "white" if val > 0.55 else "black"
            text = f"{val:.2f}\n({cnt})" if cnt > 0 else "0"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8,
            )

    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    fig.tight_layout()
    save_fig(fig, "test_confusion_matrix")


def plot_latency_comparison(eval_summary: dict[str, Any]) -> None:
    """Plot CPU batch=1 latency (ms/image) and FPS for PyTorch vs ONNX Runtime."""
    bench = eval_summary["latency_benchmark_batch1_cpu"]
    modes = [
        "End-to-End Pipeline\n(PT 640px / ONNX 800px)",
        "Raw Model Forward\n(800x800 Tensor)",
    ]
    pt_e2e = bench["end_to_end_ultralytics"]["pytorch_cpu"]
    onnx_e2e = bench["end_to_end_ultralytics"]["onnxruntime_cpu"]
    pt_raw = bench["raw_forward"]["pytorch_cpu"]
    onnx_raw = bench["raw_forward"]["onnxruntime_cpu"]

    pt_means = [pt_e2e["mean_ms"], pt_raw["mean_ms"]]
    pt_stds = [pt_e2e["std_ms"], pt_raw["std_ms"]]
    pt_fps = [pt_e2e["fps"], pt_raw["fps"]]

    onnx_means = [onnx_e2e["mean_ms"], onnx_raw["mean_ms"]]
    onnx_stds = [onnx_e2e["std_ms"], onnx_raw["std_ms"]]
    onnx_fps = [onnx_e2e["fps"], onnx_raw["fps"]]

    x = np.arange(len(modes))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    b1 = ax1.bar(
        x - width / 2,
        pt_means,
        width,
        yerr=pt_stds,
        capsize=4,
        label="PyTorch (.pt)",
        color="#c44e52",
        alpha=0.9,
    )
    b2 = ax1.bar(
        x + width / 2,
        onnx_means,
        width,
        yerr=onnx_stds,
        capsize=4,
        label="ONNX Runtime (.onnx)",
        color="#2b5c8f",
        alpha=0.9,
    )

    for bars, stds in ((b1, pt_stds), (b2, onnx_stds)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f} ms",
                xy=(bar.get_x() + bar.get_width() / 2, h + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes)
    ax1.set_ylabel("Mean Latency (ms / image, lower is better)")
    ax1.set_title("(a) CPU Inference Latency (Batch = 1)")
    ax1.set_ylim(0, max(m + s for m, s in zip(pt_means + onnx_means, pt_stds + onnx_stds)) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper left")

    b3 = ax2.bar(
        x - width / 2,
        pt_fps,
        width,
        label="PyTorch (.pt)",
        color="#c44e52",
        alpha=0.9,
    )
    b4 = ax2.bar(
        x + width / 2,
        onnx_fps,
        width,
        label="ONNX Runtime (.onnx)",
        color="#2b5c8f",
        alpha=0.9,
    )

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f} FPS",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylabel("Throughput (FPS, higher is better)")
    ax2.set_title("(b) CPU Throughput (Batch = 1)")
    ax2.set_ylim(0, max(pt_fps + onnx_fps) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(pad=1.5)
    save_fig(fig, "latency_comparison")


def main() -> None:
    eval_path = RESULTS_DIR / "eval_summary.json"
    audit_path = RESULTS_DIR / "dataset_audit.json"

    eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
    audit = (
        json.loads(audit_path.read_text(encoding="utf-8"))
        if audit_path.exists()
        else eval_summary["dataset_audit_summary"]
    )

    plot_class_distribution(audit)
    plot_confusion_matrix(eval_summary)
    plot_latency_comparison(eval_summary)
    print(f"Generated figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()

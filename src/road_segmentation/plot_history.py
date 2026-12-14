"""Generate training and validation diagnostic plots from an experiment's history.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_experiment_history(exp_dir: str | Path) -> Path:
    """Read history.csv inside exp_dir and save a multi-panel summary figure.

    Safe to re-run at any time after modifying plotting styles or layout; existing
    output figures in exp_dir are overwritten cleanly.
    """
    exp_path = Path(exp_dir)
    history_path = exp_path / "history.csv"
    if not history_path.exists():
        raise FileNotFoundError(f"history.csv not found in {exp_path}")

    df = pd.read_csv(history_path)
    if df.empty:
        raise ValueError(f"history.csv in {exp_path} is empty.")

    exp_name = exp_path.name
    eval_val_path = exp_path / "eval_validation.json"
    if eval_val_path.exists():
        with eval_val_path.open("r", encoding="utf-8") as f:
            exp_name = json.load(f).get("experiment", exp_name)

    best_idx = int(df["val_iou"].idxmax())
    best_row = df.loc[best_idx]
    best_epoch = int(best_row["epoch"])
    best_iou = float(best_row["val_iou"])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        f"Training Summary — {exp_name} (Best Val IoU: {best_iou:.4f} @ Epoch {best_epoch})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Training Loss & Learning Rate
    ax1 = axes[0, 0]
    color_loss = "#1f77b4"
    ax1.plot(
        df["epoch"],
        df["train_loss"],
        marker="o",
        markersize=4,
        color=color_loss,
        linewidth=2,
        label="Train Loss",
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE + Dice Loss", color=color_loss)
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.set_title("Training Loss & Learning Rate Schedule")

    if "lr" in df.columns:
        ax1_lr = ax1.twinx()
        color_lr = "#7f7f7f"
        ax1_lr.plot(
            df["epoch"],
            df["lr"],
            linestyle="--",
            color=color_lr,
            alpha=0.8,
            label="Learning Rate",
        )
        ax1_lr.set_ylabel("Learning Rate", color=color_lr)
        ax1_lr.tick_params(axis="y", labelcolor=color_lr)
        ax1_lr.grid(False)

    # Panel 2: Global Validation IoU & F1
    ax2 = axes[0, 1]
    ax2.plot(
        df["epoch"],
        df["val_iou"],
        marker="o",
        markersize=4,
        linewidth=2,
        color="#2ca02c",
        label="Val IoU",
    )
    ax2.plot(
        df["epoch"],
        df["val_f1"],
        marker="s",
        markersize=4,
        linewidth=2,
        color="#ff7f0e",
        label="Val F1 (Dice)",
    )
    ax2.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle=":",
        alpha=0.8,
        label=f"Best Epoch ({best_epoch})",
    )
    ax2.scatter([best_epoch], [best_iou], color="#d62728", zorder=5, s=50)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, max(0.75, float(df["val_f1"].max()) + 0.08))
    ax2.set_title("Global Validation IoU & F1")
    ax2.legend(loc="lower right")

    # Panel 3: Validation Precision vs. Recall
    ax3 = axes[1, 0]
    ax3.plot(
        df["epoch"],
        df["val_precision"],
        marker="^",
        markersize=4,
        linewidth=2,
        color="#9467bd",
        label="Precision",
    )
    ax3.plot(
        df["epoch"],
        df["val_recall"],
        marker="v",
        markersize=4,
        linewidth=2,
        color="#8c564b",
        label="Recall",
    )
    ax3.axvline(best_epoch, color="#7f7f7f", linestyle=":", alpha=0.7)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0.0, 1.0)
    ax3.set_title("Validation Precision vs. Recall Trade-off")
    ax3.legend(loc="lower right")

    # Panel 4: Per-City Validation IoU
    ax4 = axes[1, 1]
    city_cols = [
        ("val_iou_vegas", "Las Vegas", "#1f77b4"),
        ("val_iou_shanghai", "Shanghai", "#2ca02c"),
        ("val_iou_khartoum", "Khartoum", "#ff7f0e"),
        ("val_iou_paris", "Paris", "#d62728"),
    ]
    for col, label, color in city_cols:
        if col in df.columns:
            final_val = float(df.loc[best_idx, col])
            ax4.plot(
                df["epoch"],
                df[col],
                marker="o",
                markersize=3.5,
                linewidth=1.8,
                color=color,
                label=f"{label} ({final_val:.3f})",
            )
    ax4.axvline(best_epoch, color="#7f7f7f", linestyle=":", alpha=0.7)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("IoU")
    ax4.set_ylim(0.0, max(0.65, float(df["val_iou"].max()) + 0.12))
    ax4.set_title("Per-City Validation IoU (Legend @ Best Epoch)")
    ax4.legend(loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = exp_path / "training_curves.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved training curves to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training curves from history.csv.")
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        help="Path to experiment directory (e.g., models/exp01_baseline).",
    )
    args = parser.parse_args()
    plot_experiment_history(args.exp)


if __name__ == "__main__":
    main()

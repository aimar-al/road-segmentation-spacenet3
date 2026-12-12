"""Evaluation script for trained SpaceNet 3 road segmentation models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dataset import (
    SpaceNet3FullChipDataset,
    load_config,
    pansharpen_gs_gpu,
    predict_full_chip_sliding_window,
)
from .metrics import RoadSegmentationMeter
from .models import build_model


def _save_prediction_figure(
    ms: torch.Tensor,
    pan: torch.Tensor,
    target: torch.Tensor,
    prob: torch.Tensor,
    threshold: float,
    chip_id: str,
    city: str,
    save_path: Path,
) -> None:
    """Save a 4-panel visual comparison (RGB, Ground Truth, Probability, Binary Overlay)."""
    import matplotlib.pyplot as plt

    sharp = pansharpen_gs_gpu(ms, pan)[0]  # (8, H, W)
    rgb = sharp[[4, 2, 1]].cpu().numpy().transpose(1, 2, 0)
    vis_rgb = np.zeros_like(rgb)
    for c in range(3):
        ch = rgb[:, :, c]
        valid = ch[ch > 0]
        if valid.size > 0:
            lo, hi = np.percentile(valid, (2, 98))
            vis_rgb[:, :, c] = np.clip((ch - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    gt_np = target[0, 0].cpu().numpy()
    prob_np = prob[0, 0].cpu().numpy()
    pred_np = (prob_np >= threshold).astype(np.float32)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(vis_rgb)
    axes[0].set_title(f"{city} — Chip {chip_id} (Pansharpened RGB)")

    axes[1].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(prob_np, cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("Predicted Probability")

    axes[3].imshow(vis_rgb)
    axes[3].imshow(pred_np, cmap="Reds", alpha=0.45)
    axes[3].set_title(f"Prediction Overlay (thr={threshold})")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def run_evaluation(
    exp_dir: str | Path,
    split: str = "test",
    checkpoint_name: str = "best_model.pt",
    save_vis: int = 0,
) -> dict[str, Any]:
    """Evaluate a trained experiment checkpoint on validation or test split."""
    exp_path = Path(exp_dir)
    cfg = load_config(exp_path / "config.yaml")
    ckpt_path = exp_path / checkpoint_name

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data_root = cfg["data"]["root_dir"]
    dataset = SpaceNet3FullChipDataset(data_root=data_root, split=split)

    inf_cfg = cfg.get("inference", {})
    window_size = int(inf_cfg.get("window_size", 256))
    stride = int(inf_cfg.get("stride", 192))
    window_batch_size = int(inf_cfg.get("window_batch_size", 16))
    threshold = float(inf_cfg.get("threshold", 0.50))

    meter = RoadSegmentationMeter(threshold=threshold)
    vis_dir = exp_path / f"predictions_{split}"
    if save_vis > 0:
        vis_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    for idx in range(len(dataset)):
        sample = dataset[idx]
        ms = sample["ms"].unsqueeze(0).to(device)
        pan = sample["pan"].unsqueeze(0).to(device)
        target = sample["mask"].unsqueeze(0).to(device)
        valid_mask = sample["valid_mask"].unsqueeze(0).to(device)
        city = sample["city"]
        chip_id = sample["chip_id"]

        probs = predict_full_chip_sliding_window(
            model=model,
            ms=ms,
            pan=pan,
            window_size=window_size,
            stride=stride,
            window_batch_size=window_batch_size,
        )
        meter.update(probs, target, valid_mask, cities=[city])

        if saved_count < save_vis and sample["valid_frac"] > 0.8:
            _save_prediction_figure(
                ms=ms,
                pan=pan,
                target=target,
                prob=probs,
                threshold=threshold,
                chip_id=chip_id,
                city=city,
                save_path=vis_dir / f"{city.lower().replace(' ', '_')}_{chip_id}.png",
            )
            saved_count += 1

    metrics = meter.compute()
    report = {
        "experiment": cfg.get("experiment_name", exp_path.name),
        "checkpoint": checkpoint_name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": split,
        "threshold": threshold,
        "metrics": metrics,
    }

    out_json = exp_path / f"eval_{split}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Evaluation Report: {report['experiment']} ({split}) ===")
    print(f"{'Region':<15} | {'IoU':>8} | {'F1':>8} | {'Precision':>9} | {'Recall':>8}")
    print("-" * 60)
    for region, vals in metrics.items():
        print(
            f"{region:<15} | {vals['iou']:>8.4f} | {vals['f1']:>8.4f} | "
            f"{vals['precision']:>9.4f} | {vals['recall']:>8.4f}"
        )
    print(f"\nSaved full metrics to {out_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SpaceNet 3 model.")
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        help="Path to experiment directory (e.g., models/exp01_baseline).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["validation", "test"],
        help="Dataset split to evaluate on.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model.pt",
        help="Checkpoint filename inside the experiment folder.",
    )
    parser.add_argument(
        "--save-vis",
        type=int,
        default=0,
        help="Number of sample prediction figures to save (0 to disable).",
    )
    args = parser.parse_args()
    run_evaluation(
        exp_dir=args.exp,
        split=args.split,
        checkpoint_name=args.checkpoint,
        save_vis=args.save_vis,
    )


if __name__ == "__main__":
    main()

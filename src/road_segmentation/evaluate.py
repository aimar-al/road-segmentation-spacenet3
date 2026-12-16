"""Evaluation script for trained SpaceNet 3 road segmentation models (single & ensemble)."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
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
    """Save a 4-panel visual comparison (RGB, Ground Truth, Probability, TP/FP/FN Error Map)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    sharp = pansharpen_gs_gpu(ms, pan)[0]  # (8, H, W)
    rgb = sharp[[4, 2, 1]].cpu().numpy().transpose(1, 2, 0)
    vis_rgb = np.zeros_like(rgb)
    for c in range(3):
        ch = rgb[:, :, c]
        valid = ch[ch > 0]
        if valid.size > 0:
            lo, hi = np.percentile(valid, (2, 98))
            vis_rgb[:, :, c] = np.clip((ch - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    gt_np = target[0, 0].cpu().numpy() > 0.5
    prob_np = prob[0, 0].cpu().numpy()
    pred_np = prob_np >= threshold
    valid_np = pan[0, 0].cpu().numpy() > 0

    tp = pred_np & gt_np & valid_np
    fp = pred_np & (~gt_np) & valid_np
    fn = (~pred_np) & gt_np & valid_np

    overlay = vis_rgb.copy()
    alpha = 0.55
    overlay[tp] = (1.0 - alpha) * overlay[tp] + alpha * np.array([0.1, 0.9, 0.2])
    overlay[fp] = (1.0 - alpha) * overlay[fp] + alpha * np.array([0.95, 0.15, 0.15])
    overlay[fn] = (1.0 - alpha) * overlay[fn] + alpha * np.array([0.15, 0.65, 1.0])

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(vis_rgb)
    axes[0].set_title(f"{city} — Chip {chip_id} (Pansharpened RGB)")

    axes[1].imshow(gt_np.astype(np.float32), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(prob_np, cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("Predicted Probability")

    axes[3].imshow(overlay)
    axes[3].set_title(f"TP / FP / FN Map (thr={threshold})")
    legend_handles = [
        Patch(facecolor=(0.1, 0.9, 0.2), label="TP (Correct)"),
        Patch(facecolor=(0.95, 0.15, 0.15), label="FP (False Road)"),
        Patch(facecolor=(0.15, 0.65, 1.0), label="FN (Missed Road)"),
    ]
    axes[3].legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.85)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def _predict_single_model_chip(
    model: torch.nn.Module,
    ms: torch.Tensor,
    pan: torch.Tensor,
    cfg: dict[str, Any],
    use_tta: bool = False,
) -> torch.Tensor:
    """Run sliding-window prediction on one chip, optionally with 4-view dihedral TTA."""
    inf_cfg = cfg.get("inference", {})
    band_indices = cfg.get("data", {}).get("band_indices", None)
    w_size = int(inf_cfg.get("window_size", 256))
    stride = int(inf_cfg.get("stride", 192))
    w_batch = int(inf_cfg.get("window_batch_size", 16))

    probs = predict_full_chip_sliding_window(
        model=model,
        ms=ms,
        pan=pan,
        window_size=w_size,
        stride=stride,
        window_batch_size=w_batch,
        band_indices=band_indices,
    )
    if not use_tta:
        return probs

    p_h = predict_full_chip_sliding_window(
        model=model,
        ms=torch.flip(ms, dims=[-1]),
        pan=torch.flip(pan, dims=[-1]),
        window_size=w_size,
        stride=stride,
        window_batch_size=w_batch,
        band_indices=band_indices,
    )
    probs = probs + torch.flip(p_h, dims=[-1])

    p_v = predict_full_chip_sliding_window(
        model=model,
        ms=torch.flip(ms, dims=[-2]),
        pan=torch.flip(pan, dims=[-2]),
        window_size=w_size,
        stride=stride,
        window_batch_size=w_batch,
        band_indices=band_indices,
    )
    probs = probs + torch.flip(p_v, dims=[-2])

    p_r90 = predict_full_chip_sliding_window(
        model=model,
        ms=torch.rot90(ms, k=1, dims=[-2, -1]),
        pan=torch.rot90(pan, k=1, dims=[-2, -1]),
        window_size=w_size,
        stride=stride,
        window_batch_size=w_batch,
        band_indices=band_indices,
    )
    probs = probs + torch.rot90(p_r90, k=-1, dims=[-2, -1])

    return probs / 4.0


@torch.no_grad()
def run_evaluation(
    exp_dir: str | Path,
    split: str = "test",
    checkpoint_name: str = "best_model.pt",
    vis_per_city: int = 2,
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
    threshold = float(inf_cfg.get("threshold", 0.50))

    meter = RoadSegmentationMeter(threshold=threshold)
    vis_dir = exp_path / f"predictions_{split}"
    if vis_per_city > 0:
        if vis_dir.exists():
            shutil.rmtree(vis_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)

    saved_per_city: dict[str, int] = defaultdict(int)
    for idx in range(len(dataset)):
        sample = dataset[idx]
        ms = sample["ms"].unsqueeze(0).to(device)
        pan = sample["pan"].unsqueeze(0).to(device)
        target = sample["mask"].unsqueeze(0).to(device)
        valid_mask = sample["valid_mask"].unsqueeze(0).to(device)
        city = sample["city"]
        chip_id = sample["chip_id"]

        probs = _predict_single_model_chip(model, ms, pan, cfg, use_tta=False)
        meter.update(probs, target, valid_mask, cities=[city])

        road_ratio = float(target.mean().item())
        if (
            saved_per_city[city] < vis_per_city
            and sample["valid_frac"] > 0.85
            and road_ratio > 0.02
        ):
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
            saved_per_city[city] += 1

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
    if vis_per_city > 0:
        print(f"Saved sample prediction figures per city: {dict(saved_per_city)} -> {vis_dir}")
    return report


@torch.no_grad()
def run_ensemble_evaluation(
    config_path: str | Path,
    split: str = "validation",
    vis_per_city: int = 2,
) -> dict[str, Any]:
    """Evaluate a weighted ensemble of trained models with optional TTA and threshold sweep."""
    cfg = load_config(config_path)
    out_dir = Path(cfg.get("output_dir", f"models/{cfg.get('experiment_name', 'ensemble')}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out_dir / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = []
    for member_cfg in cfg["ensemble"]["models"]:
        exp_path = Path(member_cfg["exp_dir"])
        ckpt_name = member_cfg.get("checkpoint", "best_model.pt")
        m_cfg = load_config(exp_path / "config.yaml")
        model = build_model(m_cfg).to(device)
        ckpt = torch.load(exp_path / ckpt_name, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        members.append({
            "name": exp_path.name,
            "weight": float(member_cfg["weight"]),
            "model": model,
            "cfg": m_cfg,
        })

    total_w = sum(m["weight"] for m in members)
    for m in members:
        m["weight"] /= total_w

    use_tta = bool(cfg["ensemble"].get("tta", True))
    thresholds = [float(t) for t in cfg["ensemble"].get("thresholds", [0.40, 0.45, 0.50])]
    data_root = cfg["data"]["root_dir"]
    dataset = SpaceNet3FullChipDataset(data_root=data_root, split=split)

    meters = {th: RoadSegmentationMeter(threshold=th) for th in thresholds}
    cached_vis = []

    print(f"Evaluating ensemble ({len(members)} models, TTA={use_tta}) on {len(dataset)} {split} chips...")
    for idx in range(len(dataset)):
        sample = dataset[idx]
        ms = sample["ms"].unsqueeze(0).to(device)
        pan = sample["pan"].unsqueeze(0).to(device)
        target = sample["mask"].unsqueeze(0).to(device)
        valid_mask = sample["valid_mask"].unsqueeze(0).to(device)
        city = sample["city"]
        chip_id = sample["chip_id"]

        ens_prob = None
        for m in members:
            p = _predict_single_model_chip(m["model"], ms, pan, m["cfg"], use_tta=use_tta)
            ens_prob = p * m["weight"] if ens_prob is None else ens_prob + p * m["weight"]

        for th, meter in meters.items():
            meter.update(ens_prob, target, valid_mask, cities=[city])

        road_ratio = float(target.mean().item())
        if sample["valid_frac"] > 0.85 and road_ratio > 0.02:
            cached_vis.append((ms.cpu(), pan.cpu(), target.cpu(), ens_prob.cpu(), city, chip_id))

    print(f"\n{'Threshold':>9} | {'Global IoU':>10} | {'Global F1':>9} | {'Precision':>9} | {'Recall':>8}")
    print("-" * 58)
    best_th = thresholds[0]
    best_iou = -1.0
    all_results = {}
    for th in thresholds:
        res = meters[th].compute()
        all_results[str(th)] = res
        g = res["global"]
        print(f"{th:9.2f} | {g['iou']:10.4f} | {g['f1']:9.4f} | {g['precision']:9.4f} | {g['recall']:8.4f}")
        if g["iou"] > best_iou:
            best_iou = g["iou"]
            best_th = th

    best_metrics = all_results[str(best_th)]
    if vis_per_city > 0:
        vis_dir = out_dir / f"predictions_{split}"
        if vis_dir.exists():
            shutil.rmtree(vis_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)
        saved_per_city: dict[str, int] = defaultdict(int)
        for ms_c, pan_c, tgt_c, prob_c, city, chip_id in cached_vis:
            if saved_per_city[city] < vis_per_city:
                _save_prediction_figure(
                    ms=ms_c.to(device),
                    pan=pan_c.to(device),
                    target=tgt_c.to(device),
                    prob=prob_c.to(device),
                    threshold=best_th,
                    chip_id=chip_id,
                    city=city,
                    save_path=vis_dir / f"{city.lower().replace(' ', '_')}_{chip_id}.png",
                )
                saved_per_city[city] += 1

    report = {
        "experiment": cfg.get("experiment_name", out_dir.name),
        "members": [{"name": m["name"], "weight": round(m["weight"], 4)} for m in members],
        "tta": use_tta,
        "split": split,
        "threshold": best_th,
        "metrics": best_metrics,
        "threshold_sweep": {k: v["global"] for k, v in all_results.items()},
    }

    out_json = out_dir / f"eval_{split}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Best Ensemble Report: {report['experiment']} ({split}, thr={best_th}) ===")
    print(f"{'Region':<15} | {'IoU':>8} | {'F1':>8} | {'Precision':>9} | {'Recall':>8}")
    print("-" * 60)
    for region, vals in best_metrics.items():
        print(
            f"{region:<15} | {vals['iou']:>8.4f} | {vals['f1']:>8.4f} | "
            f"{vals['precision']:>9.4f} | {vals['recall']:>8.4f}"
        )
    print(f"\nSaved full metrics to {out_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SpaceNet 3 model or ensemble.")
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Path to single experiment directory (e.g., models/exp01_baseline).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to ensemble YAML config (e.g., configs/exp08_ensemble_tta.yaml).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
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
        "--vis-per-city",
        type=int,
        default=2,
        help="Number of sample prediction figures to save per city (0 to disable).",
    )
    args = parser.parse_args()
    if args.config is not None:
        run_ensemble_evaluation(
            config_path=args.config,
            split=args.split,
            vis_per_city=args.vis_per_city,
        )
    elif args.exp is not None:
        run_evaluation(
            exp_dir=args.exp,
            split=args.split,
            checkpoint_name=args.checkpoint,
            vis_per_city=args.vis_per_city,
        )
    else:
        parser.error("Debes especificar --exp <ruta_modelo> o --config <ruta_yaml>.")


if __name__ == "__main__":
    main()

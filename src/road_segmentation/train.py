"""Training entrypoint for SpaceNet 3 road segmentation experiments."""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import (
    build_dataloaders,
    load_config,
    predict_full_chip_sliding_window,
    prepare_batch_gpu,
)
from .evaluate import run_evaluation
from .losses import build_loss
from .metrics import RoadSegmentationMeter
from .models import build_model
from .plot_history import plot_experiment_history


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """Instantiate optimizer from training config."""
    train_cfg = cfg["training"]
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg.get("learning_rate", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))

    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)

    raise ValueError(f"Unsupported optimizer: '{opt_name}'. Expected 'adamw', 'adam', or 'sgd'.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict[str, Any],
    total_cycles: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Instantiate learning rate scheduler from training config."""
    train_cfg = cfg["training"]
    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()

    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_cycles, eta_min=1e-6
        )
    if sched_name in {"none", "null", ""}:
        return None

    raise ValueError(f"Unsupported scheduler: '{sched_name}'. Expected 'cosine' or 'none'.")


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Evaluate full-chip sliding-window predictions across an entire split."""
    inf_cfg = cfg.get("inference", {})
    band_indices = cfg.get("data", {}).get("band_indices", None)
    window_size = int(inf_cfg.get("window_size", 256))
    stride = int(inf_cfg.get("stride", 192))
    window_batch_size = int(inf_cfg.get("window_batch_size", 16))
    threshold = float(inf_cfg.get("threshold", 0.50))

    meter = RoadSegmentationMeter(threshold=threshold)
    model.eval()

    for batch in loader:
        ms = batch["ms"].to(device, non_blocking=True)
        pan = batch["pan"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        valid_masks = batch["valid_mask"].to(device, non_blocking=True)
        cities = batch["city"]

        probs = predict_full_chip_sliding_window(
            model=model,
            ms=ms,
            pan=pan,
            window_size=window_size,
            stride=stride,
            window_batch_size=window_batch_size,
            band_indices=band_indices,
        )
        meter.update(probs, masks, valid_masks, cities=cities)

    return meter.compute()


def configure_differential_optimizer_and_freeze(
    model: torch.nn.Module,
    cfg: dict[str, Any],
) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter]]:
    """Build optimizer with differential encoder/decoder LR and freeze encoder body if configured."""
    train_cfg = cfg["training"]
    base_lr = float(train_cfg.get("learning_rate", 1e-3))
    encoder_lr = float(train_cfg.get("encoder_lr", base_lr))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    freeze_steps = int(train_cfg.get("freeze_encoder_steps", 0))

    # Si no se pide congelado ni LR diferencial, usamos build_optimizer estándar
    if freeze_steps <= 0 and encoder_lr == base_lr:
        return build_optimizer(model, cfg), []

    # Identificar la primera capa de entrada (conv1 en ResNet) para mantenerla entrenable
    # mientras se alinean los 8 canales multiespectrales con los filtros de ImageNet
    input_stem_names = {"conv1", "patch_embed1", "stem"}
    encoder_body_params = []
    head_and_stem_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            subname = name.split(".", 2)[1]
            if subname in input_stem_names:
                head_and_stem_params.append(param)
            else:
                encoder_body_params.append(param)
        else:
            head_and_stem_params.append(param)

    if freeze_steps > 0:
        for p in encoder_body_params:
            p.requires_grad = False

    param_groups = [
        {"params": head_and_stem_params, "lr": base_lr},
        {"params": encoder_body_params, "lr": encoder_lr},
    ]
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(param_groups, lr=base_lr, weight_decay=weight_decay)

    return optimizer, encoder_body_params


def save_config_snapshot(cfg: dict[str, Any], out_path: Path) -> None:
    """Save resolved config YAML to the experiment output directory."""
    import yaml

    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def run_training(config_path: str | Path) -> Path:
    """Execute training loop (either epoch-based or step-budget-based) from YAML config."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.get("output_dir", f"models/{cfg.get('experiment_name', 'exp')}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, out_dir / "config.yaml")

    loaders = build_dataloaders(cfg)
    train_loader = loaders["train"]
    model = build_model(cfg).to(device)
    criterion = build_loss(cfg).to(device)
    optimizer, frozen_encoder_params = configure_differential_optimizer_and_freeze(model, cfg)

    train_cfg = cfg["training"]
    band_indices = cfg.get("data", {}).get("band_indices", None)
    steps_per_epoch = len(train_loader)

    # Support step-budget training (max_steps) for fair cross-dataset comparisons
    max_steps_cfg = train_cfg.get("max_steps", None)
    if max_steps_cfg is not None:
        total_steps = int(max_steps_cfg)
        eval_every_steps = int(train_cfg.get("eval_every_steps", steps_per_epoch))
        step_scheduler_per_batch = True
        scheduler = build_scheduler(optimizer, cfg, total_cycles=total_steps)
    else:
        epochs = int(train_cfg.get("epochs", 25))
        total_steps = epochs * steps_per_epoch
        eval_every_steps = steps_per_epoch
        step_scheduler_per_batch = False
        scheduler = build_scheduler(optimizer, cfg, total_cycles=epochs)

    total_evals = math.ceil(total_steps / eval_every_steps)
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = (
        torch.amp.GradScaler(device.type, enabled=use_amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Experiment: {cfg.get('experiment_name', out_dir.name)} | Device: {device}")
    print(f"Architecture: {cfg['model']['architecture']} ({cfg['model']['encoder']}) | Trainable params: {n_params:,}")
    print(
        f"Train batches/epoch: {steps_per_epoch} | Total steps: {total_steps:,} | "
        f"Eval every: {eval_every_steps} steps ({total_evals} evals) | Val chips: {len(loaders['validation'])}"
    )

    history_path = out_dir / "history.csv"
    fieldnames = [
        "epoch",
        "step",
        "lr",
        "train_loss",
        "val_iou",
        "val_f1",
        "val_precision",
        "val_recall",
        "val_iou_vegas",
        "val_iou_paris",
        "val_iou_shanghai",
        "val_iou_khartoum",
        "epoch_sec",
    ]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    best_val_iou = -1.0
    global_step = 0
    eval_idx = 0
    window_loss_sum = 0.0
    window_steps = 0
    window_lr = optimizer.param_groups[0]["lr"]
    t_window_start = time.perf_counter()

    while global_step < total_steps:
        model.train()
        for batch in train_loader:
            if global_step >= total_steps:
                break

            if window_steps == 0:
                window_lr = optimizer.param_groups[0]["lr"]

            images, masks, valid_masks = prepare_batch_gpu(
                batch, device, band_indices=band_indices
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks, valid_masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if step_scheduler_per_batch and scheduler is not None:
                scheduler.step()

            window_loss_sum += float(loss.item())
            window_steps += 1
            global_step += 1

            freeze_steps = int(train_cfg.get("freeze_encoder_steps", 0))
            if freeze_steps > 0 and global_step == freeze_steps and frozen_encoder_params:
                for p in frozen_encoder_params:
                    p.requires_grad = True
                unfrozen_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(
                    f"[Step {global_step}] Encoder unfrozen! Active trainable params: {unfrozen_total:,} "
                    f"(encoder_lr={optimizer.param_groups[1]['lr']:.2e}, head_lr={optimizer.param_groups[0]['lr']:.2e})"
                )

            is_eval_point = (global_step % eval_every_steps == 0) or (global_step == total_steps)
            if is_eval_point:
                if not step_scheduler_per_batch and scheduler is not None:
                    scheduler.step()

                eval_idx += 1
                mean_train_loss = window_loss_sum / max(1, window_steps)
                val_metrics = evaluate_split(model, loaders["validation"], cfg, device)
                g = val_metrics["global"]
                elapsed = time.perf_counter() - t_window_start

                row = {
                    "epoch": eval_idx,
                    "step": global_step,
                    "lr": round(window_lr, 8),
                    "train_loss": round(mean_train_loss, 6),
                    "val_iou": g["iou"],
                    "val_f1": g["f1"],
                    "val_precision": g["precision"],
                    "val_recall": g["recall"],
                    "val_iou_vegas": val_metrics.get("Las Vegas", {}).get("iou", 0.0),
                    "val_iou_paris": val_metrics.get("Paris", {}).get("iou", 0.0),
                    "val_iou_shanghai": val_metrics.get("Shanghai", {}).get("iou", 0.0),
                    "val_iou_khartoum": val_metrics.get("Khartoum", {}).get("iou", 0.0),
                    "epoch_sec": round(elapsed, 2),
                }

                with history_path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writerow(row)

                checkpoint = {
                    "epoch": eval_idx,
                    "step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_iou": g["iou"],
                    "config": cfg,
                }
                torch.save(checkpoint, out_dir / "last_model.pt")

                is_best = g["iou"] > best_val_iou
                if is_best:
                    best_val_iou = g["iou"]
                    torch.save(checkpoint, out_dir / "best_model.pt")

                marker = " *BEST*" if is_best else ""
                print(
                    f"[Eval {eval_idx:02d}/{total_evals:02d} | Step {global_step:,}/{total_steps:,}] "
                    f"loss={mean_train_loss:.4f} | val_IoU={g['iou']:.4f} | val_F1={g['f1']:.4f} "
                    f"(Vegas={row['val_iou_vegas']:.3f}, Paris={row['val_iou_paris']:.3f}, "
                    f"Shanghai={row['val_iou_shanghai']:.3f}, Khartoum={row['val_iou_khartoum']:.3f}) "
                    f"| {elapsed:.1f}s{marker}"
                )

                window_loss_sum = 0.0
                window_steps = 0
                t_window_start = time.perf_counter()
                model.train()

    print(f"Training complete. Best validation IoU: {best_val_iou:.4f} -> saved in {out_dir}")
    plot_experiment_history(out_dir)
    run_evaluation(
        exp_dir=out_dir,
        split="validation",
        checkpoint_name="best_model.pt",
        vis_per_city=2,
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SpaceNet 3 road segmentation model.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML config (e.g., configs/exp01_baseline.yaml).",
    )
    args = parser.parse_args()
    run_training(args.config)


if __name__ == "__main__":
    main()

"""Loss functions for binary road segmentation with nodata pixel masking."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy and Soft Dice Loss with optional nodata masking."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_nodata: bool = True,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.ignore_nodata = ignore_nodata
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked BCE + Dice loss.

        Args:
            logits: Raw model output of shape (B, 1, H, W).
            targets: Binary ground-truth mask of shape (B, 1, H, W) in {0, 1}.
            valid_mask: Optional binary mask of shape (B, 1, H, W) where 1 = valid, 0 = nodata.
        """
        if self.ignore_nodata and valid_mask is not None:
            valid = valid_mask.float()
        else:
            valid = torch.ones_like(targets, dtype=torch.float32)

        # 1. Masked Binary Cross-Entropy
        bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        bce_loss = (bce_map * valid).sum() / valid.sum().clamp(min=1.0)

        # 2. Masked Soft Dice Loss (computed per image in batch and averaged)
        probs = torch.sigmoid(logits) * valid
        masked_targets = targets * valid

        intersection = (probs * masked_targets).sum(dim=(1, 2, 3))
        denominator = probs.sum(dim=(1, 2, 3)) + masked_targets.sum(dim=(1, 2, 3))
        dice_score = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def build_loss(cfg: dict[str, Any]) -> nn.Module:
    """Instantiate loss function from experiment config dictionary."""
    loss_cfg = cfg.get("loss", {})
    name = str(loss_cfg.get("name", "bce_dice")).lower()

    if name == "bce_dice":
        return MaskedBCEDiceLoss(
            bce_weight=float(loss_cfg.get("bce_weight", 0.5)),
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
            ignore_nodata=bool(loss_cfg.get("ignore_nodata", True)),
        )
    if name == "bce":
        return MaskedBCEDiceLoss(
            bce_weight=1.0,
            dice_weight=0.0,
            ignore_nodata=bool(loss_cfg.get("ignore_nodata", True)),
        )
    if name == "dice":
        return MaskedBCEDiceLoss(
            bce_weight=0.0,
            dice_weight=1.0,
            ignore_nodata=bool(loss_cfg.get("ignore_nodata", True)),
        )

    raise ValueError(f"Unsupported loss name: '{name}'. Expected 'bce_dice', 'bce', or 'dice'.")

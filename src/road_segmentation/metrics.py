"""Segmentation metrics (Global and Per-City IoU, Dice/F1, Precision, Recall)."""

from __future__ import annotations

from collections import defaultdict

import torch


class RoadSegmentationMeter:
    """Accumulates pixel-level confusion counts over valid pixels globally and per city."""

    def __init__(self, threshold: float = 0.50, eps: float = 1e-7) -> None:
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self._stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"tp": 0.0, "fp": 0.0, "fn": 0.0}
        )

    @torch.no_grad()
    def update(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        cities: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Accumulate batch predictions.

        Args:
            probs: Predicted probabilities in [0, 1] of shape (B, 1, H, W).
            targets: Binary ground truth of shape (B, 1, H, W).
            valid_mask: Optional binary mask of shape (B, 1, H, W) where 1 = valid.
            cities: Sequence of length B with city names (e.g. ['Las Vegas', ...]).
        """
        preds = (probs >= self.threshold).float()
        targs = (targets > 0.5).float()
        valid = valid_mask.float() if valid_mask is not None else torch.ones_like(targs)

        B = preds.shape[0]
        if cities is None:
            cities = ["unknown"] * B

        for i in range(B):
            p = preds[i] * valid[i]
            t = targs[i] * valid[i]

            tp = float((p * t).sum().item())
            fp = float((p * (1.0 - t)).sum().item())
            fn = float(((1.0 - p) * t).sum().item())

            city = str(cities[i])
            self._stats[city]["tp"] += tp
            self._stats[city]["fp"] += fp
            self._stats[city]["fn"] += fn

            self._stats["global"]["tp"] += tp
            self._stats["global"]["fp"] += fp
            self._stats["global"]["fn"] += fn

    def _compute_from_counts(self, tp: float, fp: float, fn: float) -> dict[str, float]:
        iou = tp / (tp + fp + fn + self.eps)
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + self.eps)
        precision = tp / (tp + fp + self.eps)
        recall = tp / (tp + fn + self.eps)
        return {
            "iou": round(iou, 6),
            "f1": round(f1, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
        }

    def compute(self) -> dict[str, dict[str, float]]:
        """Return metrics dictionary with 'global' and one entry per evaluated city."""
        results: dict[str, dict[str, float]] = {}
        g = self._stats["global"]
        results["global"] = self._compute_from_counts(g["tp"], g["fp"], g["fn"])

        for key in sorted(k for k in self._stats if k != "global"):
            c = self._stats[key]
            results[key] = self._compute_from_counts(c["tp"], c["fp"], c["fn"])

        return results

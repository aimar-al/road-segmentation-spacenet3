"""PyTorch Dataset, DataLoader, GPU VRAM Cache, Gram-Schmidt Pansharpening, and Inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Precomputed on valid training pixels (pan > 0) after Gram-Schmidt pansharpening.
# Band order: [Coastal, Blue, Green, Yellow, Red, RedEdge, NIR1, NIR2]
NORM_STATS: dict[str, list[float]] = {
    "p1": [163.1734, 215.9750, 205.3557, 97.5472, 89.5959, 82.3370, 105.5256, 55.4072],
    "p99": [571.7038, 850.7857, 1277.7093, 1236.7431, 1083.9529, 1089.1038, 1225.6815, 859.2734],
    "mean": [308.6933, 371.0528, 485.0195, 448.4375, 360.3746, 451.8875, 534.2163, 407.1869],
    "std": [90.4485, 123.2797, 209.4745, 255.2049, 205.8586, 228.0784, 236.3501, 201.0108],
}

SCALE_FACTOR = 4  # PAN (0.31 m) vs. MS (1.24 m) spatial ratio


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML configuration file."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load configs. Run: uv add pyyaml") from exc

    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _can_cache_on_vram(min_free_gb: float = 24.0) -> bool:
    """Check if CUDA is available and has enough free VRAM for dataset caching."""
    if not torch.cuda.is_available():
        return False
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
        return free_gb >= min_free_gb
    except Exception:
        return False


@torch.no_grad()
def pansharpen_gs_gpu(
    ms: torch.Tensor,
    pan: torch.Tensor,
    eps: float = 1e-6,
    reg: float = 1e-3,
) -> torch.Tensor:
    """Vectorized Gram-Schmidt pansharpening on GPU/tensor device.

    Args:
        ms: Multispectral tensor of shape (B, 8, h, w), float32.
        pan: Panchromatic tensor of shape (B, 1, H, W), float32, where H = 4*h, W = 4*w.
        eps: Numerical stability constant for variance division.
        reg: Ridge regularization for the 8x8 linear regression solve.

    Returns:
        Pansharpened tensor of shape (B, 8, H, W), float32, with nodata (pan == 0) zeroed out.
    """
    B, C, _, _ = ms.shape
    _, _, H, W = pan.shape

    ms_up = F.interpolate(ms, size=(H, W), mode="bilinear", align_corners=False)
    valid = (pan > 0).float()

    # Solve linear regression weights per batch item on valid pixels: X @ w ~ y
    X = (ms_up * valid).flatten(2).transpose(1, 2)  # (B, H*W, C)
    y = (pan * valid).flatten(2).transpose(1, 2)  # (B, H*W, 1)

    eye = torch.eye(C, device=ms.device, dtype=ms.dtype).unsqueeze(0)
    XtX = torch.bmm(X.transpose(1, 2), X) + reg * eye
    Xty = torch.bmm(X.transpose(1, 2), y)
    weights = torch.linalg.solve(XtX, Xty)  # (B, C, 1)

    pan_low = torch.bmm(X, weights).transpose(1, 2).view(B, 1, H, W)
    detail = pan - pan_low

    n_val = valid.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    mean_ms = (ms_up * valid).sum(dim=(2, 3), keepdim=True) / n_val
    mean_pl = (pan_low * valid).sum(dim=(2, 3), keepdim=True) / n_val

    d_ms = (ms_up - mean_ms) * valid
    d_pl = (pan_low - mean_pl) * valid
    gains = (d_ms * d_pl).sum(dim=(2, 3), keepdim=True) / (
        (d_pl * d_pl).sum(dim=(2, 3), keepdim=True) + eps
    )

    return (ms_up + gains * detail).clamp(min=0.0) * valid


@torch.no_grad()
def normalize_batch_gpu(
    images: torch.Tensor,
    valid_mask: torch.Tensor,
    stats: dict[str, list[float]] = NORM_STATS,
    band_indices: list[int] | None = None,
) -> torch.Tensor:
    """Apply per-band [P1, P99] clipping and Z-score normalization, zeroing nodata pixels."""
    if valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)

    if band_indices is not None:
        images = images[:, band_indices, :, :]
        p1_vals = [stats["p1"][i] for i in band_indices]
        p99_vals = [stats["p99"][i] for i in band_indices]
        mean_vals = [stats["mean"][i] for i in band_indices]
        std_vals = [stats["std"][i] for i in band_indices]
    else:
        p1_vals = stats["p1"]
        p99_vals = stats["p99"]
        mean_vals = stats["mean"]
        std_vals = stats["std"]

    device = images.device
    dtype = images.dtype
    p1 = torch.tensor(p1_vals, device=device, dtype=dtype).view(1, -1, 1, 1)
    p99 = torch.tensor(p99_vals, device=device, dtype=dtype).view(1, -1, 1, 1)
    mean = torch.tensor(mean_vals, device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.tensor(std_vals, device=device, dtype=dtype).view(1, -1, 1, 1)

    normed = (images.clamp(min=p1, max=p99) - mean) / std
    return normed * valid_mask


@torch.no_grad()
def prepare_batch_gpu(
    batch: dict[str, Any],
    device: torch.device,
    stats: dict[str, list[float]] = NORM_STATS,
    band_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move a raw batch to GPU (no-op if already cached in VRAM) and run pansharp + norm."""
    ms = batch["ms"].to(device, dtype=torch.float32, non_blocking=True)
    pan = batch["pan"].to(device, dtype=torch.float32, non_blocking=True)
    masks = batch["mask"].to(device, dtype=torch.float32, non_blocking=True)
    valid_masks = batch["valid_mask"].to(device, dtype=torch.float32, non_blocking=True)

    sharp = pansharpen_gs_gpu(ms, pan)
    images = normalize_batch_gpu(sharp, valid_masks, stats=stats, band_indices=band_indices)
    return images, masks, valid_masks


def _apply_d4_augmentation(
    ms: np.ndarray,
    pan: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply identical random dihedral D4 geometric transforms on NumPy arrays."""
    k = int(rng.integers(0, 4))
    if k > 0:
        ms = np.rot90(ms, k=k, axes=(-2, -1))
        pan = np.rot90(pan, k=k, axes=(-2, -1))
        mask = np.rot90(mask, k=k, axes=(-2, -1))
        valid = np.rot90(valid, k=k, axes=(-2, -1))

    if rng.random() < 0.5:
        ms = np.flip(ms, axis=-1)
        pan = np.flip(pan, axis=-1)
        mask = np.flip(mask, axis=-1)
        valid = np.flip(valid, axis=-1)

    if rng.random() < 0.5:
        ms = np.flip(ms, axis=-2)
        pan = np.flip(pan, axis=-2)
        mask = np.flip(mask, axis=-2)
        valid = np.flip(valid, axis=-2)

    return (
        np.ascontiguousarray(ms),
        np.ascontiguousarray(pan),
        np.ascontiguousarray(mask),
        np.ascontiguousarray(valid),
    )


def _apply_d4_augmentation_torch(
    ms: torch.Tensor,
    pan: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply identical random dihedral D4 geometric transforms on PyTorch tensors (CPU/GPU)."""
    k = int(rng.integers(0, 4))
    if k > 0:
        ms = torch.rot90(ms, k=k, dims=(-2, -1))
        pan = torch.rot90(pan, k=k, dims=(-2, -1))
        mask = torch.rot90(mask, k=k, dims=(-2, -1))
        valid = torch.rot90(valid, k=k, dims=(-2, -1))

    if rng.random() < 0.5:
        ms = torch.flip(ms, dims=[-1])
        pan = torch.flip(pan, dims=[-1])
        mask = torch.flip(mask, dims=[-1])
        valid = torch.flip(valid, dims=[-1])

    if rng.random() < 0.5:
        ms = torch.flip(ms, dims=[-2])
        pan = torch.flip(pan, dims=[-2])
        mask = torch.flip(mask, dims=[-2])
        valid = torch.flip(valid, dims=[-2])

    return ms.contiguous(), pan.contiguous(), mask.contiguous(), valid.contiguous()


class SpaceNet3PatchDataset(Dataset):
    """Training dataset extracting aligned 256x256 random crops (with optional VRAM cache)."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        patch_size: int = 256,
        patches_per_chip: int = 4,
        p_road: float = 0.70,
        min_valid_ratio: float = 0.50,
        augment: bool = True,
        max_tries: int = 25,
        seed: int = 42,
        cache_vram: bool = False,
        min_free_vram_gb: float = 24.0,
    ) -> None:
        if patch_size % SCALE_FACTOR != 0:
            raise ValueError(f"patch_size ({patch_size}) must be divisible by {SCALE_FACTOR}.")

        self.data_root = Path(data_root)
        self.data_dir = self.data_root / "DATA"
        self.split = split
        self.patch_size = patch_size
        self.ms_patch_size = patch_size // SCALE_FACTOR
        self.patches_per_chip = patches_per_chip
        self.p_road = p_road
        self.min_valid_ratio = min_valid_ratio
        self.augment = augment
        self.max_tries = max_tries
        self.base_seed = seed
        self._call_counts: dict[int, int] = {}

        meta_path = self.data_root / "METADATA" / "sample.parquet"
        df = pd.read_parquet(meta_path)
        self.df = df[df["ml:split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No samples found for split='{split}' in {meta_path}.")

        self.is_cached = False
        self._vram_cache: list[dict[str, Any]] = []

        if cache_vram:
            if _can_cache_on_vram(min_free_gb=min_free_vram_gb):
                t0 = time.perf_counter()
                device = torch.device("cuda")
                total_bytes = 0
                for chip_idx in range(len(self.df)):
                    row = self.df.iloc[chip_idx]
                    sample_dir = self.data_dir / str(row["internal:relative_path"])

                    pan_np = tifffile.imread(sample_dir / "pan.tif")
                    ms_np = tifffile.imread(sample_dir / "ms.tif")
                    roads_np = tifffile.imread(sample_dir / "roads.tif")

                    pan_t = torch.from_numpy(pan_np.astype(np.int32)).to(device)
                    ms_t = torch.from_numpy(ms_np.astype(np.int32)).to(device)
                    roads_t = torch.from_numpy((roads_np > 0).astype(np.uint8)).to(device)

                    road_coords = (
                        torch.nonzero((roads_t > 0) & (pan_t > 0), as_tuple=False)
                        if self.p_road > 0.0
                        else None
                    )
                    valid_coords = torch.nonzero(pan_t > 0, as_tuple=False)

                    total_bytes += (
                        pan_t.numel() * pan_t.element_size()
                        + ms_t.numel() * ms_t.element_size()
                        + roads_t.numel() * roads_t.element_size()
                    )
                    self._vram_cache.append(
                        {
                            "pan": pan_t,
                            "ms": ms_t,
                            "roads": roads_t,
                            "road_coords": road_coords,
                            "valid_coords": valid_coords,
                            "city": str(row["ml:city"]),
                            "chip_id": str(row["internal:relative_path"]),
                        }
                    )
                self.is_cached = True
                elapsed = time.perf_counter() - t0
                print(
                    f"[VRAM Cache] Loaded '{split}' ({len(self._vram_cache)} chips, "
                    f"{total_bytes / (1024**3):.2f} GB) onto GPU in {elapsed:.1f}s"
                )
            else:
                print(
                    f"[VRAM Cache] Skipped for '{split}' (CUDA unavailable or < {min_free_vram_gb:.0f} GB free VRAM); "
                    "falling back to disk."
                )
            self._call_counts: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.df) * self.patches_per_chip

    def _get_rng(self, idx: int) -> np.random.Generator:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        count = self._call_counts.get(idx, 0)
        self._call_counts[idx] = count + 1
        return np.random.default_rng(
            self.base_seed + idx * 1009 + count * 7919 + worker_id * 9176
        )

    def _sample_aligned_coords(
        self,
        mask: np.ndarray,
        valid_mask: np.ndarray,
        ms_h: int,
        ms_w: int,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        max_r_ms = ms_h - self.ms_patch_size
        max_c_ms = ms_w - self.ms_patch_size
        jitter_limit = self.patch_size // 3

        road_coords = (
            np.argwhere((mask > 0) & valid_mask) if self.p_road > 0.0 else np.empty((0, 2))
        )

        for _ in range(self.max_tries):
            if len(road_coords) > 0 and rng.random() < self.p_road:
                cy, cx = road_coords[int(rng.integers(len(road_coords)))]
                jy = int(rng.integers(-jitter_limit, jitter_limit + 1))
                jx = int(rng.integers(-jitter_limit, jitter_limit + 1))
                r_ms = int(np.clip((cy - self.patch_size // 2 + jy) // SCALE_FACTOR, 0, max_r_ms))
                c_ms = int(np.clip((cx - self.patch_size // 2 + jx) // SCALE_FACTOR, 0, max_c_ms))
            else:
                r_ms = int(rng.integers(0, max_r_ms + 1))
                c_ms = int(rng.integers(0, max_c_ms + 1))

            r0 = r_ms * SCALE_FACTOR
            c0 = c_ms * SCALE_FACTOR
            patch_valid = valid_mask[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size]
            if patch_valid.mean() >= self.min_valid_ratio:
                return r_ms, c_ms

        valid_coords = np.argwhere(valid_mask)
        if len(valid_coords) > 0:
            cy, cx = valid_coords[int(rng.integers(len(valid_coords)))]
            r_ms = int(np.clip((cy - self.patch_size // 2) // SCALE_FACTOR, 0, max_r_ms))
            c_ms = int(np.clip((cx - self.patch_size // 2) // SCALE_FACTOR, 0, max_c_ms))
            return r_ms, c_ms

        return 0, 0

    def _sample_aligned_coords_gpu(
        self,
        pan_t: torch.Tensor,
        road_coords: torch.Tensor | None,
        valid_coords: torch.Tensor,
        ms_h: int,
        ms_w: int,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        max_r_ms = ms_h - self.ms_patch_size
        max_c_ms = ms_w - self.ms_patch_size
        jitter_limit = self.patch_size // 3
        n_roads = int(road_coords.shape[0]) if road_coords is not None else 0

        for _ in range(self.max_tries):
            if n_roads > 0 and rng.random() < self.p_road:
                coord = road_coords[int(rng.integers(n_roads))]
                cy, cx = int(coord[0].item()), int(coord[1].item())
                jy = int(rng.integers(-jitter_limit, jitter_limit + 1))
                jx = int(rng.integers(-jitter_limit, jitter_limit + 1))
                r_ms = int(np.clip((cy - self.patch_size // 2 + jy) // SCALE_FACTOR, 0, max_r_ms))
                c_ms = int(np.clip((cx - self.patch_size // 2 + jx) // SCALE_FACTOR, 0, max_c_ms))
            else:
                r_ms = int(rng.integers(0, max_r_ms + 1))
                c_ms = int(rng.integers(0, max_c_ms + 1))

            r0 = r_ms * SCALE_FACTOR
            c0 = c_ms * SCALE_FACTOR
            patch_pan = pan_t[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size]
            valid_ratio = float((patch_pan > 0).float().mean().item())
            if valid_ratio >= self.min_valid_ratio:
                return r_ms, c_ms

        n_valid = int(valid_coords.shape[0])
        if n_valid > 0:
            coord = valid_coords[int(rng.integers(n_valid))]
            cy, cx = int(coord[0].item()), int(coord[1].item())
            r_ms = int(np.clip((cy - self.patch_size // 2) // SCALE_FACTOR, 0, max_r_ms))
            c_ms = int(np.clip((cx - self.patch_size // 2) // SCALE_FACTOR, 0, max_c_ms))
            return r_ms, c_ms

        return 0, 0

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = self._get_rng(idx)
        chip_idx = idx // self.patches_per_chip

        if self.is_cached:
            item = self._vram_cache[chip_idx]
            pan_t = item["pan"]
            ms_t = item["ms"]
            roads_t = item["roads"]

            r_ms, c_ms = self._sample_aligned_coords_gpu(
                pan_t=pan_t,
                road_coords=item["road_coords"],
                valid_coords=item["valid_coords"],
                ms_h=ms_t.shape[1],
                ms_w=ms_t.shape[2],
                rng=rng,
            )

            r0 = r_ms * SCALE_FACTOR
            c0 = c_ms * SCALE_FACTOR

            ms_crop = ms_t[:, r_ms : r_ms + self.ms_patch_size, c_ms : c_ms + self.ms_patch_size].float()
            pan_crop = pan_t[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size].float()
            mask_crop = roads_t[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size].float()
            valid_crop = (pan_crop > 0).float()

            if self.augment:
                ms_crop, pan_crop, mask_crop, valid_crop = _apply_d4_augmentation_torch(
                    ms_crop, pan_crop, mask_crop, valid_crop, rng
                )

            return {
                "ms": ms_crop,
                "pan": pan_crop.unsqueeze(0),
                "mask": mask_crop.unsqueeze(0),
                "valid_mask": valid_crop.unsqueeze(0),
                "city": item["city"],
                "chip_id": item["chip_id"],
            }

        row = self.df.iloc[chip_idx]
        sample_dir = self.data_dir / str(row["internal:relative_path"])

        pan = tifffile.imread(sample_dir / "pan.tif")      # (H, W) uint16
        ms = tifffile.imread(sample_dir / "ms.tif")        # (8, h, w) uint16
        roads = tifffile.imread(sample_dir / "roads.tif")  # (H, W) uint8

        valid_mask = pan > 0
        r_ms, c_ms = self._sample_aligned_coords(
            mask=roads,
            valid_mask=valid_mask,
            ms_h=ms.shape[1],
            ms_w=ms.shape[2],
            rng=rng,
        )

        r0 = r_ms * SCALE_FACTOR
        c0 = c_ms * SCALE_FACTOR

        ms_crop_np = ms[:, r_ms : r_ms + self.ms_patch_size, c_ms : c_ms + self.ms_patch_size]
        pan_crop_np = pan[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size]
        mask_crop_np = (roads[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size] > 0).astype(
            np.float32
        )
        valid_crop_np = valid_mask[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size].astype(
            np.float32
        )

        if self.augment:
            ms_crop_np, pan_crop_np, mask_crop_np, valid_crop_np = _apply_d4_augmentation(
                ms_crop_np, pan_crop_np, mask_crop_np, valid_crop_np, rng
            )

        return {
            "ms": torch.from_numpy(ms_crop_np.astype(np.float32)),
            "pan": torch.from_numpy(pan_crop_np[None, ...].astype(np.float32)),
            "mask": torch.from_numpy(mask_crop_np[None, ...]),
            "valid_mask": torch.from_numpy(valid_crop_np[None, ...]),
            "city": str(row["ml:city"]),
            "chip_id": str(row["internal:relative_path"]),
        }


class SpaceNet3GridDataset(Dataset):
    """Training dataset extracting deterministic overlapping grid crops over each chip."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        patch_size: int = 256,
        stride: int = 192,
        min_valid_ratio: float = 0.50,
        augment: bool = True,
        seed: int = 42,
        cache_vram: bool = False,
        min_free_vram_gb: float = 24.0,
    ) -> None:
        if patch_size % SCALE_FACTOR != 0 or stride % SCALE_FACTOR != 0:
            raise ValueError(f"patch_size and stride must be divisible by {SCALE_FACTOR}.")

        self.data_root = Path(data_root)
        self.data_dir = self.data_root / "DATA"
        self.split = split
        self.patch_size = patch_size
        self.stride = stride
        self.ms_patch_size = patch_size // SCALE_FACTOR
        self.min_valid_ratio = min_valid_ratio
        self.augment = augment
        self.base_seed = seed

        meta_path = self.data_root / "METADATA" / "sample.parquet"
        df = pd.read_parquet(meta_path)
        self.df = df[df["ml:split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No samples found for split='{split}' in {meta_path}.")

        self.is_cached = bool(cache_vram and _can_cache_on_vram(min_free_gb=min_free_vram_gb))
        self._vram_cache: list[dict[str, Any]] = []
        self.grid_index: list[tuple[int, int, int]] = []

        t0 = time.perf_counter()
        device = torch.device("cuda") if self.is_cached else torch.device("cpu")
        total_bytes = 0

        for chip_idx in range(len(self.df)):
            row = self.df.iloc[chip_idx]
            sample_dir = self.data_dir / str(row["internal:relative_path"])
            pan = tifffile.imread(sample_dir / "pan.tif")
            valid_mask = pan > 0
            H, W = pan.shape

            r_starts = _compute_window_starts(H, self.patch_size, self.stride)
            c_starts = _compute_window_starts(W, self.patch_size, self.stride)

            for r0 in r_starts:
                for c0 in c_starts:
                    patch_valid = valid_mask[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size]
                    if patch_valid.mean() >= self.min_valid_ratio:
                        self.grid_index.append((chip_idx, r0 // SCALE_FACTOR, c0 // SCALE_FACTOR))

            if self.is_cached:
                ms = tifffile.imread(sample_dir / "ms.tif")
                roads = tifffile.imread(sample_dir / "roads.tif")
                pan_t = torch.from_numpy(pan.astype(np.int32)).to(device)
                ms_t = torch.from_numpy(ms.astype(np.int32)).to(device)
                roads_t = torch.from_numpy((roads > 0).astype(np.uint8)).to(device)
                total_bytes += (
                    pan_t.numel() * pan_t.element_size()
                    + ms_t.numel() * ms_t.element_size()
                    + roads_t.numel() * roads_t.element_size()
                )
                self._vram_cache.append(
                    {
                        "pan": pan_t,
                        "ms": ms_t,
                        "roads": roads_t,
                        "city": str(row["ml:city"]),
                        "chip_id": str(row["internal:relative_path"]),
                    }
                )

        self._call_counts: dict[int, int] = {}
        avg_per_chip = len(self.grid_index) / max(1, len(self.df))
        cache_msg = (
            f" | VRAM cached ({total_bytes / (1024**3):.2f} GB in {time.perf_counter() - t0:.1f}s)"
            if self.is_cached
            else ""
        )
        print(
            f"[GridDataset] split='{split}' | chips={len(self.df)} | "
            f"patch={self.patch_size}, stride={self.stride} | "
            f"valid_patches={len(self.grid_index):,} (avg {avg_per_chip:.1f}/chip){cache_msg}"
        )

    def __len__(self) -> int:
        return len(self.grid_index)

    def _get_rng(self, idx: int) -> np.random.Generator:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        count = self._call_counts.get(idx, 0)
        self._call_counts[idx] = count + 1
        return np.random.default_rng(
            self.base_seed + idx * 1009 + count * 7919 + worker_id * 9176
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = self._get_rng(idx)
        chip_idx, r_ms, c_ms = self.grid_index[idx]
        r0 = r_ms * SCALE_FACTOR
        c0 = c_ms * SCALE_FACTOR

        if self.is_cached:
            item = self._vram_cache[chip_idx]
            ms_crop = item["ms"][:, r_ms : r_ms + self.ms_patch_size, c_ms : c_ms + self.ms_patch_size].float()
            pan_crop = item["pan"][r0 : r0 + self.patch_size, c0 : c0 + self.patch_size].float()
            mask_crop = item["roads"][r0 : r0 + self.patch_size, c0 : c0 + self.patch_size].float()
            valid_crop = (pan_crop > 0).float()

            if self.augment:
                ms_crop, pan_crop, mask_crop, valid_crop = _apply_d4_augmentation_torch(
                    ms_crop, pan_crop, mask_crop, valid_crop, rng
                )

            return {
                "ms": ms_crop,
                "pan": pan_crop.unsqueeze(0),
                "mask": mask_crop.unsqueeze(0),
                "valid_mask": valid_crop.unsqueeze(0),
                "city": item["city"],
                "chip_id": item["chip_id"],
            }

        row = self.df.iloc[chip_idx]
        sample_dir = self.data_dir / str(row["internal:relative_path"])

        pan = tifffile.imread(sample_dir / "pan.tif")
        ms = tifffile.imread(sample_dir / "ms.tif")
        roads = tifffile.imread(sample_dir / "roads.tif")

        ms_crop_np = ms[:, r_ms : r_ms + self.ms_patch_size, c_ms : c_ms + self.ms_patch_size]
        pan_crop_np = pan[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size]
        mask_crop_np = (roads[r0 : r0 + self.patch_size, c0 : c0 + self.patch_size] > 0).astype(
            np.float32
        )
        valid_crop_np = (pan_crop_np > 0).astype(np.float32)

        if self.augment:
            ms_crop_np, pan_crop_np, mask_crop_np, valid_crop_np = _apply_d4_augmentation(
                ms_crop_np, pan_crop_np, mask_crop_np, valid_crop_np, rng
            )

        return {
            "ms": torch.from_numpy(ms_crop_np.astype(np.float32)),
            "pan": torch.from_numpy(pan_crop_np[None, ...].astype(np.float32)),
            "mask": torch.from_numpy(mask_crop_np[None, ...]),
            "valid_mask": torch.from_numpy(valid_crop_np[None, ...]),
            "city": str(row["ml:city"]),
            "chip_id": str(row["internal:relative_path"]),
        }


class SpaceNet3FullChipDataset(Dataset):
    """Evaluation dataset returning full chips (any HxW resolution) for sliding-window inference."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "validation",
        cache_vram: bool = False,
        min_free_vram_gb: float = 12.0,
    ) -> None:
        self.data_root = Path(data_root)
        self.data_dir = self.data_root / "DATA"
        self.split = split

        meta_path = self.data_root / "METADATA" / "sample.parquet"
        df = pd.read_parquet(meta_path)
        self.df = df[df["ml:split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No samples found for split='{split}' in {meta_path}.")

        self.is_cached = False
        self._vram_cache: list[dict[str, Any]] = []

        if cache_vram and _can_cache_on_vram(min_free_gb=min_free_vram_gb):
            t0 = time.perf_counter()
            device = torch.device("cuda")
            total_bytes = 0
            for idx in range(len(self.df)):
                row = self.df.iloc[idx]
                sample_dir = self.data_dir / str(row["internal:relative_path"])

                pan = tifffile.imread(sample_dir / "pan.tif")
                ms = tifffile.imread(sample_dir / "ms.tif")
                roads = tifffile.imread(sample_dir / "roads.tif")

                pan_t = torch.from_numpy(pan.astype(np.int32)).to(device)
                ms_t = torch.from_numpy(ms.astype(np.int32)).to(device)
                roads_t = torch.from_numpy((roads > 0).astype(np.uint8)).to(device)

                total_bytes += (
                    pan_t.numel() * pan_t.element_size()
                    + ms_t.numel() * ms_t.element_size()
                    + roads_t.numel() * roads_t.element_size()
                )
                self._vram_cache.append(
                    {
                        "ms": ms_t,
                        "pan": pan_t,
                        "roads": roads_t,
                        "city": str(row["ml:city"]),
                        "chip_id": str(row["internal:relative_path"]),
                        "valid_frac": float(row["ml:valid_frac"]),
                    }
                )
            self.is_cached = True
            print(
                f"[VRAM Cache] Loaded '{split}' ({len(self._vram_cache)} chips, "
                f"{total_bytes / (1024**3):.2f} GB) onto GPU in {time.perf_counter() - t0:.1f}s"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.is_cached:
            item = self._vram_cache[idx]
            pan_f = item["pan"].float()
            return {
                "ms": item["ms"].float(),
                "pan": pan_f.unsqueeze(0),
                "mask": item["roads"].float().unsqueeze(0),
                "valid_mask": (pan_f > 0).float().unsqueeze(0),
                "city": item["city"],
                "chip_id": item["chip_id"],
                "valid_frac": item["valid_frac"],
            }

        row = self.df.iloc[idx]
        sample_dir = self.data_dir / str(row["internal:relative_path"])

        pan = tifffile.imread(sample_dir / "pan.tif")      # (H, W) uint16
        ms = tifffile.imread(sample_dir / "ms.tif")        # (8, h, w) uint16
        roads = tifffile.imread(sample_dir / "roads.tif")  # (H, W) uint8

        mask = (roads > 0).astype(np.float32)
        valid_mask = (pan > 0).astype(np.float32)

        return {
            "ms": torch.from_numpy(ms.astype(np.float32)),
            "pan": torch.from_numpy(pan[None, ...].astype(np.float32)),
            "mask": torch.from_numpy(mask[None, ...]),
            "valid_mask": torch.from_numpy(valid_mask[None, ...]),
            "city": str(row["ml:city"]),
            "chip_id": str(row["internal:relative_path"]),
            "valid_frac": float(row["ml:valid_frac"]),
        }


def _compute_window_starts(total_len: int, window_size: int, stride: int) -> list[int]:
    """Generate 1D window start indices aligned to 4-pixel multiples, covering borders cleanly."""
    if total_len <= window_size:
        return [0]

    starts = list(range(0, total_len - window_size + 1, stride))
    last_start = ((total_len - window_size) // SCALE_FACTOR) * SCALE_FACTOR
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


@torch.no_grad()
def predict_full_chip_sliding_window(
    model: nn.Module,
    ms: torch.Tensor,
    pan: torch.Tensor,
    window_size: int = 256,
    stride: int = 192,
    window_batch_size: int = 16,
    stats: dict[str, list[float]] = NORM_STATS,
    band_indices: list[int] | None = None,
) -> torch.Tensor:
    """Run overlapping sliding-window inference on a full chip of arbitrary (H, W) size."""
    if window_size % SCALE_FACTOR != 0 or stride % SCALE_FACTOR != 0:
        raise ValueError(f"window_size and stride must be divisible by {SCALE_FACTOR}.")

    _, _, H, W = pan.shape
    device = pan.device
    ms_win_size = window_size // SCALE_FACTOR

    r_starts = _compute_window_starts(H, window_size, stride)
    c_starts = _compute_window_starts(W, window_size, stride)
    coords = [(r, c) for r in r_starts for c in c_starts]

    prob_sum = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)
    weight_sum = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)

    model.eval()
    for start_idx in range(0, len(coords), window_batch_size):
        batch_coords = coords[start_idx : start_idx + window_batch_size]
        ms_wins = []
        pan_wins = []
        val_wins = []

        for r0, c0 in batch_coords:
            r_ms = r0 // SCALE_FACTOR
            c_ms = c0 // SCALE_FACTOR
            ms_w = ms[:, :, r_ms : r_ms + ms_win_size, c_ms : c_ms + ms_win_size]
            pan_w = pan[:, :, r0 : r0 + window_size, c0 : c0 + window_size]
            ms_wins.append(ms_w)
            pan_wins.append(pan_w)
            val_wins.append((pan_w > 0).float())

        ms_batch = torch.cat(ms_wins, dim=0)
        pan_batch = torch.cat(pan_wins, dim=0)
        val_batch = torch.cat(val_wins, dim=0)

        sharp_batch = pansharpen_gs_gpu(ms_batch, pan_batch)
        norm_batch = normalize_batch_gpu(
            sharp_batch, val_batch, stats=stats, band_indices=band_indices
        )
        probs = torch.sigmoid(model(norm_batch))

        for i, (r0, c0) in enumerate(batch_coords):
            prob_sum[:, :, r0 : r0 + window_size, c0 : c0 + window_size] += probs[i : i + 1]
            weight_sum[:, :, r0 : r0 + window_size, c0 : c0 + window_size] += 1.0

    valid_full = (pan > 0).float()
    return (prob_sum / weight_sum.clamp(min=1.0)) * valid_full


def build_dataloaders(cfg: dict[str, Any]) -> dict[str, DataLoader]:
    """Instantiate train, validation, and test DataLoaders from a config dictionary."""
    data_cfg = cfg["data"]
    loader_cfg = cfg["dataloader"]

    data_root = Path(data_cfg["root_dir"])
    patch_size = int(data_cfg.get("patch_size", 256))
    num_workers = int(loader_cfg.get("num_workers", 4))
    pin_memory = bool(loader_cfg.get("pin_memory", True))
    cache_vram = bool(loader_cfg.get("cache_vram", True))
    seed = int(cfg.get("seed", 42))

    sampling_mode = str(data_cfg.get("sampling_mode", "random")).lower()
    if sampling_mode == "grid":
        train_ds: Any = SpaceNet3GridDataset(
            data_root=data_root,
            split="train",
            patch_size=patch_size,
            stride=int(data_cfg.get("stride", 192)),
            min_valid_ratio=float(data_cfg.get("min_valid_ratio", 0.50)),
            augment=bool(data_cfg.get("augment", True)),
            seed=seed,
            cache_vram=cache_vram,
            min_free_vram_gb=24.0,
        )
    else:
        train_ds = SpaceNet3PatchDataset(
            data_root=data_root,
            split="train",
            patch_size=patch_size,
            patches_per_chip=int(data_cfg.get("patches_per_chip", 4)),
            p_road=float(data_cfg.get("p_road", 0.70)),
            min_valid_ratio=float(data_cfg.get("min_valid_ratio", 0.50)),
            augment=bool(data_cfg.get("augment", True)),
            seed=seed,
            cache_vram=cache_vram,
            min_free_vram_gb=24.0,
        )

    val_ds = SpaceNet3FullChipDataset(
        data_root=data_root,
        split="validation",
        cache_vram=cache_vram,
        min_free_vram_gb=12.0,
    )
    test_ds = SpaceNet3FullChipDataset(
        data_root=data_root,
        split="test",
        cache_vram=False,
    )

    # PyTorch DataLoader requires num_workers=0 and pin_memory=False when tensors live in VRAM
    train_workers = 0 if getattr(train_ds, "is_cached", False) else num_workers
    train_pin = False if getattr(train_ds, "is_cached", False) else pin_memory

    val_workers = 0 if getattr(val_ds, "is_cached", False) else min(2, num_workers)
    val_pin = False if getattr(val_ds, "is_cached", False) else pin_memory

    train_loader = DataLoader(
        train_ds,
        batch_size=int(loader_cfg.get("train_batch_size", 32)),
        shuffle=True,
        num_workers=train_workers,
        pin_memory=train_pin,
        drop_last=True,
        persistent_workers=train_workers > 0,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=val_pin,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=pin_memory,
    )

    return {"train": train_loader, "validation": val_loader, "test": test_loader}

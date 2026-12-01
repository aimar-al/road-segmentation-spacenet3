# Design Decisions

Confirmed decisions for the SpaceNet 3 TACO pipeline, based on direct
inspection of the dataset. Frozen unless there is a documented reason to
change them.

## D1 — Dataset source and split
Source: Hugging Face `isp-uv-es/spacenet3-taco`, TACO/cozip format.
Extracted to `data/raw/spacenet3/DATA/<id>/`, one folder per sample
(`pan.tif`, `ms.tif`, `roads.tif`).
Split: read `METADATA/sample.parquet`, column `ml:split`
(train 1449 / validation 545 / test 550). The `spacenet3_test/` folder
shipped without labels and is **not used**.

## D2 — Input dtype and scaling
PAN and MS are 11-bit `uint16` in `[0, 2047]`. Scale to `[0, 1]` by
dividing by 2047.0 before any other op. `roads.tif` is already binary
`uint8 {0, 1}` and is used as-is (cast to float32 later).

## D3 — PAN + MS fusion
MS is `(8, H/4, W/4)` (channel-first). Transpose to `(H/4, W/4, 8)`,
upsample to `(1300, 1300, 8)` with **bilinear** interpolation, concatenate
with PAN `(1300, 1300, 1)` → `(1300, 1300, 9)`. The final tensor to the
model is `(9, H, W)` after the transpose to channel-first.

## D4 — Normalization
Per-channel mean and std computed **on the training split only**, after
scaling to `[0, 1]`. Stored in `normalization_stats.json`. Applied as
`(x - mean) / std`. Rationale: WorldView-3 radiometry is unrelated to
ImageNet; dataset statistics avoid scale mismatch.

## D5 — Patch size and overlap
256×256 patches with **50% overlap** (stride 128) in train. 256×256 with
no overlap in val/test. Rationale: matches the SpaceNet 3 literature.

## D6 — Empty-patch filtering
Discard train patches with `< 1%` or `> 95%` road pixels. Do **not** filter
val/test. The dataset already provides `ml:road_frac` per sample, but the
filter is applied **per patch**, not per sample, since a chip can contain
both dense and empty regions.

## D7 — Augmentation
Train: `RandomRotate90` + `HorizontalFlip` + `VerticalFlip` only.
Val/test: normalization only. Rationale: geometry-preserving transforms
that do not introduce interpolation artifacts in multispectral data.

## D8 — Loss
`BCEWithLogitsLoss` + `DiceLoss`, equally weighted. Rationale: BCE for
calibration, Dice for class imbalance.

## D9 — Primary metric
**IoU** on the buffered mask, reported globally and **per city**. Secondary:
F1/Dice. Rationale: IoU is the de facto standard for road segmentation, and
the per-city breakdown exposes generalization differences (Khartoum has
only 283 samples vs. Shanghai's 1027).

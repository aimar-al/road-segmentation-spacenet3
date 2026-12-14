# Experiment Configuration Guide

Every training run is defined by a standalone YAML file inside `configs/`. This keeps model architectures, hyperparameters, and data sampling settings decoupled from the source code.

## 1. Workflow for a New Experiment

1. Copy an existing template:

       cp configs/exp01_baseline.yaml configs/exp02_new_model.yaml

2. Update `experiment_name` and `output_dir` so checkpoints and logs do not overwrite previous runs.
3. Adjust the target parameters (`model`, `training`, `loss`, or `data`).
4. Run training from the project root:

       uv run python -m road_segmentation.train --config configs/exp02_new_model.yaml

5. Evaluate the best checkpoint on the held-out test set:

       uv run python -m road_segmentation.evaluate --exp models/exp02_new_model --split test --save-vis 8

## 2. Configuration Schema

| Section | Key | Description |
| :--- | :--- | :--- |
| **Root** | `experiment_name` | Unique identifier used in logs and reports. |
| | `seed` | Global RNG seed for reproducibility. |
| | `output_dir` | Folder where `config.yaml`, `history.csv`, and `.pt` checkpoints are stored. |
| **`data`** | `root_dir` | Path to extracted dataset (`data/raw/spacenet3`). |
| | `in_channels` | Number of input spectral bands (`8` after Gram-Schmidt pansharpening). |
| | `patch_size` | Training crop size in PAN pixels (`256`, must be divisible by `4`). |
| | `patches_per_chip` | Number of random crops sampled per chip per epoch. |
| | `p_road` | Probability of centering a crop on a road pixel (`0.70`). |
| | `min_valid_ratio` | Minimum fraction of valid (`pan > 0`) pixels required in a training crop. |
| | `augment` | Enables random $D_4$ flips and $90^\circ$ rotations during training. |
| **`dataloader`** | `train_batch_size` | Number of patches per training step. |
| | `num_workers` | CPU worker processes for `.tif` reading and cropping. |
| | `pin_memory` | Speeds up host-to-GPU tensor transfers. |
| **`inference`** | `window_size` | Sliding window size during validation/test (`256`, divisible by `4`). |
| | `stride` | Sliding window step size (`192` gives 25% overlap; must be divisible by `4`). |
| | `window_batch_size` | Number of sliding windows processed per GPU forward pass. |
| | `threshold` | Probability cutoff for binary road masks (`0.50`). |
| **`model`** | `architecture` | Decoder architecture (`unet`, `unetplusplus`, `deeplabv3plus`, `fpn`, `manet`, `pspnet`, `pan`, `linknet`, `upernet`, `segformer`). |
| | `encoder` | Backbone name from `segmentation-models-pytorch` (e.g., `resnet34`, `efficientnet-b3`, `convnext_small`). |
| | `encoder_weights` | Pretrained weight tag (`imagenet` or `null`). |
| | `in_channels` | Must match `data.in_channels` (`8`). |
| | `classes` | Output channels (`1` for binary segmentation). |
| **`training`** | `epochs` | Total training epochs. |
| | `learning_rate` | Initial optimizer learning rate. |
| | `weight_decay` | L2 regularization weight. |
| | `optimizer` | Optimizer choice (`adamw`, `adam`, `sgd`). |
| | `scheduler` | LR schedule (`cosine` or `none`). |
| | `amp` | Enables automatic mixed precision on CUDA. |
| **`loss`** | `name` | Loss function (`bce_dice`, `bce`, `dice`). |
| | `bce_weight` | Weight assigned to Binary Cross-Entropy when `name: bce_dice`. |
| | `dice_weight` | Weight assigned to Soft Dice loss when `name: bce_dice`. |
| | `ignore_nodata` | Masks out `pan == 0` pixels during loss calculation (`true`). |

## 3. Outputs Generated per Run

Running `train.py` creates the following artifacts inside `output_dir`:

* `config.yaml`: Exact snapshot of the configuration used.
* `history.csv`: Epoch-by-epoch training loss, learning rate, and global + per-city validation metrics.
* `best_model.pt`: Weights achieving the highest global validation IoU.
* `last_model.pt`: Weights from the final epoch.

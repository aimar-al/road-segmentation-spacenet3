"""Model factory supporting segmentation-models-pytorch architectures."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


def build_model(cfg: dict[str, Any]) -> nn.Module:
    """Build a semantic segmentation model from experiment config.

    Supports architectures provided by `segmentation_models_pytorch` (e.g. unet,
    unetplusplus, deeplabv3plus, fpn, manet, pspnet, pan, linknet, upernet, segformer).
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation-models-pytorch is required. Install it with: "
            "uv add segmentation-models-pytorch"
        ) from exc

    model_cfg = cfg["model"]
    arch = str(model_cfg.get("architecture", "unet")).lower()
    encoder = str(model_cfg.get("encoder", "resnet34"))
    encoder_weights = model_cfg.get("encoder_weights", "imagenet")
    if isinstance(encoder_weights, str) and encoder_weights.lower() in {"none", "null", ""}:
        encoder_weights = None

    in_channels = int(model_cfg.get("in_channels", cfg.get("data", {}).get("in_channels", 8)))
    classes = int(model_cfg.get("classes", 1))

    arch_map: dict[str, Any] = {
        "unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,
        "deeplabv3plus": smp.DeepLabV3Plus,
        "fpn": smp.FPN,
        "manet": smp.MAnet,
        "pspnet": smp.PSPNet,
        "pan": smp.PAN,
        "linknet": smp.Linknet,
    }

    for extra_name, cls_name in [("upernet", "UPerNet"), ("segformer", "Segformer")]:
        if hasattr(smp, cls_name):
            arch_map[extra_name] = getattr(smp, cls_name)

    if arch not in arch_map:
        raise ValueError(
            f"Unknown architecture '{arch}'. Available options: {sorted(arch_map.keys())}"
        )

    return arch_map[arch](
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )

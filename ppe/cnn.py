"""Définition du CNN de classification multi-label (casque porté, gilet porté).

MobileNetV3-Small (Howard et al., 2019) pré-entraîné ImageNet, dernière couche remplacée par
``len(ATTRIBUTES)`` sorties logits (une sigmoïde indépendante par EPI).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

from .constants import (ATTRIBUTES, CNN_ARCH, CNN_INPUT_SIZE, CNN_PAD_RATIO, IMAGENET_MEAN,
                        IMAGENET_STD)

SUPPORTED_ARCHS = ("mobilenet_v3_small", "mobilenet_v3_large", "resnet18")


def build_model(arch: str = CNN_ARCH, num_outputs: int = len(ATTRIBUTES), pretrained: bool = True,
                dropout: float = 0.2) -> nn.Module:
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=weights)
        in_f = m.classifier[-1].in_features
        m.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        m.classifier[-1] = nn.Linear(in_f, num_outputs)
    elif arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_large(weights=weights)
        in_f = m.classifier[-1].in_features
        m.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        m.classifier[-1] = nn.Linear(in_f, num_outputs)
    elif arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_outputs)
    else:
        raise ValueError(f"Architecture non supportée : {arch} (attendu : {SUPPORTED_ARCHS})")
    return m


def default_cnn_config() -> dict[str, Any]:
    return {
        "arch": CNN_ARCH,
        "attributes": list(ATTRIBUTES),
        "input_size": CNN_INPUT_SIZE,
        "pad_ratio": CNN_PAD_RATIO,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "color_order": "RGB",
        "letterbox_fill": 114,
    }


def save_checkpoint(path: str | Path, model: nn.Module, config: dict[str, Any], extra: dict | None = None) -> None:
    payload = {"state_dict": model.state_dict(), "config": config}
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    # weights_only=True : pas d'exécution de code arbitraire au chargement (tenseurs + types simples)
    payload = torch.load(str(path), map_location=device, weights_only=True)
    if "state_dict" not in payload or "config" not in payload:
        raise ValueError(f"Checkpoint invalide (clés state_dict/config manquantes) : {path}")
    cfg = payload["config"]
    model = build_model(cfg["arch"], len(cfg["attributes"]), pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.eval().to(device)
    return model, cfg

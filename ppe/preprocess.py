"""Prétraitement commun des régions « personne » pour le CNN.

Utilisé à l'identique pendant l'entraînement (notebook Kaggle) et l'inférence (application).
Les images sont manipulées en BGR uint8 (convention OpenCV).
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

from .constants import CNN_FILL_VALUE, CNN_INPUT_SIZE, CNN_PAD_RATIO, IMAGENET_MEAN, IMAGENET_STD


def expand_box(box: Sequence[float], pad_ratio: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Agrandit une boîte (x1, y1, x2, y2) de ``pad_ratio`` de chaque côté et la borne à l'image."""
    x1, y1, x2, y2 = map(float, box)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    x1 -= pad_ratio * bw
    x2 += pad_ratio * bw
    y1 -= pad_ratio * bh
    y2 += pad_ratio * bh
    x1, y1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    x2, y2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


def crop_person(image: np.ndarray, box: Sequence[float], pad_ratio: float = CNN_PAD_RATIO) -> np.ndarray:
    """Recadre la personne avec une marge de contexte."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = expand_box(box, pad_ratio, w, h)
    return image[y1:y2, x1:x2]


def letterbox(image: np.ndarray, size: int = CNN_INPUT_SIZE, fill: int = CNN_FILL_VALUE) -> np.ndarray:
    """Redimensionne en conservant le ratio puis complète en carré ``size``×``size``."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.full((size, size, 3), fill, dtype=np.uint8)
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def to_tensor(image_bgr_square: np.ndarray) -> torch.Tensor:
    """BGR uint8 HxWx3 -> tenseur float normalisé 3xHxW (RGB, ImageNet)."""
    rgb = cv2.cvtColor(image_bgr_square, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0)
    return (t - _MEAN) / _STD


def prepare_crop(image: np.ndarray, box: Sequence[float], size: int = CNN_INPUT_SIZE,
                 pad_ratio: float = CNN_PAD_RATIO) -> torch.Tensor:
    """Chaîne complète : recadrage + letterbox + normalisation."""
    return to_tensor(letterbox(crop_person(image, box, pad_ratio), size))


def prepare_batch(image: np.ndarray, boxes: Sequence[Sequence[float]], size: int = CNN_INPUT_SIZE,
                  pad_ratio: float = CNN_PAD_RATIO) -> torch.Tensor:
    if len(boxes) == 0:
        return torch.empty((0, 3, size, size))
    return torch.stack([prepare_crop(image, b, size, pad_ratio) for b in boxes])

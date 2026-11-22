"""Outils géométriques sur boîtes (x1, y1, x2, y2) en pixels."""
from __future__ import annotations

from typing import Sequence

import numpy as np

Box = Sequence[float]


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def ioa(a: Box, b: Box) -> float:
    """Intersection over Area(a) : fraction de ``a`` contenue dans ``b``."""
    aa = area(a)
    return intersection(a, b) / aa if aa > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU vectorisé entre deux ensembles de boîtes (N,4) et (M,4)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    return ((cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h)


def greedy_match(iou_mat: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Appariement glouton par IoU décroissant (lignes=vérité, colonnes=prédictions)."""
    pairs: list[tuple[int, int, float]] = []
    if iou_mat.size == 0:
        return pairs
    used_r, used_c = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-iou_mat, axis=None), iou_mat.shape))[0]
    for r, c in order:
        v = iou_mat[r, c]
        if v < threshold:
            break
        if r in used_r or c in used_c:
            continue
        used_r.add(int(r))
        used_c.add(int(c))
        pairs.append((int(r), int(c), float(v)))
    return pairs

"""Classification casque/gilet portés sur les recadrages des personnes (CNN chargé une seule fois)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .cnn import load_checkpoint
from .constants import IMAGENET_MEAN, IMAGENET_STD
from .preprocess import prepare_batch


class PPEClassifier:
    def __init__(self, checkpoint: str | Path, device: str = "cpu", threads: int | None = None,
                 batch_size: int = 16):
        if threads:
            torch.set_num_threads(int(threads))
        self.device = device
        self.model, self.config = load_checkpoint(checkpoint, device)
        if tuple(self.config.get("mean", IMAGENET_MEAN)) != tuple(IMAGENET_MEAN) or \
                tuple(self.config.get("std", IMAGENET_STD)) != tuple(IMAGENET_STD):
            raise ValueError("Normalisation du checkpoint différente de celle du code local (ppe.constants).")
        self.attributes: list[str] = list(self.config["attributes"])
        self.input_size = int(self.config["input_size"])
        self.pad_ratio = float(self.config["pad_ratio"])
        self.batch_size = batch_size

    @torch.inference_mode()
    def predict(self, frame: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        """Retourne un tableau (N, n_attributs) de probabilités."""
        if len(boxes) == 0:
            return np.zeros((0, len(self.attributes)), dtype=np.float32)
        outs = []
        for i in range(0, len(boxes), self.batch_size):
            x = prepare_batch(frame, boxes[i:i + self.batch_size], self.input_size, self.pad_ratio).to(self.device)
            outs.append(torch.sigmoid(self.model(x)).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def predict_dicts(self, frame: np.ndarray, boxes) -> list[dict[str, float]]:
        p = self.predict(frame, boxes)
        return [{a: float(row[j]) for j, a in enumerate(self.attributes)} for row in p]

"""Détection (et suivi) des personnes avec Ultralytics YOLO. Le modèle est chargé une seule fois."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    conf: float
    track_id: int | None = None


def ensure_coco_weights(path: str | Path) -> Path:
    """Télécharge les poids officiels YOLOv8n (COCO) si absents (dépôt GitHub Ultralytics, AGPL-3.0)."""
    p = Path(path)
    if not p.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        p.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(str(p))
    if not p.exists():
        raise FileNotFoundError(f"Impossible d'obtenir {p}")
    return p


class PersonDetector:
    def __init__(self, weights: str | Path, person_class: int = 0, imgsz: int = 640, conf: float = 0.35,
                 iou: float = 0.5, tracker: str = "bytetrack.yaml", device: str = "cpu"):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights, task="detect")
        self.person_class = person_class
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.tracker = tracker
        self.device = device
        names = getattr(self.model, "names", None) or {}
        self.names = dict(names) if isinstance(names, dict) else {i: n for i, n in enumerate(names)}

    def _parse(self, result, with_ids: bool) -> list[Detection]:
        out: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if (with_ids and boxes.id is not None) else None
        for i in range(len(xyxy)):
            out.append(Detection(tuple(map(float, xyxy[i])), float(confs[i]),
                                 int(ids[i]) if ids is not None else None))
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               classes=[self.person_class], device=self.device, verbose=False)[0]
        return self._parse(r, with_ids=False)

    def track(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.track(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, persist=True,
                             tracker=self.tracker, classes=[self.person_class], device=self.device,
                             verbose=False)[0]
        return self._parse(r, with_ids=True)

    def reset_tracking(self) -> None:
        """Réinitialise le tracker (nouvelle vidéo / nouvelle session caméra)."""
        pred = getattr(self.model, "predictor", None)
        if pred is not None and getattr(pred, "trackers", None):
            for t in pred.trackers:
                t.reset()

"""État temporel par personne suivie (track).

Les identifiants viennent du tracker ByteTrack (Zhang et al., 2022) intégré à Ultralytics.
Ce module :
  * lisse les probabilités CNN sur une fenêtre glissante (réduit le clignotement des statuts),
  * permet de ne reclassifier une personne que toutes les ``every_n`` images (gain CPU),
  * oublie les tracks non vus depuis ``max_age`` images.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    first_time: float
    last_time: float
    history: dict[str, deque] = field(default_factory=dict)
    last_classified: int = -10**9
    n_frames: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)
    last_status: str | None = None
    status_streak: int = 0
    zone: str | None = None
    det_conf_sum: float = 0.0

    def smoothed(self) -> dict[str, float | None]:
        return {k: (float(np.mean(v)) if len(v) else None) for k, v in self.history.items()}


class TrackRegistry:
    def __init__(self, attributes: tuple[str, ...], window: int = 8, every_n: int = 3, max_age: int = 90):
        self.attributes = attributes
        self.window = max(1, window)
        self.every_n = max(1, every_n)
        self.max_age = max_age
        self.tracks: dict[int, TrackState] = {}

    def get(self, track_id: int, frame_idx: int, t: float) -> TrackState:
        st = self.tracks.get(track_id)
        if st is None:
            st = TrackState(track_id, frame_idx, frame_idx, t, t,
                            history={a: deque(maxlen=self.window) for a in self.attributes})
            self.tracks[track_id] = st
        return st

    def needs_classification(self, track_id: int, frame_idx: int) -> bool:
        st = self.tracks.get(track_id)
        return st is None or (frame_idx - st.last_classified) >= self.every_n or not any(len(v) for v in st.history.values())

    def update_probs(self, track_id: int, frame_idx: int, probs: dict[str, float]) -> None:
        st = self.tracks[track_id]
        for a, p in probs.items():
            if a in st.history and p is not None:
                st.history[a].append(float(p))
        st.last_classified = frame_idx

    def observe(self, track_id: int, frame_idx: int, t: float, status: str, zone: str, det_conf: float) -> TrackState:
        st = self.tracks[track_id]
        st.last_frame, st.last_time = frame_idx, t
        st.n_frames += 1
        st.det_conf_sum += det_conf
        st.zone = zone
        st.status_counts[status] = st.status_counts.get(status, 0) + 1
        st.status_streak = st.status_streak + 1 if status == st.last_status else 1
        st.last_status = status
        return st

    def prune(self, frame_idx: int) -> list[TrackState]:
        old = [tid for tid, st in self.tracks.items() if frame_idx - st.last_frame > self.max_age]
        return [self.tracks.pop(tid) for tid in old]

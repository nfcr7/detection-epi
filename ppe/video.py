"""Traitement de vidéos et écriture de vidéos annotées lisibles dans un navigateur (H.264 si disponible)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


class VideoWriter:
    """Écrit en H.264 via PyAV (lisible par les navigateurs) ; repli sur OpenCV mp4v."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = size[0] - size[0] % 2, size[1] - size[1] % 2
        self.fps = max(1.0, float(fps))
        self.backend = None
        self._container = self._stream = self._cv = None
        try:
            import av
            from fractions import Fraction

            self._container = av.open(str(self.path), mode="w")
            self._stream = self._container.add_stream("libx264" if "libx264" in av.codecs_available else "h264",
                                                      rate=Fraction(round(self.fps * 1000), 1000))
            self._stream.width, self._stream.height = self.w, self.h
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "23", "preset": "veryfast"}
            self.backend = "pyav-h264"
        except Exception:
            if self._container is not None:
                try:
                    self._container.close()
                except Exception:
                    pass
            self._container = None
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.w, self.h))
            if not self._cv.isOpened():
                raise RuntimeError(f"Impossible d'ouvrir l'écriture vidéo : {self.path}")
            self.backend = "opencv-mp4v"

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.w or frame_bgr.shape[0] != self.h:
            frame_bgr = cv2.resize(frame_bgr, (self.w, self.h))
        if self._container is not None:
            import av
            vf = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            for pkt in self._stream.encode(vf):
                self._container.mux(pkt)
        else:
            self._cv.write(frame_bgr)

    def close(self) -> None:
        if self._container is not None:
            for pkt in self._stream.encode():
                self._container.mux(pkt)
            self._container.close()
            self._container = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None


def process_video(pipeline, src: str | Path, out_path: str | Path, zone: str, source_name: str | None = None,
                  max_frames: int | None = None, max_width: int | None = 1280,
                  progress: Callable[[int, int], None] | None = None,
                  on_frame: Callable[[object, int], None] | None = None) -> dict:
    """Traite une vidéo image par image (avec suivi) et écrit la vidéo annotée.

    Retourne un dictionnaire : tableaux (personnes, événements), FPS de traitement mesuré, etc.
    """
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Vidéo illisible : {src}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (1.0 <= fps_in <= 240.0):
        fps_in = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    pipeline.start_session(source_name or Path(src).name, zone, tracking=True)
    writer = None
    n, t_start = 0, time.perf_counter()
    lat_det, lat_cls = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and n >= max_frames):
                break
            if max_width and frame.shape[1] > max_width:
                s = max_width / frame.shape[1]
                frame = cv2.resize(frame, (max_width, int(round(frame.shape[0] * s))), interpolation=cv2.INTER_AREA)
            elapsed = time.perf_counter() - t_start
            proc_fps = n / elapsed if elapsed > 0 and n else None
            res = pipeline.process_frame(frame, t=n / fps_in, fps=proc_fps)
            lat_det.append(res.latency_ms.get("detection", 0))
            lat_cls.append(res.latency_ms.get("classification", 0))
            if writer is None:
                writer = VideoWriter(out_path, fps_in, (frame.shape[1], frame.shape[0]))
            writer.write(res.annotated)
            if on_frame:
                on_frame(res, n)
            n += 1
            if progress:
                progress(n, total)
    finally:
        cap.release()
        if writer:
            writer.close()
    wall = time.perf_counter() - t_start
    ev = pipeline.session.events
    return {
        "frames": n, "input_fps": fps_in, "processing_fps": n / wall if wall > 0 else 0.0,
        "wall_time_s": wall, "mean_detection_ms": float(np.mean(lat_det)) if lat_det else 0.0,
        "mean_classification_ms": float(np.mean(lat_cls)) if lat_cls else 0.0,
        "writer_backend": writer.backend if writer else None, "output": str(out_path),
        "events": ev.events_df(), "persons": ev.persons_df(pipeline.cfg["events"]["min_track_frames"]),
    }

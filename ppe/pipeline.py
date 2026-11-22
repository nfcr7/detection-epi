"""Pipeline intégré : détection YOLO -> ROI -> CNN -> association -> conformité -> annotation -> événements.

Les modèles sont chargés une seule fois à la construction de ``PPEPipeline`` ; une « session »
(webcam, vidéo, lot d'images) porte l'état temporel (tracks, événements) et peut être
réinitialisée sans recharger les modèles.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .annotate import annotate as draw
from .compliance import ComplianceRules, assess
from .config import load_config, load_model_config, resolve, thresholds_from
from .constants import ATTRIBUTES
from .detector import PersonDetector, ensure_coco_weights
from .events import EventManager, SafetyEvent
from .tracking import TrackRegistry
from .zones import zones_from_config


def _openvino_device(preferred: str) -> str:
    """Retourne le périphérique OpenVINO demandé s'il existe, sinon le CPU."""
    try:
        import openvino as ov
        devices = ov.Core().available_devices
    except Exception:
        return "cpu"
    if preferred.lower() == "intel:gpu" and not any(d.startswith("GPU") for d in devices):
        return "intel:cpu"
    return preferred


@dataclass
class PersonResult:
    track_id: int | None
    box: tuple[float, float, float, float]
    det_conf: float
    probs: dict[str, float | None]
    status: str
    missing: list[str]
    uncertain: list[str]
    reasons: list[str]
    zone: str


@dataclass
class FrameResult:
    frame_idx: int
    t: float
    persons: list[PersonResult]
    new_events: list[SafetyEvent]
    annotated: np.ndarray | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Session:
    source: str
    zone: str
    tracking: bool
    registry: TrackRegistry
    events: EventManager
    frame_idx: int = 0
    t0: float = field(default_factory=time.monotonic)


class PPEPipeline:
    def __init__(self, cfg: dict | None = None, config_path: str | Path | None = None,
                 overrides: dict | None = None, load_classifier: bool = True):
        self.cfg = cfg or load_config(config_path, overrides)
        self.model_cfg = load_model_config(self.cfg)
        m = self.cfg["models"]
        d = self.cfg["detector"]

        finetuned = resolve(m["detector"])
        ov = resolve(m.get("detector_openvino", "")) if m.get("detector_openvino") else None
        backend = m.get("backend", "auto")
        device = "cpu"
        if backend in ("openvino", "auto") and ov is not None and (ov / "metadata.yaml").exists():
            weights, kind = ov, "fine-tune SH17 (OpenVINO)"
            device = _openvino_device(m.get("openvino_device", "intel:gpu"))
        elif finetuned.exists():
            weights, kind = finetuned, "fine-tune SH17"
        else:
            weights, kind = ensure_coco_weights(resolve(m["detector_fallback"])), "YOLOv8n COCO (non fine-tune)"
        self.detector = PersonDetector(weights, person_class=0, imgsz=d["imgsz"], conf=d["conf"],
                                       iou=d["iou"], tracker=d.get("tracker", "bytetrack.yaml"), device=device)
        self.detector_kind = kind
        self.detector_device = device

        self.classifier = None
        clf_path = resolve(m["classifier"])
        if load_classifier and clf_path.exists():
            from .classifier import PPEClassifier
            self.classifier = PPEClassifier(clf_path, threads=self.cfg["classifier"].get("torch_threads"))
        self.attributes = tuple(self.classifier.attributes) if self.classifier else ATTRIBUTES

        self.t_low, self.t_high, self.threshold_origin = thresholds_from(self.cfg, self.model_cfg, self.attributes)
        self.zones = zones_from_config(self.cfg.get("zones", []))
        self.lock = threading.Lock()
        self.session: Session | None = None
        self.warmup()

    def warmup(self) -> None:
        """Préchauffage (compilation/allocation) pour éviter une première image très lente (~10 s mesurées)."""
        dummy = np.zeros((480, 640, 3), np.uint8)
        self.detector.detect(dummy)
        self.detector.track(dummy)
        self.detector.reset_tracking()
        if self.classifier is not None:
            self.classifier.predict(dummy, [(100, 50, 300, 450)])

    # ------------------------------------------------------------------ infos
    @property
    def models_ready(self) -> bool:
        return self.classifier is not None and "fine-tune" in self.detector_kind

    def status_summary(self) -> dict:
        return {
            "detecteur": f"{self.detector_kind} ({Path(self.detector.weights).name}, {self.detector_device})",
            "classifieur": "MobileNetV3-Small entraine" if self.classifier else "ABSENT (statuts indetermines)",
            "seuils": self.threshold_origin,
            "pret": self.models_ready,
        }

    def rules_for(self, zone_name: str) -> ComplianceRules:
        c = self.cfg["compliance"]
        try:
            required = self.zones.get(zone_name).required
        except KeyError:
            required = self.attributes
        return ComplianceRules(required=tuple(required), t_low=self.t_low, t_high=self.t_high,
                               min_box_height=c["min_box_height"], min_det_conf=c["min_det_conf"],
                               border_margin=c["border_margin"])

    def set_thresholds(self, t_low: dict, t_high: dict) -> None:
        self.t_low, self.t_high, self.threshold_origin = dict(t_low), dict(t_high), "manuel (interface)"

    # ------------------------------------------------------------------ sessions
    def start_session(self, source: str, zone: str, tracking: bool = True) -> Session:
        e, c = self.cfg["events"], self.cfg["classifier"]
        with self.lock:
            self.detector.reset_tracking()
            self.session = Session(
                source=source, zone=zone, tracking=tracking,
                registry=TrackRegistry(self.attributes, window=c["smoothing_window"],
                                       every_n=c["every_n_frames"], max_age=e["track_max_age"]),
                events=EventManager(source=source, min_persist_frames=e["min_persist_frames"],
                                    cooldown_s=e["cooldown_s"]),
            )
        return self.session

    def _classify(self, frame, boxes) -> list[dict[str, float | None]]:
        if self.classifier is None:
            return [{a: None for a in self.attributes} for _ in boxes]
        return self.classifier.predict_dicts(frame, boxes)

    def process_frame(self, frame: np.ndarray, t: float | None = None, annotate: bool = True,
                      fps: float | None = None) -> FrameResult:
        if self.session is None:
            self.start_session("flux", self.zones.names[0])
        s = self.session
        with self.lock:
            t = (time.monotonic() - s.t0) if t is None else t
            lat: dict[str, float] = {}
            t_a = time.perf_counter()
            dets = self.detector.track(frame) if s.tracking else self.detector.detect(frame)
            lat["detection"] = (time.perf_counter() - t_a) * 1000

            # Association : une prédiction CNN par personne détectée (même ROI)
            t_b = time.perf_counter()
            probs_list: list[dict] = [{} for _ in dets]
            to_classify = []
            for i, d in enumerate(dets):
                if s.tracking and d.track_id is not None:
                    s.registry.get(d.track_id, s.frame_idx, t)
                    if s.registry.needs_classification(d.track_id, s.frame_idx):
                        to_classify.append(i)
                else:
                    to_classify.append(i)
            if to_classify:
                fresh = self._classify(frame, [dets[i].box for i in to_classify])
                for i, p in zip(to_classify, fresh):
                    probs_list[i] = p
                    if s.tracking and dets[i].track_id is not None:
                        s.registry.update_probs(dets[i].track_id, s.frame_idx, p)
            for i, d in enumerate(dets):
                if s.tracking and d.track_id is not None:
                    probs_list[i] = s.registry.tracks[d.track_id].smoothed()
            lat["classification"] = (time.perf_counter() - t_b) * 1000

            persons: list[PersonResult] = []
            new_events: list[SafetyEvent] = []
            for i, d in enumerate(dets):
                zone = self.zones.assign(d.box, frame.shape, s.zone)
                a = assess(probs_list[i], self.rules_for(zone), d.box, d.conf, frame.shape)
                tid = d.track_id if s.tracking else i + 1
                pr = PersonResult(tid, d.box, d.conf, probs_list[i], a.status, a.missing, a.uncertain, a.reasons, zone)
                persons.append(pr)
                if tid is None:
                    continue
                if s.tracking:
                    st = s.registry.observe(tid, s.frame_idx, t, a.status, zone, d.conf)
                    streak = st.status_streak
                else:
                    streak = s.events.min_persist_frames  # image fixe : une observation suffit
                ev = s.events.observe(tid, zone, a.status, a.missing, probs_list[i], d.conf,
                                      s.frame_idx, t, streak)
                if ev:
                    new_events.append(ev)
            if s.tracking:
                s.registry.prune(s.frame_idx)

            out = draw(frame, persons, s.zone, fps) if annotate else None
            res = FrameResult(s.frame_idx, t, persons, new_events, out, lat)
            s.frame_idx += 1
            return res

    def process_image(self, image: np.ndarray, zone: str, source: str = "image") -> FrameResult:
        """Image fixe : nouvelle session sans suivi, une ligne de tableau par personne détectée."""
        self.start_session(source, zone, tracking=False)
        return self.process_frame(image, t=0.0)

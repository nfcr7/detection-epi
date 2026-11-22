"""Annotation visuelle des images (vert = conforme, rouge = non conforme, jaune = indéterminé).

Note : cv2.putText ne gère pas les accents ; les libellés incrustés sont donc en ASCII.
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .constants import STATUS_COLORS, STATUS_COMPLIANT, STATUS_INDETERMINATE, STATUS_NON_COMPLIANT

_ITEM_FR = {"helmet": "casque", "vest": "gilet"}
_STATUS_TXT = {STATUS_COMPLIANT: "CONFORME", STATUS_NON_COMPLIANT: "NON CONFORME",
               STATUS_INDETERMINATE: "INDETERMINE"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(img, text: str, x: int, y: int, color, scale: float, thick: int) -> int:
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y_top = max(0, y - th - base - 4)
    x = max(0, min(x, img.shape[1] - tw - 6))  # reste dans l'image
    cv2.rectangle(img, (x, y_top), (x + tw + 6, y_top + th + base + 4), color, -1)
    # texte sombre sur fond clair (jaune), blanc sinon
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    txt = (20, 20, 20) if luminance > 140 else (255, 255, 255)
    cv2.putText(img, text, (x + 3, y_top + th + 2), FONT, scale, txt, thick, cv2.LINE_AA)
    return y_top


def draw_person(img: np.ndarray, p, show_probs: bool = True) -> None:
    color = STATUS_COLORS[p.status]
    x1, y1, x2, y2 = map(int, p.box)
    s = max(img.shape[:2]) / 1000.0
    scale, thick = max(0.45, 0.55 * s), max(1, int(round(1.6 * s)))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, int(3 * s)))
    head = f"ID {p.track_id} " if p.track_id is not None else ""
    head += _STATUS_TXT[p.status]
    lines = [head]
    if p.missing:
        lines.append("Manque: " + ", ".join(_ITEM_FR.get(m, m) for m in p.missing))
    if p.uncertain:
        lines.append("Incertain: " + ", ".join(_ITEM_FR.get(m, m) for m in p.uncertain))
    if show_probs:
        probs = " ".join(f"{_ITEM_FR.get(k, k)[0].upper()}:{v:.2f}" for k, v in p.probs.items() if v is not None)
        lines.append(f"det:{p.det_conf:.2f} {probs}".strip())
    (_, th), base = cv2.getTextSize("Ag", FONT, scale, thick)
    y = max(y1, (th + base + 4) * len(lines))  # si la boîte touche le haut, étiquettes dans la boîte
    for text in reversed(lines):
        y = _label(img, text, x1, y, color, scale, thick)


def draw_hud(img: np.ndarray, counts: dict, zone: str, fps: float | None = None, extra: str | None = None) -> None:
    s = max(img.shape[:2]) / 1000.0
    scale, thick = max(0.45, 0.6 * s), max(1, int(round(1.6 * s)))
    parts = [f"Zone: {zone}",
             f"OK {counts.get(STATUS_COMPLIANT, 0)}",
             f"NON {counts.get(STATUS_NON_COMPLIANT, 0)}",
             f"IND {counts.get(STATUS_INDETERMINATE, 0)}"]
    if fps is not None:
        parts.append(f"{fps:.1f} FPS")
    if extra:
        parts.append(extra)
    text = " | ".join(parts)
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (min(img.shape[1], tw + 16), th + base + 12), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.putText(img, text, (8, th + 6), FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)


def annotate(frame: np.ndarray, persons: Iterable, zone: str, fps: float | None = None,
             extra: str | None = None, show_probs: bool = True) -> np.ndarray:
    out = frame.copy()
    persons = list(persons)
    for p in persons:
        draw_person(out, p, show_probs)
    counts: dict[str, int] = {}
    for p in persons:
        counts[p.status] = counts.get(p.status, 0) + 1
    draw_hud(out, counts, zone, fps, extra)
    return out

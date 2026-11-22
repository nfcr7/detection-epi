"""Zones industrielles (bâtiment A, B…) et EPI requis par zone.

Une source (caméra, vidéo) est rattachée à une zone. Optionnellement, une zone peut définir
un polygone (coordonnées normalisées 0-1) : une personne y est affectée si le point au sol
(milieu du bas de sa boîte) est dans le polygone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


@dataclass
class Zone:
    name: str
    required: tuple[str, ...] = ("helmet", "vest")
    polygon: list[tuple[float, float]] | None = None
    description: str = ""


@dataclass
class ZoneMap:
    zones: list[Zone] = field(default_factory=list)

    def get(self, name: str) -> Zone:
        for z in self.zones:
            if z.name == name:
                return z
        raise KeyError(f"Zone inconnue : {name}")

    @property
    def names(self) -> list[str]:
        return [z.name for z in self.zones]

    def assign(self, box: Sequence[float], frame_shape: tuple[int, int], default: str) -> str:
        """Zone d'une personne : polygone contenant le point au sol, sinon la zone par défaut."""
        h, w = frame_shape[:2]
        foot = ((box[0] + box[2]) / 2.0, float(box[3]))
        for z in self.zones:
            if not z.polygon:
                continue
            pts = np.array([[x * w, y * h] for x, y in z.polygon], dtype=np.float32)
            if cv2.pointPolygonTest(pts, foot, False) >= 0:
                return z.name
        return default


def zones_from_config(items: list[dict]) -> ZoneMap:
    zones = []
    for it in items:
        zones.append(Zone(
            name=str(it["name"]),
            required=tuple(it.get("required", ["helmet", "vest"])),
            polygon=[tuple(p) for p in it["polygon"]] if it.get("polygon") else None,
            description=str(it.get("description", "")),
        ))
    if not zones:
        zones.append(Zone("Zone par defaut"))
    return ZoneMap(zones)

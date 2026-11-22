"""Dérivation des labels « EPI porté » par personne à partir des annotations SH17.

SH17 annote des objets indépendants (personne, tête, casque, gilet…), pas l'information
« cette personne porte un casque ». Ce module construit cette information de façon explicite
et vérifiable, en distinguant un casque **porté** (recouvrant la tête de la personne) d'un
casque simplement **présent** dans l'image (tenu à la main, posé sur une table…).

Labels : 1 = porté, 0 = non porté, -1 = inconnu (non visible / ambigu → masqué dans la perte).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .constants import SH17_GLOVES, SH17_HEAD, SH17_HELMET, SH17_PERSON, SH17_VEST
from .geometry import area, intersection, ioa, yolo_to_xyxy

# Seuils de la règle d'association (documentés dans le rapport).
HEAD_IN_PERSON_IOA = 0.7     # une tête appartient à une personne si >= 70 % de la tête est dans la boîte
HELMET_ON_HEAD = 0.5         # casque porté si >= 50 % du casque est dans la « zone de tête » élargie
HEAD_ZONE_UP = 0.6           # zone de tête : boîte tête étendue de 60 % de sa hauteur vers le haut…
HEAD_ZONE_SIDE = 0.25        # …et de 25 % de sa largeur de chaque côté (robuste aux deux conventions
                             # d'annotation : tête incluant le casque, ou tête tracée sous le casque)
VEST_IN_PERSON_IOA = 0.6     # gilet porté si >= 60 % du gilet est dans la boîte personne
VEST_AMBIGUOUS_IOA = 0.2     # entre 20 % et 60 % : ambigu -> inconnu
MIN_PERSON_HEIGHT_PX = 48    # personnes plus petites exclues (visibilité insuffisante)


@dataclass
class Annotation:
    cls: int
    box: tuple[float, float, float, float]


@dataclass
class PersonLabel:
    box: tuple[float, float, float, float]
    helmet: int
    vest: int
    n_heads: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def gt_status(self) -> str:
        return gt_status(self.helmet, self.vest)


def gt_status(helmet: int, vest: int) -> str:
    """Statut de référence (casque + gilet requis) : une absence connue suffit à la non-conformité."""
    if helmet == 0 or vest == 0:
        return "NON_CONFORME"
    if helmet == 1 and vest == 1:
        return "CONFORME"
    return "INCONNU"


def read_yolo_labels(path: str | Path, img_w: int, img_h: int) -> list[Annotation]:
    """Lit un fichier YOLO (cls cx cy w h normalisés). Lève ValueError si une ligne est invalide."""
    anns: list[Annotation] = []
    p = Path(path)
    if not p.exists():
        return anns
    for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            raise ValueError(f"{p}:{ln} : ligne YOLO invalide '{line}'")
        cls = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        anns.append(Annotation(cls, yolo_to_xyxy(cx, cy, w, h, img_w, img_h)))
    return anns


def head_zone(head) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = head
    w, h = x2 - x1, y2 - y1
    return (x1 - HEAD_ZONE_SIDE * w, y1 - HEAD_ZONE_UP * h, x2 + HEAD_ZONE_SIDE * w, y2)


def helmet_on_head(helmet, head) -> bool:
    """Casque porté par cette tête : la majorité du casque se trouve sur/juste au-dessus de la tête."""
    return ioa(helmet, head_zone(head)) >= HELMET_ON_HEAD


def _owner(obj_box, persons: list[tuple[float, float, float, float]], min_ioa: float) -> int | None:
    """Personne « propriétaire » d'un objet : IoA maximal, puis boîte la plus petite (la plus spécifique)."""
    best, best_key = None, None
    for i, pb in enumerate(persons):
        v = ioa(obj_box, pb)
        if v < min_ioa:
            continue
        key = (round(v, 3), -area(pb))
        if best_key is None or key > best_key:
            best, best_key = i, key
    return best


def derive_person_labels(anns: Iterable[Annotation], min_height: float = MIN_PERSON_HEIGHT_PX) -> list[PersonLabel]:
    anns = list(anns)
    persons = [a.box for a in anns if a.cls == SH17_PERSON]
    heads = [a.box for a in anns if a.cls == SH17_HEAD]
    helmets = [a.box for a in anns if a.cls == SH17_HELMET]
    vests = [a.box for a in anns if a.cls == SH17_VEST]

    head_owner = [_owner(h, persons, HEAD_IN_PERSON_IOA) for h in heads]
    vest_owner = [_owner(v, persons, VEST_IN_PERSON_IOA) for v in vests]

    out: list[PersonLabel] = []
    for pi, pb in enumerate(persons):
        if pb[3] - pb[1] < min_height:
            continue
        notes: list[str] = []
        my_heads = [heads[k] for k, o in enumerate(head_owner) if o == pi]
        if not my_heads:
            helmet = -1
            notes.append("tete_non_visible")
        else:
            worn = any(helmet_on_head(hm, hd) for hd in my_heads for hm in helmets)
            helmet = 1 if worn else 0
        my_vests = [vests[k] for k, o in enumerate(vest_owner) if o == pi]
        if my_vests:
            vest = 1
        else:
            max_overlap = max((ioa(v, pb) for v in vests), default=0.0)
            if max_overlap >= VEST_AMBIGUOUS_IOA:
                vest = -1
                notes.append("gilet_ambigu")
            else:
                vest = 0
        out.append(PersonLabel(box=tuple(pb), helmet=helmet, vest=vest, n_heads=len(my_heads), notes=notes))
    return out


def count_gloves_on_person(anns: Iterable[Annotation], person_box) -> int:
    """Utilitaire statistique (gants = extension future, non utilisée par le CNN)."""
    return sum(1 for a in anns if a.cls == SH17_GLOVES and ioa(a.box, person_box) >= 0.6)

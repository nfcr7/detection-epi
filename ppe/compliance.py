"""Règles de conformité EPI par personne.

Décision à trois états avec bande d'incertitude :
  p >= t_high  -> EPI porté
  p <= t_low   -> EPI absent
  sinon        -> incertain
Statut : au moins un EPI requis absent -> NON_CONFORME (rouge) ;
         sinon au moins un incertain ou visibilité insuffisante -> INDETERMINE (jaune) ;
         sinon CONFORME (vert).
La visibilité insuffisante empêche d'affirmer une absence (on ne signale pas une infraction
sur une zone du corps invisible), mais n'empêche pas de constater un EPI clairement porté.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .constants import STATUS_COMPLIANT, STATUS_INDETERMINATE, STATUS_NON_COMPLIANT

PRESENT, ABSENT, UNCERTAIN, NOT_EVALUATED = "present", "absent", "uncertain", "not_evaluated"


@dataclass
class ComplianceRules:
    required: tuple[str, ...] = ("helmet", "vest")
    t_low: Mapping[str, float] = field(default_factory=lambda: {"helmet": 0.35, "vest": 0.35})
    t_high: Mapping[str, float] = field(default_factory=lambda: {"helmet": 0.65, "vest": 0.65})
    min_box_height: int = 60
    min_det_conf: float = 0.40
    border_margin: int = 3


@dataclass
class Assessment:
    status: str
    items: dict[str, str]
    missing: list[str]
    uncertain: list[str]
    reasons: list[str]


def item_state(p: float | None, t_low: float, t_high: float) -> str:
    if p is None:
        return NOT_EVALUATED
    if p >= t_high:
        return PRESENT
    if p <= t_low:
        return ABSENT
    return UNCERTAIN


def visibility_issues(box: Sequence[float], det_conf: float, frame_shape: tuple[int, int],
                      rules: ComplianceRules) -> dict[str, list[str]]:
    """Retourne, par EPI ('*' = tous), les raisons rendant une absence non vérifiable."""
    h_img, w_img = frame_shape[:2]
    x1, y1, x2, y2 = box
    issues: dict[str, list[str]] = {}
    if (y2 - y1) < rules.min_box_height:
        issues.setdefault("*", []).append("personne trop petite")
    if det_conf < rules.min_det_conf:
        issues.setdefault("*", []).append("confiance detection faible")
    if y1 <= rules.border_margin:
        issues.setdefault("helmet", []).append("tete hors champ")
    if (y2 - y1) > 0 and (x1 <= rules.border_margin or x2 >= w_img - rules.border_margin) and (x2 - x1) < 0.25 * (y2 - y1):
        issues.setdefault("vest", []).append("buste tronque")
    return issues


def assess(probs: Mapping[str, float | None], rules: ComplianceRules,
           box: Sequence[float] | None = None, det_conf: float = 1.0,
           frame_shape: tuple[int, int] | None = None) -> Assessment:
    issues = visibility_issues(box, det_conf, frame_shape, rules) if (box is not None and frame_shape) else {}
    items: dict[str, str] = {}
    missing, uncertain, reasons = [], [], []
    for item in rules.required:
        p = probs.get(item)
        state = item_state(p, rules.t_low.get(item, 0.35), rules.t_high.get(item, 0.65))
        blockers = issues.get("*", []) + issues.get(item, [])
        if state == ABSENT and blockers:
            state = UNCERTAIN
            reasons.extend(f"{item}: {b}" for b in blockers)
        if state == NOT_EVALUATED:
            reasons.append(f"{item}: classifieur indisponible")
            state = UNCERTAIN
        items[item] = state
        if state == ABSENT:
            missing.append(item)
        elif state == UNCERTAIN:
            uncertain.append(item)
    if missing:
        status = STATUS_NON_COMPLIANT
    elif uncertain:
        status = STATUS_INDETERMINATE
    else:
        status = STATUS_COMPLIANT
    return Assessment(status=status, items=items, missing=missing, uncertain=uncertain,
                      reasons=sorted(set(reasons)))

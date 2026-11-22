"""Alertes de sécurité dédupliquées et tableau de conformité.

Principe anti-doublon : une personne suivie (track) qui reste non conforme pendant 100 images
ne génère **qu'une** alerte. Une alerte est émise lorsqu'un statut NON_CONFORME persiste au moins
``min_persist_frames`` images consécutives (filtre les erreurs ponctuelles), puis la même infraction
(même track, même EPI manquant) n'est réémise qu'après ``cooldown_s`` secondes.
Les comptages « personnes » portent sur les tracks uniques, pas sur les images.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field

import pandas as pd

from .constants import STATUS_COMPLIANT, STATUS_INDETERMINATE, STATUS_NON_COMPLIANT


@dataclass
class SafetyEvent:
    timestamp: str
    source: str
    zone: str
    track_id: int
    status: str
    missing: str
    helmet_p: float | None
    vest_p: float | None
    det_conf: float
    frame_idx: int
    video_time_s: float


@dataclass
class EventManager:
    source: str = "webcam"
    min_persist_frames: int = 5
    cooldown_s: float = 30.0
    events: list[SafetyEvent] = field(default_factory=list)
    _last_alert: dict[tuple[int, str], float] = field(default_factory=dict)
    persons: dict[int, dict] = field(default_factory=dict)

    def observe(self, track_id: int, zone: str, status: str, missing: list[str], probs: dict,
                det_conf: float, frame_idx: int, t: float, status_streak: int,
                wall_time: dt.datetime | None = None) -> SafetyEvent | None:
        """Met à jour le tableau par personne et émet éventuellement une alerte."""
        rec = self.persons.setdefault(track_id, {
            "track_id": track_id, "zone": zone, "source": self.source,
            "first_seen_s": round(t, 2), "last_seen_s": round(t, 2), "frames": 0,
            "frames_conforme": 0, "frames_non_conforme": 0, "frames_indetermine": 0,
            "helmet_p_sum": 0.0, "vest_p_sum": 0.0, "p_count": 0, "missing": set(), "alerts": 0,
        })
        rec["last_seen_s"] = round(t, 2)
        rec["zone"] = zone
        rec["frames"] += 1
        key = {STATUS_COMPLIANT: "frames_conforme", STATUS_NON_COMPLIANT: "frames_non_conforme",
               STATUS_INDETERMINATE: "frames_indetermine"}[status]
        rec[key] += 1
        if probs.get("helmet") is not None and probs.get("vest") is not None:
            rec["helmet_p_sum"] += probs["helmet"]
            rec["vest_p_sum"] += probs["vest"]
            rec["p_count"] += 1

        if status != STATUS_NON_COMPLIANT or status_streak < self.min_persist_frames:
            return None
        rec["missing"].update(missing)
        miss_key = "+".join(sorted(missing))
        last = self._last_alert.get((track_id, miss_key))
        if last is not None and (t - last) < self.cooldown_s:
            return None
        self._last_alert[(track_id, miss_key)] = t
        rec["alerts"] += 1
        ev = SafetyEvent(
            timestamp=(wall_time or dt.datetime.now()).isoformat(timespec="seconds"),
            source=self.source, zone=zone, track_id=track_id, status=status, missing=miss_key,
            helmet_p=None if probs.get("helmet") is None else round(float(probs["helmet"]), 3),
            vest_p=None if probs.get("vest") is None else round(float(probs["vest"]), 3),
            det_conf=round(float(det_conf), 3), frame_idx=frame_idx, video_time_s=round(t, 2),
        )
        self.events.append(ev)
        return ev

    # ------------------------------------------------------------------ tableaux
    def events_df(self) -> pd.DataFrame:
        cols = list(SafetyEvent.__dataclass_fields__)
        return pd.DataFrame([asdict(e) for e in self.events], columns=cols)

    def persons_df(self, min_frames: int = 3) -> pd.DataFrame:
        """Tableau de conformité : une ligne par personne suivie.

        Statut final = NON_CONFORME si une alerte a été émise ; sinon statut majoritaire.
        Les tracks vus moins de ``min_frames`` images (détections fugaces) sont exclus.
        """
        rows = []
        for rec in self.persons.values():
            if rec["frames"] < min_frames:
                continue
            counts = {STATUS_COMPLIANT: rec["frames_conforme"], STATUS_NON_COMPLIANT: rec["frames_non_conforme"],
                      STATUS_INDETERMINATE: rec["frames_indetermine"]}
            final = STATUS_NON_COMPLIANT if rec["alerts"] > 0 else max(counts, key=counts.get)
            n = max(rec["p_count"], 1)
            rows.append({
                "track_id": rec["track_id"], "source": rec["source"], "zone": rec["zone"],
                "first_seen_s": rec["first_seen_s"], "last_seen_s": rec["last_seen_s"],
                "frames": rec["frames"], "statut_final": final,
                "pct_conforme": round(100 * rec["frames_conforme"] / rec["frames"], 1),
                "pct_non_conforme": round(100 * rec["frames_non_conforme"] / rec["frames"], 1),
                "pct_indetermine": round(100 * rec["frames_indetermine"] / rec["frames"], 1),
                "helmet_p_moy": round(rec["helmet_p_sum"] / n, 3) if rec["p_count"] else None,
                "vest_p_moy": round(rec["vest_p_sum"] / n, 3) if rec["p_count"] else None,
                "epi_manquants": "+".join(sorted(rec["missing"])), "alertes": rec["alerts"],
            })
        return pd.DataFrame(rows, columns=[
            "track_id", "source", "zone", "first_seen_s", "last_seen_s", "frames", "statut_final",
            "pct_conforme", "pct_non_conforme", "pct_indetermine", "helmet_p_moy", "vest_p_moy",
            "epi_manquants", "alertes"])


def zone_statistics(persons: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Statistiques par zone. Taux de conformité = conformes / (conformes + non conformes)."""
    cols = ["zone", "personnes", "conformes", "non_conformes", "indetermines", "taux_conformite_pct", "alertes"]
    if persons is None or persons.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for zone, g in persons.groupby("zone"):
        c = int((g["statut_final"] == STATUS_COMPLIANT).sum())
        nc = int((g["statut_final"] == STATUS_NON_COMPLIANT).sum())
        ind = int((g["statut_final"] == STATUS_INDETERMINATE).sum())
        n_alerts = int((events["zone"] == zone).sum()) if events is not None and not events.empty else int(g["alertes"].sum())
        rows.append({"zone": zone, "personnes": len(g), "conformes": c, "non_conformes": nc, "indetermines": ind,
                     "taux_conformite_pct": round(100 * c / (c + nc), 1) if (c + nc) else None,
                     "alertes": n_alerts})
    return pd.DataFrame(rows, columns=cols)

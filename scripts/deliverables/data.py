"""Chargement des résultats réels utilisés par le rapport et la présentation.

Toute valeur chiffrée des livrables provient d'un fichier listé ici (aucune valeur codée en dur).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


class MissingResults(Exception):
    pass


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


@dataclass
class Results:
    root: Path
    kaggle: Path
    meta: dict
    draft: bool
    smoke: bool
    integrity: dict
    labels: dict
    leakage: dict
    mapping: dict
    yolo: dict
    cnn: dict
    e2e: dict
    speed_kaggle: dict
    run_cfg: dict
    model_cfg: dict
    env: dict
    cnn_hist: pd.DataFrame
    yolo_hist: pd.DataFrame | None
    bench_cpu: dict | None
    demo: dict | None
    missing: list[str] = field(default_factory=list)

    def plot(self, name: str) -> Path:
        return self.kaggle / "plots" / name


def load(root: Path = ROOT, draft: bool = False, kaggle_dir: Path | None = None) -> Results:
    kaggle = kaggle_dir or root / "results" / "kaggle"
    if not (kaggle / "metrics").exists():
        raise MissingResults(f"Résultats Kaggle absents ({kaggle}). Importer ppe_artifacts.zip d'abord.")
    mc = _json(kaggle / "config" / "model_config.json")
    smoke = bool(mc.get("smoke_test"))
    if smoke and not draft:
        raise MissingResults("Les résultats importés proviennent d'un SMOKE TEST : livrables finaux refusés "
                             "(utiliser --draft uniquement pour tester la mise en page).")
    m = kaggle / "metrics"
    missing = []
    bench = root / "results" / "benchmark_cpu.json"
    demo_dir = root / "results" / "demo"
    demo = None
    if (demo_dir / "resume.json").exists():
        demo = {"resume": _json(demo_dir / "resume.json"),
                "persons": pd.read_csv(demo_dir / "tableau_conformite.csv"),
                "zones": pd.read_csv(demo_dir / "statistiques_zones.csv"),
                "events": pd.read_csv(demo_dir / "alertes.csv"),
                "frame": next(iter(sorted(demo_dir.glob("frame_*.jpg"))), None),
                "source": (demo_dir / "SOURCE.txt").read_text(encoding="utf-8") if (demo_dir / "SOURCE.txt").exists() else ""}
    else:
        missing.append("results/demo (vidéo annotée de démonstration : scripts/make_demo.py)")
    if not bench.exists():
        missing.append("results/benchmark_cpu.json (scripts/benchmark_cpu.py)")
    if missing and not draft:
        raise MissingResults("Éléments manquants : " + " ; ".join(missing))
    yolo_hist = kaggle / "history" / "yolo_results.csv"
    return Results(
        root=root, kaggle=kaggle, draft=draft, smoke=smoke,
        meta=yaml.safe_load((root / "livrables" / "meta.yaml").read_text(encoding="utf-8")),
        integrity=_json(m / "dataset_integrity.json"), labels=_json(m / "label_statistics.json"),
        leakage=_json(m / "split_leakage_report.json"), mapping=_json(m / "class_mapping_check.json"),
        yolo=_json(m / "yolo_metrics.json"), cnn=_json(m / "cnn_metrics.json"), e2e=_json(m / "compliance_e2e.json"),
        speed_kaggle=_json(m / "speed_kaggle.json"), run_cfg=_json(kaggle / "config" / "run_config.json"),
        model_cfg=mc, env=_json(kaggle / "provenance" / "environment.json"),
        cnn_hist=pd.read_csv(kaggle / "history" / "cnn_history.csv"),
        yolo_hist=pd.read_csv(yolo_hist) if yolo_hist.exists() else None,
        bench_cpu=_json(bench) if bench.exists() else None, demo=demo, missing=missing,
    )


def f(x, nd: int = 3, pct: bool = False, na: str = "n.d.") -> str:
    """Formatage français (virgule décimale)."""
    if x is None or (isinstance(x, float) and x != x):
        return na
    if pct:
        return f"{100 * x:.1f} %".replace(".", ",")
    if isinstance(x, int):
        return f"{x:,}".replace(",", " ")
    return f"{x:.{nd}f}".replace(".", ",")


def findings(r: "Results") -> dict:
    """Constats calculés à partir des métriques réelles, pour que le texte suive les résultats (et non l'inverse)."""
    yf, yc = r.yolo["finetuned"], r.yolo["coco_yolov8n"]
    d_ap50 = yf["AP50"] - yc["AP50"]
    if d_ap50 >= 0.01:
        yolo_txt = f"le fine-tuning améliore l'AP50 de {f(d_ap50)}"
    elif d_ap50 <= -0.01:
        yolo_txt = f"le fine-tuning dégrade l'AP50 de {f(-d_ap50)}"
    else:
        yolo_txt = (f"le fine-tuning n'apporte pas de gain mesurable (écart d'AP50 {f(d_ap50)}) : la classe personne est "
                    "déjà bien apprise sur COCO")
    band_empty = [a for a in ("helmet", "vest")
                  if abs(r.cnn[a]["thresholds_from_val"]["t_high"] - r.cnn[a]["thresholds_from_val"]["t_low"]) < 1e-9]
    m = r.e2e["matrix"]
    rows, cols = r.e2e["rows_gt"], r.e2e["cols_pred"]
    rc = m[rows.index("CONFORME")]
    n_conf = sum(rc)
    test = r.labels["test"]["gt_status"]
    n_test = sum(test.values())
    return {
        "d_ap50": d_ap50, "yolo_txt": yolo_txt,
        "band_empty": band_empty,  # attributs pour lesquels t_bas = t_haut (précision visée inatteignable)
        "conf_total": n_conf, "conf_ok": rc[cols.index("CONFORME")], "conf_false_alert": rc[cols.index("NON_CONFORME")],
        "share_non_conf": test.get("NON_CONFORME", 0) / n_test if n_test else None,
    }

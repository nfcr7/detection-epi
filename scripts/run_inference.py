"""Inférence en ligne de commande sur une image, un dossier d'images ou une vidéo.

Exemples :
    python scripts/run_inference.py data/samples/chantier.jpg
    python scripts/run_inference.py data/samples/ --zone "Batiment B - Logistique"
    python scripts/run_inference.py usine.mp4 --max-frames 600
Sorties (outputs/inference/<horodatage>/) : images/vidéo annotées, tableau de conformité,
alertes et statistiques par zone (CSV), résumé JSON (FPS mesuré, modèles utilisés).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe.config import load_config  # noqa: E402
from ppe.events import zone_statistics  # noqa: E402
from ppe.pipeline import PPEPipeline  # noqa: E402
from ppe.video import process_video  # noqa: E402

IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID = {".mp4", ".avi", ".mov", ".mkv"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("--zone", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--backend", choices=["auto", "pytorch", "openvino"], default="auto")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--require-trained", action="store_true", help="échouer si les modèles entraînés sont absents")
    a = ap.parse_args(argv)

    pipe = PPEPipeline(load_config(overrides={"models": {"backend": a.backend}}))
    info = pipe.status_summary()
    print("Modèles :", info)
    if a.require_trained and not pipe.models_ready:
        print("Modèles entraînés absents : importer ppe_artifacts.zip d'abord.")
        return 2
    zone = a.zone or pipe.zones.names[0]
    out = a.out or ROOT / "outputs" / "inference" / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    summary = {"source": str(a.source), "zone": zone, "models": info, "thresholds": {"t_low": pipe.t_low, "t_high": pipe.t_high}}

    if a.source.is_file() and a.source.suffix.lower() in VID:
        r = process_video(pipe, a.source, out / f"annote_{a.source.stem}.mp4", zone, max_frames=a.max_frames,
                          max_width=a.max_width, progress=lambda i, n: print(f"\r{i}/{n}", end="") if i % 25 == 0 else None)
        print()
        persons, events = r.pop("persons"), r.pop("events")
        summary.update(r)
    else:
        files = sorted(p for p in (a.source.iterdir() if a.source.is_dir() else [a.source]) if p.suffix.lower() in IMG)
        if not files:
            print("Aucune image/vidéo reconnue.")
            return 1
        rows, evs = [], []
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"Illisible : {f}")
                continue
            res = pipe.process_image(img, zone, source=f.name)
            cv2.imwrite(str(out / f"annote_{f.stem}.jpg"), res.annotated)
            p = pipe.session.events.persons_df(min_frames=1)
            p["source"] = f.name
            rows.append(p)
            evs.append(pipe.session.events.events_df())
            print(f"{f.name}: " + ", ".join(f"ID{x.track_id}={x.status}" for x in res.persons) or "aucune personne")
        persons = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        events = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame()
        summary["n_images"] = len(files)
    persons.to_csv(out / "tableau_conformite.csv", index=False, encoding="utf-8-sig")
    events.to_csv(out / "alertes.csv", index=False, encoding="utf-8-sig")
    zs = zone_statistics(persons, events)
    zs.to_csv(out / "statistiques_zones.csv", index=False, encoding="utf-8-sig")
    (out / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(zs.to_string(index=False))
    print(f"Sorties : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

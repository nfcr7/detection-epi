"""Produit la vidéo annotée de démonstration et le tableau de conformité (pipeline réel).

Usage : python scripts/make_demo.py <video.mp4> --source "Pexels, auteur X, URL, licence" [--zone ...]
        [--zones-split]  (affecte la moitié gauche de l'image au Bâtiment A et la droite au Bâtiment B)
Sorties : results/demo/ (vidéo annotée, tableau_conformite.csv, alertes.csv, statistiques_zones.csv,
          resume.json, frame_*.jpg représentative, SOURCE.txt).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe.config import load_config  # noqa: E402
from ppe.events import zone_statistics  # noqa: E402
from ppe.pipeline import PPEPipeline  # noqa: E402
from ppe.video import process_video  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--source", required=True, help="provenance et licence de la vidéo")
    ap.add_argument("--zone", default=None)
    ap.add_argument("--zones-split", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    ap.add_argument("--allow-untrained", action="store_true")
    a = ap.parse_args(argv)

    overrides = {}
    if a.zones_split:
        cfg0 = load_config()
        zones = cfg0["zones"]
        zones[0]["polygon"] = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]
        zones[1]["polygon"] = [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]
        overrides["zones"] = zones
    pipe = PPEPipeline(load_config(overrides=overrides))
    if not pipe.models_ready and not a.allow_untrained:
        print("Modèles entraînés absents : importer ppe_artifacts.zip (ou --allow-untrained pour un test technique).")
        return 2
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.jpg"):
        old.unlink()
    best = {"score": -1, "img": None, "idx": -1}

    def on_frame(res, i):
        nc = sum(p.status == "NON_CONFORME" for p in res.persons)
        ok = sum(p.status == "CONFORME" for p in res.persons)
        score = len(res.persons) + 2 * min(nc, 1) + 2 * min(ok, 1)  # image montrant si possible vert ET rouge
        if score > best["score"]:
            best.update(score=score, img=res.annotated.copy(), idx=i)

    zone = a.zone or pipe.zones.names[0]
    r = process_video(pipe, a.video, out / f"video_annotee_{a.video.stem}.mp4", zone, source_name=a.video.name,
                      max_frames=a.max_frames, max_width=a.max_width, on_frame=on_frame,
                      progress=lambda i, n: print(f"\r{i}/{n}", end="") if i % 25 == 0 else None)
    print()
    persons, events = r.pop("persons"), r.pop("events")
    persons.to_csv(out / "tableau_conformite.csv", index=False, encoding="utf-8-sig")
    events.to_csv(out / "alertes.csv", index=False, encoding="utf-8-sig")
    zone_statistics(persons, events).to_csv(out / "statistiques_zones.csv", index=False, encoding="utf-8-sig")
    if best["img"] is not None:
        cv2.imwrite(str(out / f"frame_{best['idx']:05d}.jpg"), best["img"], [cv2.IMWRITE_JPEG_QUALITY, 90])
    r.update(models=pipe.status_summary(), zone=zone, zones_split=a.zones_split)
    (out / "resume.json").write_text(json.dumps(r, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "SOURCE.txt").write_text(a.source, encoding="utf-8")
    print(f"{r['frames']} images, {r['processing_fps']:.1f} FPS, {len(persons)} personnes, {len(events)} alertes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

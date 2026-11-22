"""Mesure réelle des temps d'inférence sur le PC local (CPU), PyTorch et OpenVINO si disponible.

Usage : python scripts/benchmark_cpu.py [--images DOSSIER] [--n 30] [--imgsz 640]
Écrit results/benchmark_cpu.json. Les images de test doivent contenir des personnes pour mesurer
aussi la classification CNN ; à défaut, des images d'exemple d'Ultralytics sont utilisées.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe.config import load_config, resolve  # noqa: E402
from ppe.provenance import environment_info  # noqa: E402


def cpu_name() -> str:
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out or platform.processor()
    except Exception:
        return platform.processor()


def load_images(folder: Path | None, n: int):
    paths = []
    if folder:
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        import ultralytics
        paths = sorted((Path(ultralytics.__file__).parent / "assets").glob("*.jpg"))
    imgs = [cv2.imread(str(p)) for p in paths]
    imgs = [i for i in imgs if i is not None]
    return [imgs[k % len(imgs)] for k in range(n)], [str(p) for p in paths]


def bench(backend: str, imgs, imgsz: int) -> dict:
    from ppe.pipeline import PPEPipeline

    pipe = PPEPipeline(load_config(overrides={"models": {"backend": backend}, "detector": {"imgsz": imgsz}}))
    pipe.start_session("bench", pipe.zones.names[0], tracking=False)
    for im in imgs[:3]:
        pipe.process_frame(im, annotate=False)
    det, cls, tot, npers = [], [], [], []
    for im in imgs:
        t0 = time.perf_counter()
        r = pipe.process_frame(im, annotate=True)
        tot.append((time.perf_counter() - t0) * 1000)
        det.append(r.latency_ms["detection"])
        cls.append(r.latency_ms["classification"])
        npers.append(len(r.persons))
    return {"backend": backend, "detector": pipe.detector_kind, "classifier": pipe.classifier is not None,
            "detection_ms_median": statistics.median(det), "classification_ms_median": statistics.median(cls),
            "total_ms_median": statistics.median(tot), "total_ms_mean": statistics.mean(tot),
            "fps_median": 1000 / statistics.median(tot), "mean_persons": statistics.mean(npers), "n": len(imgs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_cpu.json")
    a = ap.parse_args(argv)
    imgs, paths = load_images(a.images, a.n)
    res = {"cpu": cpu_name(), "imgsz": a.imgsz, "images": paths[:20], "env": environment_info(), "runs": []}
    cfg = load_config()
    backends = ["pytorch"] + (["openvino"] if resolve(cfg["models"]["detector_openvino"]).exists() else [])
    for b in backends:
        r = bench(b, imgs, a.imgsz)
        res["runs"].append(r)
        print(json.dumps(r, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats : {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

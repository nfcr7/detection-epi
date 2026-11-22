"""Exporte le détecteur YOLO au format OpenVINO (accélération sur CPU/iGPU Intel, Apache-2.0).

Usage : python scripts/export_openvino.py [--imgsz 640] [--half]
Crée models/yolo_person_openvino_model/ (utilisé si backend = openvino dans l'application).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppe.config import load_config, resolve  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="poids FP16 (plus petits ; précision à revalider)")
    a = ap.parse_args(argv)
    cfg = load_config()
    src = resolve(cfg["models"]["detector"])
    if not src.exists():
        print(f"{src} absent : importer d'abord ppe_artifacts.zip.")
        return 1
    from ultralytics import YOLO

    out = Path(YOLO(str(src)).export(format="openvino", imgsz=a.imgsz, half=a.half, dynamic=False))
    dst = resolve(cfg["models"]["detector_openvino"])
    if out.resolve() != dst.resolve():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(out), dst)
    print(f"Modèle OpenVINO : {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

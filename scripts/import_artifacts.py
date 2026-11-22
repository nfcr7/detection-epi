"""Extrait, valide et intègre l'archive ppe_artifacts.zip produite par le notebook Kaggle.

Usage :
    python scripts/import_artifacts.py chemin/vers/ppe_artifacts.zip
Options : --dry-run (valider sans installer), --allow-smoke (accepter une archive de smoke-test),
          --dest (racine du projet, défaut : dépôt courant)
Vérifications : structure de l'archive (pas de chemins dangereux), sommes SHA-256 du manifeste,
fichiers obligatoires, empreinte du code partagé (prétraitement/architecture/classes identiques),
chargement effectif des deux modèles et inférence sur une image de test.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe.constants import ATTRIBUTES, CNN_INPUT_SIZE  # noqa: E402
from ppe.provenance import code_hash, sha256_file  # noqa: E402

REQUIRED = [
    "manifest.json", "models/yolo_person.pt", "models/cnn_ppe.pt", "config/model_config.json",
    "config/class_mapping.json", "metrics/yolo_metrics.json", "metrics/cnn_metrics.json",
    "metrics/compliance_e2e.json", "history/cnn_history.csv", "provenance/dataset.json",
    "provenance/environment.json",
]
MAX_TOTAL_BYTES = 2_000_000_000


class ImportErrorPPE(Exception):
    pass


def safe_extract(zip_path: Path, dest: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        total = 0
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts or (p.parts and p.parts[0] != "ppe_artifacts"):
                raise ImportErrorPPE(f"Chemin refusé dans l'archive : {info.filename}")
            total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise ImportErrorPPE(f"Archive trop volumineuse une fois extraite ({total / 1e9:.1f} Go)")
        z.extractall(dest)
    return dest / "ppe_artifacts"


def validate(art: Path, allow_smoke: bool, force_code: bool) -> dict:
    report: dict = {"errors": [], "warnings": []}
    missing = [r for r in REQUIRED if not (art / r).exists()]
    if missing:
        raise ImportErrorPPE(f"Fichiers obligatoires manquants : {missing}")
    manifest = json.loads((art / "manifest.json").read_text(encoding="utf-8"))
    bad = [rel for rel, meta in manifest["files"].items()
           if not (art / rel).exists() or sha256_file(art / rel) != meta["sha256"]]
    if bad:
        raise ImportErrorPPE(f"Sommes SHA-256 invalides ou fichiers absents : {bad[:10]}")
    extra = sorted({p.relative_to(art).as_posix() for p in art.rglob("*") if p.is_file()}
                   - set(manifest["files"]) - {"manifest.json"})
    if extra:
        report["warnings"].append(f"Fichiers non référencés dans le manifeste : {extra[:10]}")
    report["n_files"] = len(manifest["files"])

    mc = json.loads((art / "config" / "model_config.json").read_text(encoding="utf-8"))
    if mc.get("smoke_test") or manifest.get("smoke_test"):
        msg = "Archive issue d'un SMOKE TEST (résultats non significatifs)."
        if not allow_smoke:
            raise ImportErrorPPE(msg + " Utiliser --allow-smoke pour un test technique uniquement.")
        report["warnings"].append(msg)
    local_hash = code_hash()
    if mc.get("code_hash") != local_hash:
        msg = (f"Empreinte du code différente (archive {str(mc.get('code_hash'))[:12]} ≠ local {local_hash[:12]}) : "
               "prétraitement/architecture potentiellement différents.")
        if not force_code:
            raise ImportErrorPPE(msg + " Régénérer le notebook ou utiliser --force-code.")
        report["warnings"].append(msg)
    cnn = mc["cnn"]
    if list(cnn["attributes"]) != list(ATTRIBUTES) or int(cnn["input_size"]) != CNN_INPUT_SIZE:
        raise ImportErrorPPE(f"Configuration CNN incompatible : {cnn}")
    for a in ATTRIBUTES:
        th = mc["thresholds"][a]
        if not (0 <= th["t_low"] <= th["t_opt"] <= th["t_high"] <= 1):
            raise ImportErrorPPE(f"Seuils incohérents pour {a} : {th}")

    # Chargement réel des modèles
    import numpy as np
    import torch

    from ppe.cnn import load_checkpoint
    from ppe.preprocess import prepare_batch

    model, cfg = load_checkpoint(art / "models" / "cnn_ppe.pt")
    with torch.inference_mode():
        out = torch.sigmoid(model(prepare_batch(np.zeros((480, 640, 3), np.uint8), [(100, 50, 300, 450)])))
    if tuple(out.shape) != (1, len(ATTRIBUTES)):
        raise ImportErrorPPE(f"Sortie CNN inattendue : {tuple(out.shape)}")
    report["cnn_arch"] = cfg["arch"]

    from ultralytics import YOLO

    y = YOLO(str(art / "models" / "yolo_person.pt"))
    names = dict(y.names) if isinstance(y.names, dict) else dict(enumerate(y.names))
    if names != {0: "person"}:
        raise ImportErrorPPE(f"Classes YOLO inattendues : {names}")
    y.predict(np.zeros((320, 320, 3), np.uint8), imgsz=320, verbose=False, device="cpu")
    report["yolo_names"] = names
    report["model_config"] = mc
    return report


def install(art: Path, dest: Path, zip_path: Path, report: dict) -> None:
    models = dest / "models"
    results = dest / "results" / "kaggle"
    models.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    existing = [models / n for n in ("yolo_person.pt", "cnn_ppe.pt", "model_config.json") if (models / n).exists()]
    if existing:
        bak = models / f"backup_{stamp}"
        bak.mkdir()
        for p in existing:
            shutil.move(str(p), bak / p.name)
        print(f"Anciens modèles sauvegardés dans {bak}")
    shutil.copyfile(art / "models" / "yolo_person.pt", models / "yolo_person.pt")
    shutil.copyfile(art / "models" / "cnn_ppe.pt", models / "cnn_ppe.pt")
    shutil.copyfile(art / "config" / "model_config.json", models / "model_config.json")
    if results.exists():
        shutil.rmtree(results)
    shutil.copytree(art, results)
    (models / "IMPORTED.json").write_text(json.dumps({
        "imported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "source_zip": str(zip_path), "source_zip_sha256": sha256_file(zip_path),
        "smoke_test": report["model_config"].get("smoke_test", False),
        "code_hash": report["model_config"].get("code_hash"), "warnings": report["warnings"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def summary(art: Path) -> None:
    def load(rel):
        p = art / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    y, c, e = load("metrics/yolo_metrics.json"), load("metrics/cnn_metrics.json"), load("metrics/compliance_e2e.json")
    print("\n=== Résumé des métriques (lues dans l'archive) ===")
    if y.get("finetuned_ultralytics_test"):
        f = y["finetuned_ultralytics_test"]
        print(f"YOLO test : mAP50={f['mAP50']:.3f} mAP50-95={f['mAP50_95']:.3f} P={f['precision']:.3f} R={f['recall']:.3f}")
    for tag in ("finetuned", "coco_yolov8n"):
        if tag in y:
            print(f"  {tag:13s} AP50={y[tag]['AP50']:.3f} IoU moyen={y[tag].get('mean_iou_matched') or float('nan'):.3f}")
    for a in ATTRIBUTES:
        if a in c:
            m = c[a]["test_at_t_opt"]
            print(f"CNN {a:6s} : P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} AUC={m['roc_auc'] or float('nan'):.3f}")
    if e:
        print(f"Bout en bout : rappel infractions={e.get('violation_recall')}, précision={e.get('violation_precision_vs_known')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--dest", type=Path, default=ROOT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-smoke", action="store_true")
    ap.add_argument("--force-code", action="store_true")
    args = ap.parse_args(argv)
    if not args.zip.exists():
        print(f"Archive introuvable : {args.zip}")
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        try:
            art = safe_extract(args.zip, Path(tmp))
            report = validate(art, args.allow_smoke, args.force_code)
        except (ImportErrorPPE, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as e:
            print(f"ÉCHEC de validation : {e}")
            return 1
        for w in report["warnings"]:
            print(f"AVERTISSEMENT : {w}")
        print(f"Validation OK : {report['n_files']} fichiers, CNN {report['cnn_arch']}, YOLO {report['yolo_names']}")
        summary(art)
        if args.dry_run:
            print("--dry-run : rien n'a été installé.")
            return 0
        install(art, args.dest, args.zip.resolve(), report)
        print(f"Modèles installés dans {args.dest / 'models'} ; résultats dans {args.dest / 'results' / 'kaggle'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

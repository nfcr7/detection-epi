"""Génère notebooks/train_ppe.ipynb en y embarquant le code du package ``ppe``.

Le notebook est ainsi autonome (un seul fichier à importer sur Kaggle) tout en garantissant que
l'architecture, les classes et le prétraitement sont exactement ceux de l'application locale.
Usage : python scripts/build_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppe import __version__  # noqa: E402
from ppe.provenance import code_hash  # noqa: E402

ULTRALYTICS_VERSION = "8.4.216"
OUT = ROOT / "notebooks" / "train_ppe.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def package_files() -> list[Path]:
    files = sorted((ROOT / "ppe").rglob("*.py"))
    return [f for f in files if "__pycache__" not in f.parts]


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "isGpuEnabled": True},
    })
    cells = [md(f"""# Projet 11 — Détection du non-port des EPI : entraînement YOLO + CNN (Kaggle)

**Mode d'emploi (Kaggle)** : *Settings → Accelerator → GPU* (T4 ou P100) et *Settings → Internet → On*,
puis **Run All**. Durée indicative : dépend du GPU attribué (les temps réels sont mesurés et exportés).

Le notebook :
1. installe Ultralytics {ULTRALYTICS_VERSION} et vérifie le GPU ;
2. accède au dataset **SH17** (`mugheesahmad/sh17-dataset-for-ppe-detection`, CC BY-NC-SA 4.0) via `kagglehub`
   (sans identifiant sur Kaggle) — à défaut : *Add Input* → rechercher « SH17 » → *Add* ;
3. vérifie l'intégrité des annotations et la correspondance des classes ;
4. réduit les images (1280 px), regroupe les quasi-doublons (dHash) et réalise un **split groupé sans fuite** ;
5. entraîne **YOLOv8n** (classe *person*) et l'évalue (mAP50, mAP50-95, IoU, comparaison avec YOLOv8n COCO) ;
6. construit les recadrages de personnes et leurs labels *casque porté / gilet porté* ;
7. entraîne **MobileNetV3-Small** multi-label et l'évalue (P/R/F1, matrices de confusion, ROC, seuils) ;
8. évalue la **conformité de bout en bout** et la vitesse d'inférence ;
9. exporte **`/kaggle/working/ppe_artifacts.zip`** (modèles, configuration, métriques, graphiques, provenance).

Chaque étape est enregistrée dans `state.json` : relancer le notebook après une interruption reprend
là où il s'est arrêté (YOLO reprend depuis `last.pt`, le CNN depuis son dernier checkpoint).

Code embarqué : package `ppe` v{__version__}, empreinte des fichiers critiques `{code_hash()[:16]}…`
(généré par `scripts/build_notebook.py` — ne pas modifier le code ici, modifier le dépôt puis régénérer)."""),
             md("## 1. Paramètres"),
             code("""# ---- Paramètres principaux (valeurs par défaut adaptées à un GPU Kaggle gratuit) ----
SMOKE_TEST   = False   # True : exécution éclair sur 60 images pour vérifier le notebook (résultats NON significatifs)
YOLO_EPOCHS  = 60      # patience 15 (arrêt anticipé)
CNN_EPOCHS   = 25      # patience 6
YOLO_IMGSZ   = 640
YOLO_BATCH   = 32
MAX_SIDE     = 1280    # réduction des images SH17 (jusqu'à 8192 px) avant entraînement
ALLOW_CPU    = False   # autoriser l'exécution sans GPU (très lent)
DATASET_PATH = None    # chemin explicite du dataset si attaché manuellement (sinon détection automatique)
"""),
             md("## 2. Diagnostic préalable (GPU, Internet, disque, dataset)\n"
                "Cette cellule vérifie les causes d'échec les plus fréquentes sur Kaggle et indique quoi corriger."),
             code("""import os, sys, shutil, platform, urllib.request
problems, warnings_ = [], []
print("Python", platform.python_version())
# --- GPU : présent ET réellement utilisable (le P100 n'est plus supporté par les PyTorch récents)
import torch
print("torch", torch.__version__, "| CUDA compilé", torch.version.cuda)
if torch.cuda.is_available():
    name, cap = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    print(f"GPU : {name} (sm_{cap[0]}{cap[1]}) | architectures supportées par ce torch : {torch.cuda.get_arch_list()}")
    try:
        x = torch.randn(8, 3, 64, 64, device="cuda")
        y = torch.nn.Conv2d(3, 8, 3).cuda()(x).sum().item()
        torch.cuda.synchronize()
        print("Test de calcul GPU : OK")
    except Exception as e:
        problems.append(f"Le GPU {name} est détecté mais INUTILISABLE avec torch {torch.__version__} ({str(e)[:120]}). "
                        "Correction : Settings → Accelerator → « GPU T4 x2 » (le P100 n'est plus supporté).")
elif not (ALLOW_CPU or SMOKE_TEST):
    problems.append("Aucun GPU : panneau de droite Settings → Accelerator → « GPU T4 x2 », puis relancer.")
# --- Internet (pip + téléchargement des poids YOLO)
try:
    urllib.request.urlopen("https://pypi.org/simple/ultralytics/", timeout=15)
    print("Internet : OK")
except Exception as e:
    problems.append("Internet désactivé ou bloqué : Settings → Internet → On. Si l'option est grisée, il faut vérifier "
                    "le compte Kaggle par téléphone (Settings du compte → Phone verification). " f"[{str(e)[:80]}]")
# --- Disque
for d in ("/kaggle/working", "/tmp"):
    if os.path.isdir(d):
        free = shutil.disk_usage(d).free / 1e9
        print(f"Espace libre {d} : {free:.0f} Go")
        if d == "/tmp" and free < 15:
            warnings_.append(f"Peu d'espace dans /tmp ({free:.0f} Go) : la préparation des images en demande ~5 Go.")
# --- Dataset déjà attaché ?
inputs = sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else []
print("Données attachées (/kaggle/input) :", inputs or "aucune")
if not DATASET_PATH and not any("sh17" in i.lower() for i in inputs):
    warnings_.append("SH17 n'est pas attaché : le notebook va essayer kagglehub (peut télécharger ~14 Go). "
                     "Recommandé : panneau de droite → Add Input → rechercher « SH17 Dataset for PPE Detection » → Add.")
for w in warnings_:
    print("⚠", w)
if problems:
    raise RuntimeError("\\n\\n".join(["PROBLÈMES À CORRIGER AVANT DE RELANCER :"] + problems))
print("Diagnostic : OK")
"""),
             md("## 3. Installation"),
             code(f"""import subprocess, sys, os
if os.environ.get("PPE_SKIP_PIP") != "1":  # (variable utilisée uniquement par le smoke-test local)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics=={ULTRALYTICS_VERSION}", "lap>=0.5.12"],
                       capture_output=True, text=True)
    print(r.stdout[-2000:]); print(r.stderr[-3000:])
    if r.returncode != 0:
        raise RuntimeError("Échec de pip install (voir ci-dessus). Vérifier Settings → Internet → On.")
import os, torch, ultralytics, platform
os.environ["WANDB_MODE"] = "disabled"
print("Python", platform.python_version(), "| torch", torch.__version__, "| ultralytics", ultralytics.__version__)
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0), "| CUDA", torch.version.cuda)
else:
    msg = "Aucun GPU CUDA détecté : Settings → Accelerator → GPU."
    if not (ALLOW_CPU or SMOKE_TEST):
        raise RuntimeError(msg)
    print("ATTENTION :", msg)
!nvidia-smi || true
"""),
             md("## 4. Code source partagé (package `ppe`, identique à l'application locale)")]
    files = package_files()
    dirs = sorted({f.parent.relative_to(ROOT).as_posix() for f in files})
    cells.append(code("import os, sys\nSRC = '/kaggle/working/ppe_src' if os.path.isdir('/kaggle/working') else os.path.abspath('ppe_src')\n"
                      + "".join(f"os.makedirs(os.path.join(SRC, '{d}'), exist_ok=True)\n" for d in dirs)
                      + "sys.path.insert(0, SRC)\nos.chdir(SRC)\nprint(SRC)"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        src = f.read_text(encoding="utf-8")
        cells.append(code(f"%%writefile {rel}\n{src}"))
    cells += [
        code("""import importlib, json
import ppe
from ppe.provenance import code_hash
from ppe.training.runner import Runner, RunConfig
print("ppe", ppe.__version__, "| empreinte code", code_hash()[:16])
on_kaggle = os.path.isdir('/kaggle/working')
base_out = '/kaggle/working' if on_kaggle else os.path.abspath('kaggle_out')
cfg = RunConfig(
    work_dir='/tmp/ppe_work' if on_kaggle else os.path.abspath('ppe_work'),
    out_dir=os.path.join(base_out, 'ppe_out'), zip_path=os.path.join(base_out, 'ppe_artifacts.zip'),
    dataset_path=DATASET_PATH, max_side=MAX_SIDE, yolo_epochs=YOLO_EPOCHS, yolo_imgsz=YOLO_IMGSZ,
    yolo_batch=YOLO_BATCH, cnn_epochs=CNN_EPOCHS, workers=min(4, os.cpu_count() or 2), smoke_test=SMOKE_TEST)
if SMOKE_TEST:
    cfg.limit_images, cfg.yolo_epochs, cfg.cnn_epochs, cfg.yolo_imgsz = 60, 1, 1, 320
    cfg.work_dir += '_smoke'; cfg.out_dir += '_smoke'; cfg.zip_path = cfg.zip_path.replace('.zip', '_SMOKE.zip')
R = Runner(cfg)
print(json.dumps(R.state['done']))"""),
        md("## 5. Accès au dataset SH17 et vérification d'intégrité"),
        code("root = R.step_locate()\nintegrity = R.step_verify()"),
        md("## 6. Réduction des images et dHash\nLes images SH17 vont jusqu'à 8192×5462 px : on les réduit à 1280 px "
           "(côté max) une seule fois, ce qui accélère fortement l'entraînement. Les labels YOLO sont normalisés, donc inchangés."),
        code("meta = R.step_preprocess()\nmeta.head()"),
        md("## 7. Contrôle de la correspondance des classes\nLes indices sont ceux de `sh17.yaml` "
           "(0 person, 10 helmet, 12 head, 16 safety-vest). On vérifie empiriquement que les têtes sont dans des "
           "personnes, que les casques recouvrent des têtes et que les gilets sont dans des personnes."),
        code("mapping = R.step_check_mapping()"),
        md("## 8. Split groupé train/val/test sans fuite\nLes quasi-doublons (distance de Hamming dHash ≤ 6) "
           "sont regroupés et chaque groupe est affecté entièrement à un seul split. Le rapport mesure aussi "
           "la fuite présente dans le split officiel."),
        code("leak = R.step_split()"),
        md("## 9. Entraînement YOLOv8n (détection des personnes)"),
        code("yolo_yaml = R.step_yolo_data()\nbest_yolo = R.step_train_yolo()"),
        md("## 10. Évaluation YOLO sur le split test (mAP, IoU) et comparaison avec YOLOv8n COCO"),
        code("yolo_metrics = R.step_eval_yolo()"),
        md("## 11. Recadrages des personnes et labels « casque porté » / « gilet porté »\n"
           "Casque porté = un casque recouvre la **tête de cette personne** (et non un casque présent dans l'image). "
           "Tête invisible → label inconnu (masqué dans la perte). Une planche d'exemples est exportée pour vérification visuelle."),
        code("label_stats = R.step_crops()\nfrom IPython.display import Image, display\n"
             "display(Image(filename=str(R.art / 'plots' / 'label_examples.png')))"),
        md("## 12. Entraînement du CNN MobileNetV3-Small multi-label"),
        code("cnn_info = R.step_train_cnn()"),
        md("## 13. Évaluation du CNN (seuils calibrés sur validation, métriques sur test)"),
        code("cnn_metrics = R.step_eval_cnn()\nfor p in ['cnn_learning_curves.png', 'cnn_cm_helmet.png', 'cnn_cm_vest.png', 'cnn_roc_pr_test.png']:\n"
             "    display(Image(filename=str(R.art / 'plots' / p)))"),
        md("## 14. Conformité de bout en bout (YOLO → CNN → règles) sur le split test"),
        code("e2e = R.step_e2e()\ndisplay(Image(filename=str(R.art / 'plots' / 'e2e_compliance_cm.png')))"),
        md("## 15. Vitesse d'inférence (GPU et CPU Kaggle)\nLa vitesse sur le PC cible (i7-1165G7) est mesurée localement "
           "par `scripts/benchmark_cpu.py`."),
        code("speed = R.step_speed()"),
        md("## 16. Exemples de prédictions sur le test"),
        code("examples = R.step_examples()\nfor e in examples[:4]:\n    display(Image(filename=str(R.art / 'examples' / e), width=700))"),
        md("## 17. Export de l'archive `ppe_artifacts.zip`\nÀ télécharger depuis l'onglet *Output* (ou le lien ci-dessous), "
           "puis en local : `python scripts/import_artifacts.py ppe_artifacts.zip`."),
        code("zp = R.step_export()\ntry:\n    from IPython.display import FileLink\n    os.chdir(os.path.dirname(str(zp)))\n"
             "    display(FileLink(os.path.basename(str(zp))))\nexcept Exception as e:\n    print(zp, e)"),
    ]
    nb.cells = cells
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.validate(nb)
    nbf.write(nb, OUT)
    print(f"Notebook écrit : {OUT} ({len(nb.cells)} cellules)")


if __name__ == "__main__":
    main()

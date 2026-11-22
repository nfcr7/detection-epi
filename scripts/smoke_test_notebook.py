"""Exécute réellement notebooks/train_ppe.ipynb en local (CPU) en mode SMOKE_TEST sur un mini-dataset
synthétique, puis valide l'archive produite avec import_artifacts.py (--dry-run --allow-smoke).

Objectif : vérifier que le notebook tourne de bout en bout AVANT de le lancer sur Kaggle.
Les métriques obtenues n'ont aucune valeur expérimentale.
Usage : python scripts/smoke_test_notebook.py [--workdir DOSSIER]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    work = a.workdir or Path(tempfile.mkdtemp(prefix="ppe_smoke_"))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_sh17

    data = make_synthetic_sh17.main([str(work / "sh17_synthetic"), "-n", "48"])
    nb = nbformat.read(ROOT / "notebooks" / "train_ppe.ipynb", as_version=4)
    params = nb.cells[2]
    assert "SMOKE_TEST" in params.source, "cellule de paramètres introuvable"
    params.source = (params.source.replace("SMOKE_TEST   = False", "SMOKE_TEST   = True")
                     .replace("ALLOW_CPU    = False", "ALLOW_CPU    = True")
                     .replace("DATASET_PATH = None", f"DATASET_PATH = r'{data.resolve()}'"))
    # pas de pip install en local (dépendances déjà présentes dans le venv)
    import os
    os.environ["PPE_SKIP_PIP"] = "1"  # hérité par le noyau Jupyter
    for c in nb.cells:
        if c.cell_type == "code" and "!nvidia-smi" in c.source:
            c.source = c.source.replace("!nvidia-smi || true", "")
    t0 = time.time()
    client = NotebookClient(nb, timeout=a.timeout, kernel_name="python3", resources={"metadata": {"path": str(work)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, work / "train_ppe_executed.ipynb")
    print(f"Notebook exécuté en {time.time() - t0:.0f}s ; copie exécutée : {work / 'train_ppe_executed.ipynb'}")
    zips = list(work.rglob("ppe_artifacts_SMOKE.zip"))
    if not zips:
        print("ÉCHEC : archive non produite")
        return 1
    print(f"Archive : {zips[0]}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "import_artifacts.py"), str(zips[0]),
                        "--dry-run", "--allow-smoke"])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())

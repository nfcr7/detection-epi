"""Génère les livrables académiques à partir des résultats réels importés.

Prérequis : python scripts/import_artifacts.py ppe_artifacts.zip ; python scripts/benchmark_cpu.py ;
            python scripts/make_demo.py <video>
Usage     : python scripts/make_deliverables.py            -> livrables/
            python scripts/make_deliverables.py --draft --kaggle-dir X --out Y   (test de mise en page uniquement)
Produit   : rapport (DOCX + PDF, 4 pages max, vérifié), présentation PPTX (+ PDF), script oral, figures, aperçus PNG.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from deliverables import figures, render, report, slides  # noqa: E402
from deliverables.data import MissingResults, load  # noqa: E402

MAX_PAGES = 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true", help="autorise smoke-test / éléments manquants (BROUILLON filigrané)")
    ap.add_argument("--kaggle-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "livrables")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = load(ROOT, draft=a.draft, kaggle_dir=a.kaggle_dir)
    except MissingResults as e:
        print(f"Impossible de générer les livrables : {e}")
        return 1
    for m in r.missing:
        print(f"AVERTISSEMENT (brouillon) : manquant -> {m}")
    out = a.out
    figs = figures.make_all(r, out / "figures")

    # ---------------- rapport : ajustement de l'échelle des figures pour tenir en 4 pages
    docx = out / "rapport_projet11_EPI.docx"
    pdf = out / "rapport_projet11_EPI.pdf"
    scale, pages = 1.0, None
    for _ in range(6):
        report.build(r, figs, docx, scale)
        if a.no_pdf:
            break
        render.docx_to_pdf(docx, pdf)
        pages = render.pdf_pages(pdf)
        print(f"Rapport : {pages} page(s) (échelle figures {scale:.2f})")
        if pages <= MAX_PAGES:
            break
        scale *= 0.92
    if pages and pages > MAX_PAGES:
        print(f"ÉCHEC : le rapport fait {pages} pages (> {MAX_PAGES}).")
        return 2
    if pages:
        render.pdf_to_images(pdf, out / "apercus", "rapport")

    # ---------------- présentation
    pptx = out / "presentation_projet11_EPI.pptx"
    _, script = slides.build(r, figs, pptx)
    slides.write_script(script, out / "script_oral.md")
    if not a.no_pdf:
        ppdf = render.pptx_to_pdf(pptx, out / "presentation_projet11_EPI.pdf")
        render.pdf_to_images(ppdf, out / "apercus", "slide")
        print(f"Présentation : {render.pdf_pages(ppdf)} diapositives")

    # ---------------- résultats complémentaires (copies des sorties réelles)
    if r.demo and not a.draft:
        demo = ROOT / "results" / "demo"
        for name in ("tableau_conformite.csv", "statistiques_zones.csv", "alertes.csv"):
            shutil.copyfile(demo / name, out / name)
        for v in demo.glob("*.mp4"):
            shutil.copyfile(v, out / v.name)
    print(f"Livrables écrits dans {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

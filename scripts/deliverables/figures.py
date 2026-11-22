"""Figures des livrables (matplotlib, statiques pour impression).

Palette : catégorielles = slots 1-2 de la palette de référence validée (bleu, orange) ;
statuts de conformité = vert / rouge / jaune, toujours accompagnés d'un libellé.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .data import Results  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1f", "#52514e", "#e4e3df"
STATUS = {"CONFORME": "#2e9e44", "NON_CONFORME": "#d93025", "INDETERMINE": "#e0a800"}
plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6})


def architecture(path: Path) -> Path:
    """Schéma du pipeline (figure conceptuelle, pas un résultat)."""
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 26); ax.axis("off")
    steps = [("Entrée", "webcam, vidéo\nou image"), ("1. YOLOv8n", "personnes\n+ ByteTrack"),
             ("2. ROI", "recadrage\n+10 %, 224 px"), ("3. CNN", "MobileNetV3-S\nP(casque), P(gilet)"),
             ("4. Règles", "EPI par zone,\nseuils, visibilité"), ("5. Sorties", "boîtes, alertes,\nstats, CSV, vidéo")]
    w, gap = 14.2, 2.6
    for i, (t, s) in enumerate(steps):
        x = 1 + i * (w + gap)
        face = "#2b2f36" if i in (1, 3) else "#f1f0ec"
        tc = "white" if i in (1, 3) else INK
        ax.add_patch(FancyBboxPatch((x, 4), w, 18, boxstyle="round,pad=0.4,rounding_size=2", fc=face, ec="#9a988f", lw=.8))
        ax.text(x + w / 2, 17.2, t, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc)
        ax.text(x + w / 2, 9.6, s, ha="center", va="center", fontsize=7.4, color=tc, linespacing=1.15)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + .3, 13), (x + w + gap - .3, 13), arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1))
    fig.savefig(path, dpi=220, bbox_inches="tight"); plt.close(fig)
    return path


def detector_comparison(r: Results, path: Path) -> Path:
    keys = [("AP50", "AP50"), ("AP50_95", "AP50-95"), ("recall", "Rappel\n(conf. %.2f)" % r.yolo["finetuned"]["at_conf"]),
            ("precision", "Précision\n(conf. %.2f)" % r.yolo["finetuned"]["at_conf"])]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    xs = range(len(keys))
    for off, tag, col, lab in ((-0.19, "coco_yolov8n", ORANGE, "YOLOv8n COCO"), (0.19, "finetuned", BLUE, "YOLOv8n fine-tuné SH17")):
        vals = [r.yolo[tag].get(k) or 0 for k, _ in keys]
        bars = ax.bar([x + off for x in xs], vals, 0.36, color=col, label=lab, edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + .015, f"{v:.2f}".replace(".", ","), ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(list(xs), [l for _, l in keys], fontsize=7.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score (test)")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)
    return path


def cnn_scores(r: Results, path: Path) -> Path:
    metrics = [("precision", "Précision\n(porté)"), ("recall", "Rappel\n(porté)"), ("f1", "F1"),
               ("recall_absent", "Rappel\n(absent)"), ("roc_auc", "AUC")]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    xs = range(len(metrics))
    for off, a, col, lab in ((-0.19, "helmet", BLUE, "Casque"), (0.19, "vest", ORANGE, "Gilet")):
        vals = [r.cnn[a]["test_at_t_opt"].get(k) or 0 for k, _ in metrics]
        bars = ax.bar([x + off for x in xs], vals, 0.36, color=col, label=lab, edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + .015, f"{v:.2f}".replace(".", ","), ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(list(xs), [l for _, l in metrics], fontsize=7.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score (test, seuil t_opt)")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)
    return path


def zone_bars(r: Results, path: Path) -> Path | None:
    if not r.demo or r.demo["zones"].empty:
        return None
    z = r.demo["zones"]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    left = [0] * len(z)
    for col, key, lab in (("conformes", "CONFORME", "Conformes"), ("non_conformes", "NON_CONFORME", "Non conformes"),
                          ("indetermines", "INDETERMINE", "Indéterminés")):
        ax.barh(z["zone"], z[col], left=left, color=STATUS[key], label=lab, edgecolor="white", linewidth=1.5)
        left = [a + b for a, b in zip(left, z[col])]
    ax.set_xlabel("Personnes suivies (uniques)")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(path, dpi=220); plt.close(fig)
    return path


def make_all(r: Results, out: Path) -> dict[str, Path | None]:
    out.mkdir(parents=True, exist_ok=True)
    return {"architecture": architecture(out / "architecture.png"),
            "detector": detector_comparison(r, out / "detecteur_comparaison.png"),
            "cnn": cnn_scores(r, out / "cnn_scores.png"),
            "zones": zone_bars(r, out / "zones_demo.png")}

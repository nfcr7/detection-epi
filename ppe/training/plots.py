"""Graphiques d'évaluation (matplotlib, backend sans affichage)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FR = {"helmet": "Casque", "vest": "Gilet"}


def learning_curves(history: pd.DataFrame, path: Path, attributes=("helmet", "vest")) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.epoch, history.train_loss, "o-", label="train")
    ax[0].plot(history.epoch, history.val_loss, "s-", label="validation")
    ax[0].set(xlabel="Époque", ylabel="BCE masquée", title="Perte CNN")
    ax[0].legend(); ax[0].grid(alpha=.3)
    for a in attributes:
        ax[1].plot(history.epoch, history[f"val_f1_{a}"], "o-", label=f"F1 {FR.get(a, a)}")
    ax[1].set(xlabel="Époque", ylabel="F1 (seuil 0,5)", title="F1 validation", ylim=(0, 1))
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def confusion(cm, xl, yl, title: str, path: Path, xlabel="Prédit", ylabel="Réel") -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * cm.shape[1], 1.4 + 1.1 * cm.shape[0]))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(cm.shape[1]), xl, rotation=20, ha="right")
    ax.set_yticks(range(cm.shape[0]), yl)
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > vmax / 2 else "black")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def roc_pr(y_by_attr: dict, p_by_attr: dict, path: Path) -> None:
    from sklearn.metrics import precision_recall_curve, roc_curve, auc

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a in y_by_attr:
        y, p = y_by_attr[a], p_by_attr[a]
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{FR.get(a, a)} (AUC={auc(fpr, tpr):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=FR.get(a, a))
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="ROC (test)")
    ax[1].set(xlabel="Rappel", ylabel="Précision", title="Précision-Rappel (test)")
    for x in ax:
        x.legend(); x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def yolo_curves(results_csv: Path, path: Path) -> None:
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in ("train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss"):
        if c in df:
            ax[0].plot(df["epoch"], df[c], label=c)
    ax[0].set(xlabel="Époque", title="Pertes YOLO"); ax[0].legend(); ax[0].grid(alpha=.3)
    for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"):
        if c in df:
            ax[1].plot(df["epoch"], df[c], label=c.replace("metrics/", ""))
    ax[1].set(xlabel="Époque", title="Métriques validation YOLO", ylim=(0, 1)); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def iou_hist(ious, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(ious, bins=30, range=(0.5, 1.0), color="#3b6ea5")
    ax.set(xlabel="IoU (détections appariées, IoU ≥ 0,5)", ylabel="Nombre", title="Distribution de l'IoU — test")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def label_examples(crops: pd.DataFrame, crop_dir: Path, path: Path, per_class: int = 6, seed: int = 0) -> None:
    """Planche de vérification visuelle des labels dérivés."""
    import cv2

    groups = [("helmet", 1, "Casque porté"), ("helmet", 0, "Tête sans casque"), ("helmet", -1, "Tête non visible"),
              ("vest", 1, "Gilet porté"), ("vest", 0, "Sans gilet"), ("vest", -1, "Gilet ambigu")]
    fig, axes = plt.subplots(len(groups), per_class, figsize=(per_class * 1.6, len(groups) * 2.2))
    for gi, (a, v, title) in enumerate(groups):
        sub = crops[crops[a] == v]
        sub = sub.sample(min(per_class, len(sub)), random_state=seed) if len(sub) else sub
        for j in range(per_class):
            ax = axes[gi, j]
            ax.axis("off")
            if j < len(sub):
                r = sub.iloc[j]
                img = cv2.imread(str(Path(crop_dir) / r["crop"]))
                if img is not None:
                    cv2.rectangle(img, (int(r.bx1), int(r.by1)), (int(r.bx2), int(r.by2)), (0, 255, 0), 2)
                    ax.imshow(img[..., ::-1])
            if j == 0:
                ax.set_title(f"{title} ({len(crops[crops[a] == v])})", fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

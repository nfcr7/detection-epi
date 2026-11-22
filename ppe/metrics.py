"""Métriques : classification binaire, sélection de seuils, IoU de détection, conformité de bout en bout."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .geometry import greedy_match, iou_matrix


def binary_metrics(y_true: Sequence[int], p: Sequence[float], threshold: float = 0.5) -> dict:
    from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
        "accuracy": float((yhat == y).mean()) if len(y) else None,
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        # classe « EPI absent » (celle qui déclenche les alertes)
        "precision_absent": float(precision_score(1 - y, 1 - yhat, zero_division=0)),
        "recall_absent": float(recall_score(1 - y, 1 - yhat, zero_division=0)),
        "f1_absent": float(f1_score(1 - y, 1 - yhat, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "confusion_matrix": cm.tolist(),
    }


def select_thresholds(y_true: Sequence[int], p: Sequence[float], target: float = 0.90,
                      grid: np.ndarray | None = None) -> dict:
    """Choisit t_opt (F1 max), puis une bande d'incertitude [t_low, t_high] :
    t_high = plus petit seuil >= t_opt tel que précision(porté | p >= t) >= target ;
    t_low  = plus grand seuil <= t_opt tel que précision(absent | p <= t) >= target.
    À défaut, le seuil se replie sur t_opt (pas de bande)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    f1s = []
    for t in grid:
        yhat = p >= t
        tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum()); fn = int((~yhat & (y == 1)).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    t_opt = float(grid[int(np.argmax(f1s))])
    t_high = t_opt
    for t in grid[grid >= t_opt]:
        sel = p >= t
        if sel.sum() >= 10 and y[sel].mean() >= target:
            t_high = float(t)
            break
    t_low = t_opt
    for t in grid[grid <= t_opt][::-1]:
        sel = p <= t
        if sel.sum() >= 10 and (1 - y[sel]).mean() >= target:
            t_low = float(t)
            break
    t_low = min(t_low, t_opt)
    t_high = max(t_high, t_opt)
    decided = (p >= t_high) | (p <= t_low)
    return {"t_opt": t_opt, "t_low": t_low, "t_high": t_high, "target_precision": target,
            "f1_at_t_opt": float(max(f1s)), "coverage_val": float(decided.mean()) if len(p) else None}


def three_state_metrics(y_true: Sequence[int], p: Sequence[float], t_low: float, t_high: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    pos, neg = p >= t_high, p <= t_low
    decided = pos | neg
    acc = float(((pos & (y == 1)) | (neg & (y == 0)))[decided].mean()) if decided.any() else None
    return {
        "coverage": float(decided.mean()) if len(y) else None,
        "accuracy_on_decided": acc,
        "precision_present": float(y[pos].mean()) if pos.any() else None,
        "precision_absent": float((1 - y[neg]).mean()) if neg.any() else None,
        "n_uncertain": int((~decided).sum()),
    }


def detection_iou_stats(gt_boxes_per_image: list[np.ndarray], pred_boxes_per_image: list[np.ndarray],
                        iou_thr: float = 0.5) -> dict:
    """IoU moyen des détections appariées + précision/rappel au seuil d'IoU donné."""
    ious, tp, n_gt, n_pred = [], 0, 0, 0
    for gt, pr in zip(gt_boxes_per_image, pred_boxes_per_image):
        gt = np.asarray(gt).reshape(-1, 4)
        pr = np.asarray(pr).reshape(-1, 4)
        n_gt += len(gt)
        n_pred += len(pr)
        pairs = greedy_match(iou_matrix(gt, pr), iou_thr)
        tp += len(pairs)
        ious.extend(v for _, _, v in pairs)
    return {
        "iou_threshold": iou_thr, "n_gt": n_gt, "n_pred": n_pred, "tp": tp,
        "precision": tp / n_pred if n_pred else None, "recall": tp / n_gt if n_gt else None,
        "mean_iou_matched": float(np.mean(ious)) if ious else None,
        "median_iou_matched": float(np.median(ious)) if ious else None,
        "ious": [round(float(v), 4) for v in ious],
    }


def average_precision(gt_boxes_per_image: list[np.ndarray], preds_per_image: list[tuple[np.ndarray, np.ndarray]],
                      iou_thr: float = 0.5) -> dict:
    """AP mono-classe (interpolation « tous points », style VOC2010+/COCO à un seuil d'IoU).

    preds_per_image : liste de (boîtes (N,4), scores (N,)). Chaque prédiction, par score décroissant,
    est appariée à la vérité non encore appariée de plus grand IoU (>= iou_thr)."""
    scores, tps = [], []
    n_gt = 0
    for gt, (pb, ps) in zip(gt_boxes_per_image, preds_per_image):
        gt = np.asarray(gt).reshape(-1, 4)
        pb = np.asarray(pb).reshape(-1, 4)
        ps = np.asarray(ps).reshape(-1)
        n_gt += len(gt)
        order = np.argsort(-ps)
        ious = iou_matrix(pb, gt) if len(gt) else np.zeros((len(pb), 0))
        used = np.zeros(len(gt), dtype=bool)
        for k in order:
            scores.append(float(ps[k]))
            if len(gt) == 0:
                tps.append(0)
                continue
            cand = np.where(~used, ious[k], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                used[j] = True
                tps.append(1)
            else:
                tps.append(0)
    if n_gt == 0:
        return {"ap": None, "n_gt": 0, "n_pred": len(scores)}
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tps)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap": ap, "n_gt": int(n_gt), "n_pred": len(scores), "max_recall": float(recall[-1]) if len(recall) else 0.0}


E2E_GT = ("CONFORME", "NON_CONFORME", "INCONNU")
E2E_PRED = ("CONFORME", "NON_CONFORME", "INDETERMINE", "NON_DETECTE")


def e2e_confusion(records: list[tuple[str, str]]) -> dict:
    """records : (statut GT, statut prédit). Retourne matrice + indicateurs d'alerte."""
    m = np.zeros((len(E2E_GT), len(E2E_PRED)), dtype=int)
    for g, pr in records:
        m[E2E_GT.index(g), E2E_PRED.index(pr)] += 1
    nc_gt = m[1].sum()
    tp = m[1, 1]
    fp = m[0, 1]
    known = m[:2]
    decided = known[:, :2].sum()
    return {
        "rows_gt": list(E2E_GT), "cols_pred": list(E2E_PRED), "matrix": m.tolist(),
        "violation_recall": float(tp / nc_gt) if nc_gt else None,
        "violation_precision_vs_known": float(tp / (tp + fp)) if (tp + fp) else None,
        "accuracy_on_decided_known": float((known[0, 0] + known[1, 1]) / decided) if decided else None,
        "indeterminate_rate_known": float(known[:, 2].sum() / known.sum()) if known.sum() else None,
        "miss_detection_rate": float(m[:, 3].sum() / m.sum()) if m.sum() else None,
    }

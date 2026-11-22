"""Entraînement du CNN multi-label (casque porté, gilet porté) sur les recadrages de personnes."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..cnn import build_model, default_cnn_config, save_checkpoint
from ..constants import ATTRIBUTES, CNN_INPUT_SIZE, CNN_PAD_RATIO
from ..preprocess import crop_person, letterbox, to_tensor


class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, crop_dir: Path, train: bool, size: int = CNN_INPUT_SIZE,
                 pad_ratio: float = CNN_PAD_RATIO):
        self.df = df.reset_index(drop=True)
        self.crop_dir = Path(crop_dir)
        self.train, self.size, self.pad = train, size, pad_ratio

    def __len__(self) -> int:
        return len(self.df)

    def _jitter(self, box, w, h):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        s = random.uniform(0.9, 1.12)
        cx = (x1 + x2) / 2 + random.uniform(-0.06, 0.06) * bw
        cy = (y1 + y2) / 2 + random.uniform(-0.06, 0.06) * bh
        nw, nh = bw * s * random.uniform(0.95, 1.05), bh * s
        return (max(0, cx - nw / 2), max(0, cy - nh / 2), min(w, cx + nw / 2), min(h, cy + nh / 2))

    def _color(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(-6, 6)) % 180  # léger : la couleur du gilet est informative
        hsv[..., 1] *= random.uniform(0.75, 1.25)
        hsv[..., 2] *= random.uniform(0.6, 1.35)
        return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(str(self.crop_dir / r["crop"]))
        if img is None:
            img = np.full((64, 32, 3), 114, np.uint8)
            box = (0, 0, 32, 64)
        else:
            box = (r.bx1, r.by1, r.bx2, r.by2)
        if self.train:
            box = self._jitter(box, img.shape[1], img.shape[0])
        x = letterbox(crop_person(img, box, self.pad), self.size)
        if self.train:
            if random.random() < 0.5:
                x = np.ascontiguousarray(x[:, ::-1])
            if random.random() < 0.8:
                x = self._color(x)
            if random.random() < 0.15:
                x = cv2.GaussianBlur(x, (3, 3), 0)
        y = torch.tensor([float(r[a]) for a in ATTRIBUTES], dtype=torch.float32)
        return to_tensor(x), y


def masked_bce(logits: torch.Tensor, y: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """BCE ignorant les labels inconnus (-1)."""
    mask = (y >= 0).float()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none",
                                                          pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def compute_pos_weight(df: pd.DataFrame) -> torch.Tensor:
    w = []
    for a in ATTRIBUTES:
        pos, neg = int((df[a] == 1).sum()), int((df[a] == 0).sum())
        w.append(float(np.clip(neg / max(pos, 1), 0.5, 10.0)))
    return torch.tensor(w)


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    ps, ys, losses = [], [], []
    pw = torch.ones(len(ATTRIBUTES), device=device)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        logits = model(x).float()
        losses.append(float(masked_bce(logits, y, pw)) * len(x))
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.cpu().numpy())
    n = sum(len(p) for p in ps)
    return np.concatenate(ps), np.concatenate(ys), (sum(losses) / max(n, 1))


def _f1(y, p, t=0.5):
    m = y >= 0
    y, yhat = y[m].astype(int), (p[m] >= t).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _auc(y, p):
    m = y >= 0
    if len(np.unique(y[m])) < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y[m].astype(int), p[m]))


def train_cnn(crops: pd.DataFrame, crop_dir: Path, out_dir: Path, epochs: int = 25, batch_size: int = 128,
              lr: float = 5e-4, weight_decay: float = 1e-4, patience: int = 6, workers: int = 4,
              device: str | None = None, seed: int = 0, arch: str = "mobilenet_v3_small",
              max_steps_per_epoch: int | None = None) -> dict:
    """Entraîne et sauvegarde best.pt / last.pt dans ``out_dir``. Reprend automatiquement depuis last.pt."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    tr = crops[crops.split == "train"]
    va = crops[crops.split == "val"]
    dl_tr = DataLoader(CropDataset(tr, crop_dir, True), batch_size, shuffle=True, num_workers=workers,
                       pin_memory=device == "cuda", drop_last=len(tr) > batch_size, persistent_workers=workers > 0)
    dl_va = DataLoader(CropDataset(va, crop_dir, False), batch_size, shuffle=False, num_workers=workers,
                       pin_memory=device == "cuda")

    cfg = default_cnn_config()
    cfg["arch"] = arch
    model = build_model(arch, len(ATTRIBUTES), pretrained=True).to(device)
    pos_weight = compute_pos_weight(tr).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = min(len(dl_tr), max_steps_per_epoch or len(dl_tr))
    total = epochs * max(steps_per_epoch, 1)
    warm = max(1, steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    history: list[dict] = []
    start_epoch, best_score, bad = 0, -1.0, 0
    last_p = out_dir / "last.pt"
    if last_p.exists():
        ck = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best_score, bad, history = ck["epoch"] + 1, ck["best_score"], ck["bad"], ck["history"]
        print(f"[CNN] reprise depuis l'époque {start_epoch}")
    print(f"[CNN] device={device} train={len(tr)} val={len(va)} pos_weight={pos_weight.tolist()}")

    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        if bad >= patience:
            print(f"[CNN] arrêt anticipé (patience={patience})")
            break
        model.train()
        t0, run_loss, n_seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(dl_tr):
            if step >= steps_per_epoch:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
            loss = masked_bce(logits.float(), y, pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss) * len(x)
            n_seen += len(x)
            if step % 50 == 0:
                print(f"  ep {epoch + 1}/{epochs} step {step}/{steps_per_epoch} loss {float(loss):.4f}", end="\r")
        p_va, y_va, val_loss = predict(model, dl_va, device)
        row = {"epoch": epoch + 1, "train_loss": run_loss / max(n_seen, 1), "val_loss": val_loss,
               "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0}
        for j, a in enumerate(ATTRIBUTES):
            row[f"val_f1_{a}"] = _f1(y_va[:, j], p_va[:, j])
            row[f"val_auc_{a}"] = _auc(y_va[:, j], p_va[:, j])
        score = float(np.mean([row[f"val_f1_{a}"] for a in ATTRIBUTES]))
        row["val_mean_f1"] = score
        history.append(row)
        if score > best_score:
            best_score, bad = score, 0
            save_checkpoint(out_dir / "best.pt", model, cfg, {"epoch": epoch + 1, "val_mean_f1": score})
        else:
            bad += 1
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best_score, "bad": bad,
                    "history": history, "config": cfg}, last_p)
        done = epoch + 1 - start_epoch
        eta = (time.time() - t_start) / done * (epochs - epoch - 1)
        print(f"[CNN] ep {epoch + 1}/{epochs} train_loss={row['train_loss']:.4f} val_loss={val_loss:.4f} "
              f"F1 casque={row['val_f1_helmet']:.3f} gilet={row['val_f1_vest']:.3f} "
              f"({row['epoch_time_s']:.0f}s, ETA ~{eta / 60:.1f} min)")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    return {"best_val_mean_f1": best_score, "epochs_run": len(history), "device": device,
            "pos_weight": pos_weight.tolist(), "n_train": len(tr), "n_val": len(va), "config": cfg}

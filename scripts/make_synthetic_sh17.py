"""Crée un MINI-DATASET SYNTHÉTIQUE au format SH17 (images, labels YOLO, train/val_files.txt).

Usage strictement technique : vérifier que le notebook et les scripts s'exécutent de bout en bout
sans GPU ni dataset réel. Les modèles et métriques obtenus sur ces données n'ont AUCUNE valeur
expérimentale et ne doivent jamais apparaître dans le rapport.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

PERSON, HELMET, HEAD, VEST = 0, 10, 12, 16


def _yolo(box, w, h):
    x1, y1, x2, y2 = box
    return f"{(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def make_image(rng: random.Random, w=640, h=480):
    img = np.full((h, w, 3), rng.randint(60, 200), np.uint8)
    img = cv2.add(img, np.random.default_rng(rng.randint(0, 10**6)).integers(0, 40, (h, w, 3), dtype=np.uint8))
    lines = []
    for _ in range(rng.randint(1, 3)):
        ph = rng.randint(180, 400)
        pw = ph // 3
        x1 = rng.randint(0, w - pw - 1)
        y1 = rng.randint(5, h - ph - 1)
        box = (x1, y1, x1 + pw, y1 + ph)
        cv2.rectangle(img, box[:2], box[2:], (rng.randint(20, 120),) * 3, -1)
        head = (x1 + pw // 4, y1 + 4, x1 + 3 * pw // 4, y1 + ph // 7)
        cv2.ellipse(img, ((head[0] + head[2]) // 2, (head[1] + head[3]) // 2),
                    ((head[2] - head[0]) // 2, (head[3] - head[1]) // 2), 0, 0, 360, (140, 170, 210), -1)
        lines += [f"{PERSON} {_yolo(box, w, h)}", f"{HEAD} {_yolo(head, w, h)}"]
        if rng.random() < 0.55:
            hel = (head[0] - 2, head[1] - 3, head[2] + 2, head[1] + (head[3] - head[1]) // 2)
            cv2.rectangle(img, hel[:2], hel[2:], (0, 220, 255), -1)
            lines.append(f"{HELMET} {_yolo(hel, w, h)}")
        if rng.random() < 0.55:
            vest = (x1 + 2, y1 + ph // 6, x1 + pw - 2, y1 + ph // 2)
            cv2.rectangle(img, vest[:2], vest[2:], (0, 120, 255), -1)
            lines.append(f"{VEST} {_yolo(vest, w, h)}")
    return img, lines


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("-n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(a.n):
        img, lines = make_image(rng)
        name = f"synthetic_{i:04d}"
        cv2.imwrite(str(a.out / "images" / f"{name}.jpg"), img)
        (a.out / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        names.append(name)
        if i % 10 == 0:  # quasi-doublon (simule deux images d'une même séquence)
            dup = f"synthetic_{i:04d}_dup"
            cv2.imwrite(str(a.out / "images" / f"{dup}.jpg"), cv2.GaussianBlur(img, (3, 3), 0))
            (a.out / "labels" / f"{dup}.txt").write_text("\n".join(lines) + "\n")
            names.append(dup)
    cut = int(0.8 * len(names))
    (a.out / "train_files.txt").write_text("\n".join(f"images/{n}.jpg" for n in names[:cut]))
    (a.out / "val_files.txt").write_text("\n".join(f"images/{n}.jpg" for n in names[cut:]))
    print(f"{len(names)} images synthétiques dans {a.out}")
    return a.out


if __name__ == "__main__":
    main()

"""Split train/val/test sans fuite : regroupement des quasi-doublons par dHash.

Les images d'un même shooting (ou d'une même vidéo) sont presque identiques ; si elles se
retrouvent à la fois en entraînement et en test, les métriques sont surestimées. On calcule
un dHash 64 bits (Krawetz) par image, on relie les paires à distance de Hamming <= seuil
(union-find), puis on répartit des **groupes entiers** entre les splits.
"""
from __future__ import annotations

import random
from typing import Sequence

import cv2
import numpy as np


def dhash(image_bgr_or_gray: np.ndarray, hash_size: int = 8) -> int:
    img = image_bgr_or_gray
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_to_all(h: np.uint64, hashes: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(hashes, h)
    bytes_view = x.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT8[bytes_view].sum(axis=1)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def group_near_duplicates(hashes: Sequence[int], max_distance: int = 6) -> list[int]:
    """Retourne un identifiant de groupe par image."""
    arr = np.array([np.uint64(h) for h in hashes], dtype=np.uint64)
    n = len(arr)
    uf = UnionFind(n)
    for i in range(n - 1):
        d = hamming_to_all(arr[i], arr[i + 1:])
        for j in np.nonzero(d <= max_distance)[0]:
            uf.union(i, i + 1 + int(j))
    return [uf.find(i) for i in range(n)]


def group_split(groups: Sequence[int], ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                seed: int = 42) -> list[str]:
    """Affecte chaque groupe entier à train/val/test en respectant au mieux les proportions."""
    names = ("train", "val", "test")
    members: dict[int, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    keys = list(members)
    rng = random.Random(seed)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(members[k]))  # gros groupes d'abord (tri stable après mélange)
    n = len(groups)
    targets = [r * n for r in ratios]
    counts = [0, 0, 0]
    out = [""] * n
    for k in keys:
        # split le plus en déficit relatif
        s = max(range(3), key=lambda i: (targets[i] - counts[i]) / max(targets[i], 1e-9))
        for i in members[k]:
            out[i] = names[s]
        counts[s] += len(members[k])
    return out


def cross_split_groups(groups: Sequence[int], splits: Sequence[str]) -> dict:
    """Mesure la fuite : groupes de quasi-doublons présents dans plusieurs splits."""
    from collections import Counter

    by_group: dict[int, set[str]] = {}
    for g, s in zip(groups, splits):
        by_group.setdefault(g, set()).add(s)
    sizes = Counter(groups)
    multi = {g for g, ss in by_group.items() if len(ss) > 1}
    n_imgs = sum(1 for g in groups if g in multi)
    return {
        "n_groups": len(by_group),
        "n_groups_multi_image": sum(1 for g in sizes if sizes[g] > 1),
        "n_groups_spanning_splits": len(multi),
        "n_images_in_spanning_groups": n_imgs,
    }

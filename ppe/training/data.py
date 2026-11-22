"""Préparation des données SH17 : localisation, vérification, réduction, split groupé, YOLO, recadrages."""
from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..constants import SH17_HEAD, SH17_HELMET, SH17_NAMES, SH17_PERSON, SH17_VEST
from ..geometry import ioa
from ..labels import count_gloves_on_person, derive_person_labels, gt_status, helmet_on_head, read_yolo_labels
from ..splitting import cross_split_groups, dhash, group_near_duplicates, group_split

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SH17_SLUG = "mugheesahmad/sh17-dataset-for-ppe-detection"


# ---------------------------------------------------------------- localisation
def _looks_like_root(p: Path) -> bool:
    return (p / "images").is_dir() and (p / "labels").is_dir()


def find_dataset_root(start: str | Path, max_depth: int = 4) -> Path | None:
    start = Path(start)
    if not start.exists():
        return None
    if _looks_like_root(start):
        return start
    for dirpath, dirnames, _ in os.walk(start):
        depth = len(Path(dirpath).relative_to(start).parts)
        if depth >= max_depth:
            dirnames[:] = []
            continue
        if _looks_like_root(Path(dirpath)):
            return Path(dirpath)
    return None


def locate_sh17(explicit: str | None = None) -> Path:
    """1) chemin explicite, 2) /kaggle/input (dataset attaché), 3) kagglehub (sans identifiants sur Kaggle)."""
    for cand in [explicit, "/kaggle/input/sh17-dataset-for-ppe-detection", "/kaggle/input"]:
        if cand:
            r = find_dataset_root(cand)
            if r:
                return r
    try:
        import kagglehub
        path = kagglehub.dataset_download(SH17_SLUG)
        r = find_dataset_root(path)
        if r:
            return r
    except Exception as e:  # pragma: no cover - dépend de l'environnement
        print(f"[kagglehub] échec : {e}")
    raise FileNotFoundError(
        "Dataset SH17 introuvable. Sur Kaggle : panneau de droite > Add Input > rechercher "
        f"'{SH17_SLUG}' > Add, puis relancer cette cellule.")


# ---------------------------------------------------------------- vérification
def _check_label_file(args) -> dict:
    path, n_classes = args
    res = {"file": Path(path).stem, "n": 0, "bad_lines": 0, "bad_class": 0, "bad_coords": 0, "counts": {}}
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 5:
                res["bad_lines"] += 1
                continue
            try:
                c = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:5])
            except ValueError:
                res["bad_lines"] += 1
                continue
            if not (0 <= c < n_classes):
                res["bad_class"] += 1
                continue
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1.0001 and 0 < h <= 1.0001):
                res["bad_coords"] += 1
            res["n"] += 1
            res["counts"][c] = res["counts"].get(c, 0) + 1
    except Exception:
        res["bad_lines"] += 1
    return res


def list_images(root: Path) -> dict[str, Path]:
    out = {}
    for p in (root / "images").rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            out[p.stem] = p
    return out


def read_split_file(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def verify_dataset(root: Path, workers: int = 4) -> dict:
    images = list_images(root)
    labels = {p.stem: p for p in (root / "labels").rglob("*.txt")}
    with ProcessPoolExecutor(workers) as ex:
        checks = list(ex.map(_check_label_file, [(str(p), len(SH17_NAMES)) for p in labels.values()], chunksize=64))
    counts: dict[int, int] = {}
    for c in checks:
        for k, v in c["counts"].items():
            counts[k] = counts.get(k, 0) + v
    official_train = read_split_file(root / "train_files.txt")
    official_val = read_split_file(root / "val_files.txt")
    report = {
        "root": str(root),
        "n_images": len(images),
        "n_label_files": len(labels),
        "images_without_label": sorted(set(images) - set(labels))[:50],
        "n_images_without_label": len(set(images) - set(labels)),
        "n_labels_without_image": len(set(labels) - set(images)),
        "n_annotations": sum(c["n"] for c in checks),
        "bad_lines": sum(c["bad_lines"] for c in checks),
        "bad_class_ids": sum(c["bad_class"] for c in checks),
        "bad_coords": sum(c["bad_coords"] for c in checks),
        "class_counts": {SH17_NAMES[k]: v for k, v in sorted(counts.items())},
        "official_train": len(official_train), "official_val": len(official_val),
    }
    return report


# ---------------------------------------------------------------- réduction
def _resize_one(args) -> dict:
    src, dst, max_side = args
    from PIL import Image, ImageOps

    try:
        with Image.open(src) as im:
            im.draft("RGB", (max_side, max_side))  # décodage JPEG réduit (rapide)
            im = ImageOps.exif_transpose(im).convert("RGB")
            w0, h0 = im.size
            s = min(1.0, max_side / max(w0, h0))
            if s < 1.0:
                im = im.resize((max(1, round(w0 * s)), max(1, round(h0 * s))), Image.LANCZOS)
            im.save(dst, quality=92)
            arr = np.asarray(im.convert("L"))
        return {"name": Path(dst).stem, "w": im.size[0], "h": im.size[1], "dhash": int(dhash(arr)), "ok": True, "error": ""}
    except Exception as e:
        return {"name": Path(dst).stem, "w": 0, "h": 0, "dhash": 0, "ok": False, "error": str(e)[:200]}


def preprocess_images(root: Path, out_dir: Path, max_side: int = 1280, workers: int = 4,
                      limit: int | None = None) -> pd.DataFrame:
    """Réduit les images (côté max ``max_side``) et calcule le dHash. Idempotent (cache CSV)."""
    meta_csv = out_dir / "images_meta.csv"
    if meta_csv.exists():
        return pd.read_csv(meta_csv)
    img_dir, lbl_dir = out_dir / "images", out_dir / "labels_all"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(root)
    labels = {p.stem: p for p in (root / "labels").rglob("*.txt")}
    names = sorted(set(images) & set(labels))
    if limit:
        names = names[:limit]
    jobs = [(str(images[n]), str(img_dir / f"{n}.jpg"), max_side) for n in names]
    rows = []
    try:
        from tqdm.auto import tqdm
    except Exception:  # pragma: no cover
        tqdm = lambda x, **k: x  # noqa: E731
    with ProcessPoolExecutor(workers) as ex:
        for r in tqdm(ex.map(_resize_one, jobs, chunksize=16), total=len(jobs), desc="Réduction images"):
            rows.append(r)
    for n in names:
        shutil.copyfile(labels[n], lbl_dir / f"{n}.txt")
    df = pd.DataFrame(rows)
    df.to_csv(meta_csv, index=False)
    return df


# ---------------------------------------------------------------- correspondance des classes
def check_class_mapping(lbl_dir: Path, meta: pd.DataFrame, n_sample: int = 800, seed: int = 0) -> dict:
    """Contrôle empirique des indices (sh17.yaml) : têtes dans des personnes, casques sur des têtes,
    gilets dans des personnes. Des taux faibles signaleraient une erreur de correspondance."""
    sample = meta[meta.ok].sample(min(n_sample, int(meta.ok.sum())), random_state=seed)
    stats = {"head_in_person": [0, 0], "helmet_on_head": [0, 0], "vest_in_person": [0, 0]}
    for _, r in sample.iterrows():
        anns = read_yolo_labels(lbl_dir / f"{r['name']}.txt", int(r.w), int(r.h))
        persons = [a.box for a in anns if a.cls == SH17_PERSON]
        heads = [a.box for a in anns if a.cls == SH17_HEAD]
        for h in heads:
            stats["head_in_person"][1] += 1
            stats["head_in_person"][0] += any(ioa(h, p) >= 0.7 for p in persons)
        for hm in (a.box for a in anns if a.cls == SH17_HELMET):
            stats["helmet_on_head"][1] += 1
            stats["helmet_on_head"][0] += any(helmet_on_head(hm, h) for h in heads)
        for v in (a.box for a in anns if a.cls == SH17_VEST):
            stats["vest_in_person"][1] += 1
            stats["vest_in_person"][0] += any(ioa(v, p) >= 0.6 for p in persons)
    rates = {k: (v[0] / v[1] if v[1] else None) for k, v in stats.items()}
    ok = all(r is None or r >= 0.5 for r in rates.values())
    return {"rates": rates, "counts": stats, "mapping_ok": ok, "n_images": len(sample)}


# ---------------------------------------------------------------- split
def make_splits(meta: pd.DataFrame, root: Path, ratios=(0.7, 0.15, 0.15), seed: int = 42,
                max_hamming: int = 6) -> tuple[pd.DataFrame, dict]:
    df = meta[meta.ok].copy().reset_index(drop=True)
    df["group"] = group_near_duplicates(df["dhash"].astype("uint64").tolist(), max_hamming)
    df["split"] = group_split(df["group"].tolist(), ratios, seed)
    tr, va = read_split_file(root / "train_files.txt"), read_split_file(root / "val_files.txt")
    df["official_split"] = df["name"].map(lambda n: "train" if n in tr else ("val" if n in va else "none"))
    leak_official = cross_split_groups(df["group"].tolist(), df["official_split"].tolist())
    leak_ours = cross_split_groups(df["group"].tolist(), df["split"].tolist())
    report = {"max_hamming": max_hamming, "ratios": list(ratios), "seed": seed,
              "split_sizes": df["split"].value_counts().to_dict(),
              "official_split_sizes": df["official_split"].value_counts().to_dict(),
              "leakage_official_split": leak_official, "leakage_group_split": leak_ours}
    return df, report


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)  # lien physique : même fichier, chemin indépendant (Linux et NTFS)
    except (OSError, NotImplementedError):
        shutil.copyfile(src, dst)


def build_yolo_person_dataset(work: Path, splits: pd.DataFrame) -> Path:
    """Dataset YOLO mono-classe 'person' (classe SH17 0 -> 0)."""
    ydir = work / "yolo_person"
    for _, r in splits.iterrows():
        s, n = r["split"], r["name"]
        (ydir / "images" / s).mkdir(parents=True, exist_ok=True)
        (ydir / "labels" / s).mkdir(parents=True, exist_ok=True)
        _link_or_copy(work / "images" / f"{n}.jpg", ydir / "images" / s / f"{n}.jpg")
        lines = [ln for ln in (work / "labels_all" / f"{n}.txt").read_text(encoding="utf-8").splitlines()
                 if ln.split() and int(float(ln.split()[0])) == SH17_PERSON]
        (ydir / "labels" / s / f"{n}.txt").write_text("\n".join("0 " + " ".join(ln.split()[1:5]) for ln in lines) + ("\n" if lines else ""), encoding="utf-8")
    yaml_path = ydir / "data.yaml"
    yaml_path.write_text(
        f"path: {ydir.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n", encoding="utf-8")
    return yaml_path


# ---------------------------------------------------------------- recadrages CNN
CROP_PAD = 0.25       # marge stockée (permet le jitter de boîte à l'entraînement)
CROP_MAX_SIDE = 384


def _crops_for_image(args) -> list[dict]:
    img_path, lbl_path, out_dir, name, split = args
    img = cv2.imread(img_path)
    if img is None:
        return []
    h, w = img.shape[:2]
    anns = read_yolo_labels(lbl_path, w, h)
    rows = []
    for k, pl in enumerate(derive_person_labels(anns)):
        x1, y1, x2, y2 = pl.box
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(0, int(x1 - CROP_PAD * bw)), max(0, int(y1 - CROP_PAD * bh))
        cx2, cy2 = min(w, int(np.ceil(x2 + CROP_PAD * bw))), min(h, int(np.ceil(y2 + CROP_PAD * bh)))
        crop = img[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        s = min(1.0, CROP_MAX_SIDE / max(crop.shape[:2]))
        if s < 1.0:
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                              interpolation=cv2.INTER_AREA)
        fname = f"{name}__p{k}.jpg"
        cv2.imwrite(str(Path(out_dir) / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"crop": fname, "image": name, "split": split, "person_idx": k,
                     "helmet": pl.helmet, "vest": pl.vest, "notes": ";".join(pl.notes),
                     "bx1": (x1 - cx1) * s, "by1": (y1 - cy1) * s, "bx2": (x2 - cx1) * s, "by2": (y2 - cy1) * s,
                     "ox1": x1, "oy1": y1, "ox2": x2, "oy2": y2, "img_w": w, "img_h": h,
                     "gloves": count_gloves_on_person(anns, pl.box)})
    return rows


def build_person_crops(work: Path, splits: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    csv = work / "crops.csv"
    if csv.exists():
        return pd.read_csv(csv, keep_default_na=False)
    out = work / "crops"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(work / "images" / f"{r['name']}.jpg"), str(work / "labels_all" / f"{r['name']}.txt"),
             str(out), r["name"], r["split"]) for _, r in splits.iterrows()]
    rows: list[dict] = []
    with ProcessPoolExecutor(workers) as ex:
        for rr in ex.map(_crops_for_image, jobs, chunksize=16):
            rows.extend(rr)
    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    return df


def label_statistics(crops: pd.DataFrame) -> dict:
    out = {}
    for split, g in crops.groupby("split"):
        out[split] = {
            "persons": int(len(g)),
            "helmet": {str(k): int(v) for k, v in g["helmet"].value_counts().sort_index().items()},
            "vest": {str(k): int(v) for k, v in g["vest"].value_counts().sort_index().items()},
            "gt_status": {str(k): int(v) for k, v in
                          g.apply(lambda r: gt_status(int(r.helmet), int(r.vest)), axis=1).value_counts().items()},
            "persons_with_gloves": int((g["gloves"] > 0).sum()),
        }
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

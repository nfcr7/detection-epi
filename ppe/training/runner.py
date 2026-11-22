"""Orchestration de l'entraînement complet (appelée cellule par cellule par train_ppe.ipynb).

Chaque étape écrit ses sorties sur disque et est marquée terminée dans ``state.json`` :
relancer une cellule (ou le notebook après interruption) saute les étapes déjà faites
et reprend les entraînements depuis leurs derniers checkpoints.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .. import __version__
from ..compliance import ComplianceRules, assess
from ..constants import ATTRIBUTES, SH17_NAMES
from ..geometry import greedy_match, iou_matrix
from ..labels import (HEAD_IN_PERSON_IOA, HEAD_ZONE_SIDE, HEAD_ZONE_UP, HELMET_ON_HEAD, MIN_PERSON_HEIGHT_PX, VEST_AMBIGUOUS_IOA,
                      VEST_IN_PERSON_IOA, derive_person_labels, read_yolo_labels)
from ..metrics import (average_precision, binary_metrics, detection_iou_stats, e2e_confusion,
                       select_thresholds, three_state_metrics)
from ..provenance import code_hash, environment_info, sha256_file
from . import data as D
from . import plots as P


@dataclass
class RunConfig:
    work_dir: str = "/tmp/ppe_work"
    out_dir: str = "/kaggle/working/ppe_out"
    zip_path: str = "/kaggle/working/ppe_artifacts.zip"
    dataset_path: str | None = None
    max_side: int = 1280
    limit_images: int | None = None
    split_ratios: tuple = (0.70, 0.15, 0.15)
    seed: int = 42
    max_hamming: int = 6
    yolo_model: str = "yolov8n.pt"
    yolo_epochs: int = 60
    yolo_imgsz: int = 640
    yolo_batch: int = 32
    yolo_patience: int = 15
    cnn_arch: str = "mobilenet_v3_small"
    cnn_epochs: int = 25
    cnn_batch: int = 128
    cnn_lr: float = 5e-4
    cnn_patience: int = 6
    cnn_max_steps: int | None = None
    workers: int = 4
    threshold_target: float = 0.90
    det_conf: float = 0.35
    n_examples: int = 12
    speed_images: int = 50
    smoke_test: bool = False
    extra: dict = field(default_factory=dict)


def _disable_ultralytics_loggers() -> None:
    """Évite qu'Ultralytics n'active W&B/Comet/etc. (W&B est préinstallé sur Kaggle et bloquerait sur une clé)."""
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_DISABLED", "true")
    try:
        from ultralytics import settings
        upd = {k: False for k in ("wandb", "comet", "clearml", "mlflow", "neptune", "dvc", "hub", "raytune")
               if k in settings}
        if upd:
            settings.update(upd)
    except Exception as e:  # pragma: no cover
        print(f"[ultralytics settings] {e}")


class Runner:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.work = Path(cfg.work_dir)
        self.out = Path(cfg.out_dir)
        self.art = self.out / "artifacts"
        for d in ("models", "config", "metrics", "history", "plots", "examples", "provenance"):
            (self.art / d).mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"done": [], "data": {}}
        import torch
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.torch_device = "cuda" if torch.cuda.is_available() else "cpu"
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    # ------------------------------------------------------------------ état
    def _save_state(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def done(self, step: str) -> bool:
        return step in self.state["done"]

    def mark(self, step: str, **data) -> None:
        if step not in self.state["done"]:
            self.state["done"].append(step)
        self.state["data"].update(data)
        self._save_state()
        print(f"✔ étape '{step}' terminée")

    def _step(self, name: str) -> bool:
        if self.done(name):
            print(f"↷ étape '{name}' déjà faite (state.json) — ignorée")
            return False
        print(f"▶ étape '{name}' — {dt.datetime.now():%H:%M:%S}")
        return True

    @property
    def splits(self) -> pd.DataFrame:
        return pd.read_csv(self.work / "splits.csv")

    # ------------------------------------------------------------------ 1. données
    def step_locate(self) -> Path:
        root = D.locate_sh17(self.cfg.dataset_path)
        self.state["data"]["dataset_root"] = str(root)
        self._save_state()
        print(f"Dataset SH17 : {root}")
        print("Contenu :", sorted(p.name for p in root.iterdir())[:20])
        return root

    @property
    def root(self) -> Path:
        return Path(self.state["data"]["dataset_root"])

    def step_verify(self) -> dict:
        if not self._step("verify"):
            return json.loads((self.art / "metrics" / "dataset_integrity.json").read_text())
        rep = D.verify_dataset(self.root, self.cfg.workers)
        D.save_json(rep, self.art / "metrics" / "dataset_integrity.json")
        print(json.dumps({k: v for k, v in rep.items() if k != "images_without_label"}, indent=1, ensure_ascii=False))
        if rep["n_images"] == 0 or rep["n_label_files"] == 0:
            raise RuntimeError("Dataset vide ou mal structuré")
        if rep["bad_class_ids"] > 0:
            raise RuntimeError("Identifiants de classes hors [0,16] : vérifier la version du dataset")
        self.mark("verify")
        return rep

    def step_preprocess(self) -> pd.DataFrame:
        if not self._step("preprocess"):
            return pd.read_csv(self.work / "images_meta.csv")
        t0 = time.time()
        meta = D.preprocess_images(self.root, self.work, self.cfg.max_side, self.cfg.workers, self.cfg.limit_images)
        n_bad = int((~meta.ok).sum())
        print(f"{len(meta)} images réduites en {time.time() - t0:.0f}s, {n_bad} illisibles")
        if n_bad:
            print(meta[~meta.ok].head())
        self.mark("preprocess", n_images_ok=int(meta.ok.sum()), n_images_bad=n_bad)
        return meta

    def step_check_mapping(self) -> dict:
        if not self._step("check_mapping"):
            return json.loads((self.art / "metrics" / "class_mapping_check.json").read_text())
        meta = pd.read_csv(self.work / "images_meta.csv")
        rep = D.check_class_mapping(self.work / "labels_all", meta)
        D.save_json(rep, self.art / "metrics" / "class_mapping_check.json")
        print(json.dumps(rep, indent=1))
        if not rep["mapping_ok"] and not self.cfg.smoke_test:
            raise RuntimeError("Correspondance des classes SH17 suspecte : arrêt pour éviter des labels faux.")
        self.mark("check_mapping")
        return rep

    def step_split(self) -> dict:
        if not self._step("split"):
            return json.loads((self.art / "metrics" / "split_leakage_report.json").read_text())
        meta = pd.read_csv(self.work / "images_meta.csv")
        df, rep = D.make_splits(meta, self.root, tuple(self.cfg.split_ratios), self.cfg.seed, self.cfg.max_hamming)
        df.to_csv(self.work / "splits.csv", index=False)
        for s in ("train", "val", "test"):
            (self.art / "provenance" / f"split_{s}.txt").write_text("\n".join(sorted(df[df.split == s].name)) + "\n")
        D.save_json(rep, self.art / "metrics" / "split_leakage_report.json")
        print(json.dumps(rep, indent=1))
        self.mark("split")
        return rep

    def step_yolo_data(self) -> Path:
        if not self._step("yolo_data"):
            return Path(self.state["data"]["yolo_yaml"])
        y = D.build_yolo_person_dataset(self.work, self.splits)
        self.mark("yolo_data", yolo_yaml=str(y))
        return y

    def step_crops(self) -> dict:
        if not self._step("crops"):
            return json.loads((self.art / "metrics" / "label_statistics.json").read_text())
        crops = D.build_person_crops(self.work, self.splits, self.cfg.workers)
        stats = D.label_statistics(crops)
        stats["rules"] = {"head_in_person_ioa": HEAD_IN_PERSON_IOA, "helmet_on_head": HELMET_ON_HEAD, "head_zone_up": HEAD_ZONE_UP, "head_zone_side": HEAD_ZONE_SIDE,
                          "vest_in_person_ioa": VEST_IN_PERSON_IOA, "vest_ambiguous_ioa": VEST_AMBIGUOUS_IOA,
                          "min_person_height_px": MIN_PERSON_HEIGHT_PX, "max_side_px": self.cfg.max_side}
        D.save_json(stats, self.art / "metrics" / "label_statistics.json")
        P.label_examples(crops, self.work / "crops", self.art / "plots" / "label_examples.png")
        print(json.dumps(stats, indent=1))
        self.mark("crops", n_crops=len(crops))
        return stats

    # ------------------------------------------------------------------ 2. YOLO
    def step_train_yolo(self) -> Path:
        run_dir = self.out / "runs" / "yolo_person"
        best = run_dir / "weights" / "best.pt"
        if not self._step("train_yolo"):
            return best
        _disable_ultralytics_loggers()
        from ultralytics import YOLO

        last = run_dir / "weights" / "last.pt"
        t0 = time.time()
        if last.exists():
            print(f"Reprise de l'entraînement YOLO depuis {last}")
            try:
                YOLO(str(last)).train(resume=True)
            except AssertionError as e:  # entraînement déjà terminé
                print(f"Reprise impossible ({e}) : utilisation des poids existants")
        else:
            YOLO(self.cfg.yolo_model).train(
                data=self.state["data"]["yolo_yaml"], epochs=self.cfg.yolo_epochs, imgsz=self.cfg.yolo_imgsz,
                batch=self.cfg.yolo_batch, device=self.device, workers=self.cfg.workers,
                patience=self.cfg.yolo_patience, project=str(self.out / "runs"), name="yolo_person",
                exist_ok=True, seed=self.cfg.seed, plots=True, verbose=True)
        if not best.exists():
            raise RuntimeError("best.pt introuvable après entraînement YOLO")
        shutil.copyfile(best, self.art / "models" / "yolo_person.pt")
        if (run_dir / "results.csv").exists():
            shutil.copyfile(run_dir / "results.csv", self.art / "history" / "yolo_results.csv")
            P.yolo_curves(run_dir / "results.csv", self.art / "plots" / "yolo_learning_curves.png")
        for png in run_dir.glob("*.png"):
            shutil.copyfile(png, self.art / "plots" / f"yolo_train_{png.name}")
        args = run_dir / "args.yaml"
        if args.exists():
            shutil.copyfile(args, self.art / "config" / "yolo_train_args.yaml")
        self.mark("train_yolo", yolo_train_time_s=time.time() - t0)
        return best

    def _test_images(self) -> list[str]:
        return sorted(self.splits.query("split == 'test'").name.tolist())

    def _gt_persons(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        img = self.work / "images" / f"{name}.jpg"
        meta = self._meta.loc[name]
        anns = read_yolo_labels(self.work / "labels_all" / f"{name}.txt", int(meta.w), int(meta.h))
        return img, np.array([a.box for a in anns if a.cls == 0]).reshape(-1, 4)

    @property
    def _meta(self) -> pd.DataFrame:
        if not hasattr(self, "_meta_cache"):
            self._meta_cache = pd.read_csv(self.work / "images_meta.csv").set_index("name")
        return self._meta_cache

    def step_eval_yolo(self) -> dict:
        if not self._step("eval_yolo"):
            return json.loads((self.art / "metrics" / "yolo_metrics.json").read_text())
        _disable_ultralytics_loggers()
        from ultralytics import YOLO

        res: dict = {}
        best = self.art / "models" / "yolo_person.pt"
        # (a) métriques officielles Ultralytics sur le split test
        m = YOLO(str(best))
        r = m.val(data=self.state["data"]["yolo_yaml"], split="test", imgsz=self.cfg.yolo_imgsz, batch=16,
                  device=self.device, project=str(self.out / "runs"), name="yolo_test", exist_ok=True, plots=True)
        res["finetuned_ultralytics_test"] = {
            "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map), "precision": float(r.box.mp),
            "recall": float(r.box.mr), "speed_ms": {k: float(v) for k, v in r.speed.items()}}
        for png in (self.out / "runs" / "yolo_test").glob("*.png"):
            shutil.copyfile(png, self.art / "plots" / f"yolo_test_{png.name}")
        # (b) procédure identique pour le modèle fine-tuné et la baseline COCO (AP50 maison + IoU)
        names = self._test_images()
        gts = [self._gt_persons(n)[1] for n in names]
        for tag, weights in (("finetuned", str(best)), ("coco_yolov8n", self.cfg.yolo_model)):
            model = YOLO(weights)
            preds, kept = [], []
            for n in names:
                out = model.predict(str(self.work / "images" / f"{n}.jpg"), imgsz=self.cfg.yolo_imgsz, conf=0.001,
                                    iou=0.6, classes=[0], device=self.device, verbose=False, max_det=300)[0]
                b = out.boxes.xyxy.cpu().numpy() if len(out.boxes) else np.zeros((0, 4))
                s = out.boxes.conf.cpu().numpy() if len(out.boxes) else np.zeros(0)
                preds.append((b, s))
                kept.append(b[s >= self.cfg.det_conf])
            ap50 = average_precision(gts, preds, 0.5)
            ap75 = average_precision(gts, preds, 0.75)
            ap_range = [average_precision(gts, preds, t)["ap"] for t in np.arange(0.5, 0.96, 0.05)]
            iou_stats = detection_iou_stats(gts, kept, 0.5)
            res[tag] = {"AP50": ap50["ap"], "AP75": ap75["ap"],
                        "AP50_95": float(np.mean([a for a in ap_range if a is not None])) if ap_range else None,
                        "at_conf": self.cfg.det_conf,
                        **{k: v for k, v in iou_stats.items() if k != "ious"}}
            if tag == "finetuned":
                P.iou_hist(iou_stats["ious"], self.art / "plots" / "yolo_iou_hist_test.png")
        res["n_test_images"] = len(names)
        res["note"] = ("finetuned_ultralytics_test = validateur Ultralytics ; finetuned / coco_yolov8n = procédure "
                       "maison identique (AP tous points, IoU de détections appariées) pour comparer les deux modèles.")
        D.save_json(res, self.art / "metrics" / "yolo_metrics.json")
        print(json.dumps(res, indent=1))
        self.mark("eval_yolo")
        return res

    # ------------------------------------------------------------------ 3. CNN
    def step_train_cnn(self) -> dict:
        if not self._step("train_cnn"):
            return self.state["data"].get("cnn_train", {})
        from .train_cnn import train_cnn

        crops = pd.read_csv(self.work / "crops.csv", keep_default_na=False)
        t0 = time.time()
        info = train_cnn(crops, self.work / "crops", self.out / "runs" / "cnn", epochs=self.cfg.cnn_epochs,
                         batch_size=self.cfg.cnn_batch, lr=self.cfg.cnn_lr, patience=self.cfg.cnn_patience,
                         workers=self.cfg.workers, device=self.torch_device, seed=self.cfg.seed,
                         arch=self.cfg.cnn_arch, max_steps_per_epoch=self.cfg.cnn_max_steps)
        info["train_time_s"] = time.time() - t0
        hist = pd.read_csv(self.out / "runs" / "cnn" / "history.csv")
        hist.to_csv(self.art / "history" / "cnn_history.csv", index=False)
        P.learning_curves(hist, self.art / "plots" / "cnn_learning_curves.png")
        self.mark("train_cnn", cnn_train=info)
        return info

    def step_eval_cnn(self) -> dict:
        if not self._step("eval_cnn"):
            return json.loads((self.art / "metrics" / "cnn_metrics.json").read_text())
        import torch
        from torch.utils.data import DataLoader

        from ..cnn import load_checkpoint
        from .train_cnn import CropDataset, predict

        best = self.out / "runs" / "cnn" / "best.pt"
        model, cfg = load_checkpoint(best, self.torch_device)
        crops = pd.read_csv(self.work / "crops.csv", keep_default_na=False)
        out: dict = {"checkpoint_epoch": torch.load(best, map_location="cpu", weights_only=False).get("epoch")}
        probs = {}
        for split in ("val", "test"):
            df = crops[crops.split == split]
            dl = DataLoader(CropDataset(df, self.work / "crops", False), 128, num_workers=self.cfg.workers)
            p, y, loss = predict(model, dl, self.torch_device)
            probs[split] = (p, y)
            out[f"{split}_loss"] = loss
        thresholds, ys, ps = {}, {}, {}
        for j, a in enumerate(ATTRIBUTES):
            pv, yv = probs["val"][0][:, j], probs["val"][1][:, j]
            mv = yv >= 0
            th = select_thresholds(yv[mv].astype(int), pv[mv], self.cfg.threshold_target)
            thresholds[a] = th
            pt, yt = probs["test"][0][:, j], probs["test"][1][:, j]
            mt = yt >= 0
            yk, pk = yt[mt].astype(int), pt[mt]
            ys[a], ps[a] = yk, pk
            out[a] = {
                "test_at_0.5": binary_metrics(yk, pk, 0.5),
                "test_at_t_opt": binary_metrics(yk, pk, th["t_opt"]),
                "test_three_state": three_state_metrics(yk, pk, th["t_low"], th["t_high"]),
                "test_n_unknown_label": int((~mt).sum()),
                "thresholds_from_val": th,
            }
            cm = out[a]["test_at_t_opt"]["confusion_matrix"]
            P.confusion(cm, ["absent", "porté"], ["absent", "porté"],
                        f"CNN {P.FR[a]} — test (seuil {th['t_opt']:.2f})", self.art / "plots" / f"cnn_cm_{a}.png")
        P.roc_pr(ys, ps, self.art / "plots" / "cnn_roc_pr_test.png")
        D.save_json(out, self.art / "metrics" / "cnn_metrics.json")
        shutil.copyfile(best, self.art / "models" / "cnn_ppe.pt")
        print(json.dumps({a: {k: out[a][k] for k in ("test_at_t_opt", "test_three_state")} for a in ATTRIBUTES},
                         indent=1))
        self.mark("eval_cnn", thresholds=thresholds)
        return out

    # ------------------------------------------------------------------ 4. bout en bout
    def _load_pipeline_parts(self):
        from ..classifier import PPEClassifier
        from ..detector import PersonDetector

        det = PersonDetector(self.art / "models" / "yolo_person.pt", imgsz=self.cfg.yolo_imgsz,
                             conf=self.cfg.det_conf, device=self.device)
        clf = PPEClassifier(self.art / "models" / "cnn_ppe.pt", device=self.torch_device)
        th = self.state["data"]["thresholds"]
        rules = ComplianceRules(required=ATTRIBUTES, t_low={a: th[a]["t_low"] for a in ATTRIBUTES},
                                t_high={a: th[a]["t_high"] for a in ATTRIBUTES})
        return det, clf, rules

    def step_e2e(self) -> dict:
        if not self._step("e2e"):
            return json.loads((self.art / "metrics" / "compliance_e2e.json").read_text())
        det, clf, rules = self._load_pipeline_parts()
        records, fp_status, rows = [], {}, []
        for n in self._test_images():
            img_path, _ = self._gt_persons(n)
            img = cv2.imread(str(img_path))
            meta = self._meta.loc[n]
            anns = read_yolo_labels(self.work / "labels_all" / f"{n}.txt", int(meta.w), int(meta.h))
            gt_all = derive_person_labels(anns, min_height=0)
            dets = det.detect(img)
            probs = clf.predict_dicts(img, [d.box for d in dets])
            preds = [assess(p, rules, d.box, d.conf, img.shape) for d, p in zip(dets, probs)]
            pairs = greedy_match(iou_matrix([g.box for g in gt_all], [d.box for d in dets]), 0.5)
            matched_gt = {r: c for r, c, _ in pairs}
            matched_pred = {c for _, c, _ in pairs}
            for gi, g in enumerate(gt_all):
                if g.box[3] - g.box[1] < MIN_PERSON_HEIGHT_PX:
                    continue  # personnes trop petites : ignorées (ni TP ni FN)
                pred = preds[matched_gt[gi]].status if gi in matched_gt else "NON_DETECTE"
                records.append((g.gt_status, pred))
                rows.append({"image": n, "gt_helmet": g.helmet, "gt_vest": g.vest, "gt_status": g.gt_status,
                             "pred_status": pred,
                             "p_helmet": probs[matched_gt[gi]]["helmet"] if gi in matched_gt else None,
                             "p_vest": probs[matched_gt[gi]]["vest"] if gi in matched_gt else None})
            for ci, a in enumerate(preds):
                if ci not in matched_pred:
                    fp_status[a.status] = fp_status.get(a.status, 0) + 1
        res = e2e_confusion(records)
        res["unmatched_predictions_by_status"] = fp_status
        res["n_gt_persons_evaluated"] = len(records)
        res["rules"] = {"required": list(ATTRIBUTES), "t_low": rules.t_low, "t_high": rules.t_high,
                        "det_conf": self.cfg.det_conf, "match_iou": 0.5}
        pd.DataFrame(rows).to_csv(self.art / "metrics" / "compliance_e2e_test_persons.csv", index=False)
        D.save_json(res, self.art / "metrics" / "compliance_e2e.json")
        P.confusion(res["matrix"], res["cols_pred"], res["rows_gt"], "Conformité de bout en bout — test",
                    self.art / "plots" / "e2e_compliance_cm.png", "Statut prédit (pipeline)", "Statut de référence")
        print(json.dumps({k: v for k, v in res.items() if k != "matrix"}, indent=1))
        self.mark("e2e")
        return res

    def step_speed(self) -> dict:
        if not self._step("speed"):
            return json.loads((self.art / "metrics" / "speed_kaggle.json").read_text())
        import torch

        from ..classifier import PPEClassifier
        from ..detector import PersonDetector

        names = self._test_images()[: self.cfg.speed_images]
        imgs = [cv2.imread(str(self.work / "images" / f"{n}.jpg")) for n in names]
        res = {"n_images": len(imgs), "imgsz": self.cfg.yolo_imgsz, "env": environment_info()}
        devices = [("gpu", 0, "cuda")] if torch.cuda.is_available() else []
        devices.append(("cpu", "cpu", "cpu"))
        for tag, ydev, tdev in devices:
            det = PersonDetector(self.art / "models" / "yolo_person.pt", imgsz=self.cfg.yolo_imgsz,
                                 conf=self.cfg.det_conf, device=ydev)
            clf = PPEClassifier(self.art / "models" / "cnn_ppe.pt", device=tdev)
            for im in imgs[:5]:
                det.detect(im)
            t0 = time.perf_counter()
            dets = [det.detect(im) for im in imgs]
            t_det = (time.perf_counter() - t0) / max(len(imgs), 1)
            boxes = [[d.box for d in ds] for ds in dets]
            n_crops = sum(len(b) for b in boxes)
            clf.predict(imgs[0], [(0, 0, 50, 100)])
            t0 = time.perf_counter()
            for im, b in zip(imgs, boxes):
                clf.predict(im, b)
            t_cls = (time.perf_counter() - t0) / max(len(imgs), 1)
            res[tag] = {"detection_ms_per_image": 1000 * t_det, "classification_ms_per_image": 1000 * t_cls,
                        "mean_persons_per_image": n_crops / max(len(imgs), 1),
                        "pipeline_fps_estimate": 1.0 / max(t_det + t_cls, 1e-9),
                        "torch_threads": torch.get_num_threads()}
        D.save_json(res, self.art / "metrics" / "speed_kaggle.json")
        print(json.dumps({k: v for k, v in res.items() if k != "env"}, indent=1))
        self.mark("speed")
        return res

    def step_examples(self) -> list[str]:
        if not self._step("examples"):
            return sorted(p.name for p in (self.art / "examples").glob("*.jpg"))
        from ..annotate import annotate
        from ..pipeline import PersonResult

        det, clf, rules = self._load_pipeline_parts()
        names = self._test_images()
        rng = random.Random(self.cfg.seed)
        rng.shuffle(names)
        saved = []
        for n in names:
            if len(saved) >= self.cfg.n_examples:
                break
            img = cv2.imread(str(self.work / "images" / f"{n}.jpg"))
            dets = det.detect(img)
            if not dets:
                continue
            probs = clf.predict_dicts(img, [d.box for d in dets])
            persons = []
            for i, (d, p) in enumerate(zip(dets, probs)):
                a = assess(p, rules, d.box, d.conf, img.shape)
                persons.append(PersonResult(i + 1, d.box, d.conf, p, a.status, a.missing, a.uncertain, a.reasons, "test"))
            out = annotate(img, persons, "SH17 test")
            fn = f"test_{len(saved) + 1:02d}_{n[:40]}.jpg"
            cv2.imwrite(str(self.art / "examples" / fn), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved.append(fn)
        self.mark("examples")
        return saved

    # ------------------------------------------------------------------ 5. export
    def step_export(self) -> Path:
        from ..cnn import default_cnn_config

        th = self.state["data"]["thresholds"]
        model_cfg = {
            "created_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
            "ppe_version": __version__,
            "code_hash": code_hash(),
            "smoke_test": self.cfg.smoke_test,
            "detector": {"weights": "yolo_person.pt", "base": self.cfg.yolo_model, "classes": {"0": "person"},
                         "imgsz": self.cfg.yolo_imgsz, "default_conf": self.cfg.det_conf},
            "cnn": {**default_cnn_config(), "arch": self.cfg.cnn_arch, "weights": "cnn_ppe.pt"},
            "thresholds": {a: {"t_low": th[a]["t_low"], "t_high": th[a]["t_high"], "t_opt": th[a]["t_opt"]}
                           for a in ATTRIBUTES},
            "label_rules": {"head_in_person_ioa": HEAD_IN_PERSON_IOA, "helmet_on_head": HELMET_ON_HEAD, "head_zone_up": HEAD_ZONE_UP, "head_zone_side": HEAD_ZONE_SIDE,
                            "vest_in_person_ioa": VEST_IN_PERSON_IOA, "vest_ambiguous_ioa": VEST_AMBIGUOUS_IOA,
                            "min_person_height_px": MIN_PERSON_HEIGHT_PX},
            "sh17_class_names": {str(k): v for k, v in SH17_NAMES.items()},
        }
        D.save_json(model_cfg, self.art / "config" / "model_config.json")
        D.save_json({"attributes": list(ATTRIBUTES), "detector_classes": {"0": "person"},
                     "sh17_classes": {str(k): v for k, v in SH17_NAMES.items()}},
                    self.art / "config" / "class_mapping.json")
        D.save_json(asdict(self.cfg), self.art / "config" / "run_config.json")
        D.save_json({
            "dataset": "SH17 — Safe Human dataset (Ahmad & Rahimi)",
            "kaggle_slug": D.SH17_SLUG, "local_root": str(self.root),
            "github": "https://github.com/ahmadmughees/SH17dataset",
            "paper": "arXiv:2407.04590 ; Journal of Safety Science and Resilience (2025), doi:10.1016/j.jnlssr.2024.09.002",
            "license": "CC BY-NC-SA 4.0 (images : licence Pexels)",
            "n_images_used": self.state["data"].get("n_images_ok"),
            "limit_images": self.cfg.limit_images,
        }, self.art / "provenance" / "dataset.json")
        D.save_json(environment_info(), self.art / "provenance" / "environment.json")
        D.save_json(self.state, self.art / "provenance" / "run_state.json")

        files = sorted(p for p in self.art.rglob("*") if p.is_file() and p.name != "manifest.json")
        manifest = {"format": "ppe_artifacts/v1", "created_utc": model_cfg["created_utc"], "code_hash": model_cfg["code_hash"],
                    "smoke_test": self.cfg.smoke_test,
                    "files": {p.relative_to(self.art).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                              for p in files}}
        D.save_json(manifest, self.art / "manifest.json")
        zp = Path(self.cfg.zip_path)
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.art.rglob("*")):
                if p.is_file():
                    z.write(p, Path("ppe_artifacts") / p.relative_to(self.art))
        print(f"Archive : {zp} ({zp.stat().st_size / 1e6:.1f} Mo, {len(files) + 1} fichiers)")
        self.mark("export")
        return zp

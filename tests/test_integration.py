"""Tests d'intégration : pipeline complet, vidéo, notebook, import d'archive."""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def cnn_checkpoint(tmp_path_factory):
    """Checkpoint CNN NON entraîné (poids aléatoires) : sert uniquement à tester la mécanique."""
    from ppe.cnn import build_model, default_cnn_config, save_checkpoint

    p = tmp_path_factory.mktemp("models") / "cnn_untrained.pt"
    torch.manual_seed(0)
    save_checkpoint(p, build_model(pretrained=False), default_cnn_config(), {"epoch": 0, "val_mean_f1": 0.0})
    return p


@pytest.fixture(scope="module")
def pipeline(cnn_checkpoint):
    from ppe.config import load_config
    from ppe.pipeline import PPEPipeline

    cfg = load_config(overrides={"models": {"classifier": str(cnn_checkpoint), "model_config": "models/__none__.json"}})
    return PPEPipeline(cfg)


def _assets():
    import ultralytics
    return Path(ultralytics.__file__).parent / "assets"


def test_cnn_checkpoint_roundtrip(cnn_checkpoint):
    from ppe.classifier import PPEClassifier

    clf = PPEClassifier(cnn_checkpoint)
    img = np.zeros((480, 640, 3), np.uint8)
    p = clf.predict(img, [(10, 10, 100, 300), (200, 50, 300, 400)])
    assert p.shape == (2, 2) and ((p >= 0) & (p <= 1)).all()
    assert clf.predict(img, []).shape == (0, 2)


def test_pipeline_image(pipeline):
    img = cv2.imread(str(_assets() / "bus.jpg"))
    res = pipeline.process_image(img, pipeline.zones.names[0])
    assert len(res.persons) >= 2  # bus.jpg contient plusieurs piétons
    assert res.annotated.shape == img.shape
    for p in res.persons:
        assert p.status in ("CONFORME", "NON_CONFORME", "INDETERMINE")
        assert set(p.probs) == {"helmet", "vest"}
    table = pipeline.session.events.persons_df(min_frames=1)
    assert len(table) == len(res.persons)


def test_pipeline_video_tracking_dedup(pipeline, tmp_path):
    """Vidéo synthétique (image fixe répétée) : les mêmes personnes gardent leur ID et
    ne sont pas comptées à chaque image."""
    from ppe.video import process_video

    img = cv2.imread(str(_assets() / "bus.jpg"))
    img = cv2.resize(img, (img.shape[1] // 2 * 2 // 2, img.shape[0] // 2 * 2 // 2))
    src = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (img.shape[1], img.shape[0]))
    for k in range(30):
        w.write(np.roll(img, k, axis=1))
    w.release()
    r = process_video(pipeline, src, tmp_path / "out.mp4", pipeline.zones.names[0], max_width=None)
    assert r["frames"] == 30 and Path(r["output"]).stat().st_size > 0
    persons = r["persons"]
    assert 1 <= len(persons) <= 6, persons  # personnes uniques, pas 30 × N
    events = r["events"]
    assert events.duplicated(subset=["track_id", "missing"]).sum() == 0
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 29


def test_notebook_embeds_identical_code():
    import nbformat

    nb = nbformat.read(ROOT / "notebooks" / "train_ppe.ipynb", as_version=4)
    embedded = {}
    for c in nb.cells:
        if c.cell_type == "code" and c.source.startswith("%%writefile "):
            first, _, body = c.source.partition("\n")
            embedded[first.split(maxsplit=1)[1].strip()] = body
    repo = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
            for p in (ROOT / "ppe").rglob("*.py") if "__pycache__" not in p.parts}
    assert set(embedded) == set(repo), "notebook à régénérer : python scripts/build_notebook.py"
    for k in repo:
        assert embedded[k].replace("\r\n", "\n") == repo[k].replace("\r\n", "\n"), f"{k} diffère : régénérer le notebook"


def test_import_rejects_path_traversal(tmp_path):
    import import_artifacts as ia

    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("ppe_artifacts/../../evil.txt", "x")
    with pytest.raises(ia.ImportErrorPPE):
        ia.safe_extract(z, tmp_path / "x")


def test_import_rejects_incomplete_archive(tmp_path):
    import import_artifacts as ia

    z = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("ppe_artifacts/manifest.json", json.dumps({"files": {}}))
    assert ia.main([str(z), "--dry-run"]) == 1

"""Tests unitaires des briques métier (sans modèles)."""
import numpy as np
import pytest

from ppe.compliance import ABSENT, PRESENT, UNCERTAIN, ComplianceRules, assess, item_state
from ppe.constants import (SH17_HEAD, SH17_HELMET, SH17_PERSON, SH17_VEST, STATUS_COMPLIANT,
                           STATUS_INDETERMINATE, STATUS_NON_COMPLIANT)
from ppe.events import EventManager, zone_statistics
from ppe.geometry import greedy_match, ioa, iou, iou_matrix, yolo_to_xyxy
from ppe.labels import Annotation, derive_person_labels, gt_status, read_yolo_labels
from ppe.metrics import average_precision, binary_metrics, detection_iou_stats, e2e_confusion, select_thresholds
from ppe.preprocess import expand_box, letterbox, prepare_batch
from ppe.splitting import cross_split_groups, dhash, group_near_duplicates, group_split
from ppe.tracking import TrackRegistry
from ppe.zones import zones_from_config


# ---------------------------------------------------------------- géométrie
def test_iou_ioa():
    a, b = (0, 0, 10, 10), (5, 5, 15, 15)
    assert iou(a, b) == pytest.approx(25 / 175)
    assert ioa((2, 2, 4, 4), a) == 1.0
    assert iou_matrix(np.array([a]), np.array([a, b]))[0, 0] == pytest.approx(1.0)


def test_yolo_to_xyxy():
    assert yolo_to_xyxy(0.5, 0.5, 0.2, 0.4, 100, 200) == pytest.approx((40, 60, 60, 140))


def test_greedy_match_one_to_one():
    m = np.array([[0.9, 0.8], [0.85, 0.1]])
    pairs = greedy_match(m, 0.5)
    assert [(r, c) for r, c, _ in pairs] == [(0, 0)]  # (1,0) bloqué par (0,0) ; (1,1)=0.1 < seuil


# ---------------------------------------------------------------- labels (porté vs présent)
def _scene(helmet_box=None, vest_box=None, head=True):
    anns = [Annotation(SH17_PERSON, (100, 100, 200, 400))]
    if head:
        anns.append(Annotation(SH17_HEAD, (130, 105, 170, 150)))
    if helmet_box:
        anns.append(Annotation(SH17_HELMET, helmet_box))
    if vest_box:
        anns.append(Annotation(SH17_VEST, vest_box))
    return anns


def test_helmet_worn_and_vest_worn():
    pl = derive_person_labels(_scene((128, 95, 172, 130), (110, 160, 190, 280)))[0]
    assert (pl.helmet, pl.vest) == (1, 1)
    assert pl.gt_status == "CONFORME"


def test_helmet_in_hand_is_not_worn():
    # casque présent dans la boîte personne mais au niveau de la main, pas sur la tête
    pl = derive_person_labels(_scene((105, 300, 140, 330)))[0]
    assert pl.helmet == 0 and pl.vest == 0
    assert pl.gt_status == "NON_CONFORME"


def test_helmet_above_head_box_convention():
    # tête annotée SOUS le casque (front -> menton) : intersection casque∩tête nulle mais casque porté
    anns = [Annotation(SH17_PERSON, (100, 80, 200, 400)), Annotation(SH17_HEAD, (130, 110, 170, 150)),
            Annotation(SH17_HELMET, (126, 88, 174, 110))]
    assert derive_person_labels(anns)[0].helmet == 1


def test_helmet_held_at_shoulder_not_worn():
    anns = [Annotation(SH17_PERSON, (100, 80, 200, 400)), Annotation(SH17_HEAD, (130, 100, 170, 150)),
            Annotation(SH17_HELMET, (165, 160, 205, 190))]  # tenu à côté de l'épaule, sous la tête
    assert derive_person_labels(anns)[0].helmet == 0


def test_head_not_visible_gives_unknown():
    pl = derive_person_labels(_scene((128, 95, 172, 130), head=False))[0]
    assert pl.helmet == -1


def test_vest_ambiguous():
    # gilet à 40 % dans la personne -> inconnu
    pl = derive_person_labels(_scene(vest_box=(160, 200, 260, 300)))[0]
    assert pl.vest == -1


def test_small_person_excluded():
    anns = [Annotation(SH17_PERSON, (0, 0, 10, 30))]
    assert derive_person_labels(anns) == []


def test_overlapping_persons_head_owner():
    anns = [Annotation(SH17_PERSON, (100, 100, 200, 400)), Annotation(SH17_PERSON, (150, 100, 260, 400)),
            Annotation(SH17_HEAD, (200, 105, 240, 150)), Annotation(SH17_HELMET, (198, 95, 242, 130))]
    labels = derive_person_labels(anns)
    assert labels[0].helmet == -1   # la tête appartient à la 2e personne
    assert labels[1].helmet == 1


def test_gt_status():
    assert gt_status(0, -1) == "NON_CONFORME"
    assert gt_status(1, -1) == "INCONNU"
    assert gt_status(1, 1) == "CONFORME"


def test_read_yolo_labels(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.2 0.4\n10 0.1 0.1 0.1 0.1\n")
    anns = read_yolo_labels(p, 100, 200)
    assert [a.cls for a in anns] == [0, 10]
    p.write_text("0 0.5\n")
    with pytest.raises(ValueError):
        read_yolo_labels(p, 100, 100)


# ---------------------------------------------------------------- split anti-fuite
def test_dhash_near_duplicates_grouped_and_split_together():
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    other = (rng.random((64, 64)) * 255).astype(np.uint8)
    noisy = np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    hashes = [dhash(base), dhash(noisy), dhash(other)]
    groups = group_near_duplicates(hashes, 6)
    assert groups[0] == groups[1] != groups[2]
    many = groups * 20
    splits = group_split([g + 1000 * (i // 3) for i, g in enumerate(many)], seed=1)
    leak = cross_split_groups([g + 1000 * (i // 3) for i, g in enumerate(many)], splits)
    assert leak["n_groups_spanning_splits"] == 0


def test_group_split_ratios():
    groups = list(range(1000))
    s = group_split(groups, (0.7, 0.15, 0.15), seed=0)
    assert abs(s.count("train") - 700) <= 2 and abs(s.count("test") - 150) <= 2


# ---------------------------------------------------------------- conformité
RULES = ComplianceRules(required=("helmet", "vest"), t_low={"helmet": .3, "vest": .3},
                        t_high={"helmet": .7, "vest": .7}, min_box_height=60, min_det_conf=.4)


def test_item_state():
    assert item_state(.9, .3, .7) == PRESENT
    assert item_state(.1, .3, .7) == ABSENT
    assert item_state(.5, .3, .7) == UNCERTAIN


@pytest.mark.parametrize("probs,expected", [
    ({"helmet": .95, "vest": .9}, STATUS_COMPLIANT),
    ({"helmet": .05, "vest": .9}, STATUS_NON_COMPLIANT),
    ({"helmet": .5, "vest": .9}, STATUS_INDETERMINATE),
    ({"helmet": .5, "vest": .05}, STATUS_NON_COMPLIANT),  # une absence certaine prime sur l'incertitude
    ({"helmet": None, "vest": None}, STATUS_INDETERMINATE),
])
def test_assess(probs, expected):
    assert assess(probs, RULES).status == expected


def test_assess_visibility_blocks_absence_only():
    small = (10, 100, 40, 140)  # 40 px de haut
    a = assess({"helmet": .05, "vest": .95}, RULES, small, .9, (480, 640))
    assert a.status == STATUS_INDETERMINATE and "helmet" in a.uncertain
    b = assess({"helmet": .95, "vest": .95}, RULES, small, .9, (480, 640))
    assert b.status == STATUS_COMPLIANT


def test_assess_head_out_of_frame():
    box = (100, 0, 200, 300)  # touche le bord haut
    a = assess({"helmet": .05, "vest": .95}, RULES, box, .9, (480, 640))
    assert a.status == STATUS_INDETERMINATE
    c = assess({"helmet": .95, "vest": .05}, RULES, box, .9, (480, 640))
    assert c.status == STATUS_NON_COMPLIANT and c.missing == ["vest"]


def test_zone_specific_requirements():
    r = ComplianceRules(required=("helmet",), t_low=RULES.t_low, t_high=RULES.t_high)
    assert assess({"helmet": .95, "vest": .01}, r).status == STATUS_COMPLIANT


# ---------------------------------------------------------------- suivi / événements
def test_track_smoothing_and_reclassification():
    reg = TrackRegistry(("helmet", "vest"), window=3, every_n=3)
    reg.get(1, 0, 0.0)
    assert reg.needs_classification(1, 0)
    reg.update_probs(1, 0, {"helmet": 1.0, "vest": 0.0})
    assert not reg.needs_classification(1, 1)
    assert reg.needs_classification(1, 3)
    reg.update_probs(1, 3, {"helmet": 0.0, "vest": 0.0})
    assert reg.tracks[1].smoothed()["helmet"] == pytest.approx(0.5)
    reg.observe(1, 3, 0.1, STATUS_COMPLIANT, "A", .9)
    assert reg.prune(200)[0].track_id == 1


def test_event_deduplication():
    em = EventManager(min_persist_frames=3, cooldown_s=10)
    probs = {"helmet": .1, "vest": .9}
    n = 0
    for f in range(100):  # 100 images (4 s à 25 FPS) de la même personne non conforme
        ev = em.observe(7, "A", STATUS_NON_COMPLIANT, ["helmet"], probs, .9, f, f / 25, status_streak=f + 1)
        n += ev is not None
    assert n == 1
    # après le délai de réarmement, une nouvelle alerte est autorisée
    assert em.observe(7, "A", STATUS_NON_COMPLIANT, ["helmet"], probs, .9, 400, 16.0, 400) is not None
    # persistance insuffisante -> pas d'alerte
    assert em.observe(8, "A", STATUS_NON_COMPLIANT, ["vest"], probs, .9, 1, 0.0, 1) is None
    persons = em.persons_df(min_frames=1)
    assert set(persons.track_id) == {7, 8}
    assert persons.set_index("track_id").loc[7, "statut_final"] == STATUS_NON_COMPLIANT
    stats = zone_statistics(persons, em.events_df())
    assert int(stats.loc[0, "personnes"]) == 2 and int(stats.loc[0, "alertes"]) == 2


def test_zone_assignment_polygon():
    zm = zones_from_config([{"name": "A", "polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}, {"name": "B"}])
    assert zm.assign((10, 10, 50, 100), (100, 200), "B") == "A"
    assert zm.assign((150, 10, 190, 100), (100, 200), "B") == "B"
    assert zm.get("A").required == ("helmet", "vest")


# ---------------------------------------------------------------- prétraitement
def test_letterbox_and_batch():
    img = np.zeros((300, 100, 3), np.uint8)
    lb = letterbox(img, 224)
    assert lb.shape == (224, 224, 3) and lb[0, 0, 0] == 114 and lb[112, 112, 0] == 0
    assert expand_box((10, 10, 20, 20), 0.5, 100, 100) == (5, 5, 25, 25)
    x = prepare_batch(np.zeros((480, 640, 3), np.uint8), [(0, 0, 100, 200), (600, 400, 700, 500)])
    assert tuple(x.shape) == (2, 3, 224, 224)


# ---------------------------------------------------------------- métriques
def test_select_thresholds_band():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.6 + rng.random(2000) * 0.4, 0, 1)
    th = select_thresholds(y, p, 0.9)
    assert th["t_low"] <= th["t_opt"] <= th["t_high"]
    m = binary_metrics(y, p, th["t_opt"])
    assert m["f1"] > 0.9


def test_average_precision_perfect_and_iou_stats():
    gt = [np.array([[0, 0, 10, 10], [20, 20, 30, 30]])]
    preds = [(np.array([[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]]), np.array([.9, .8, .1]))]
    assert average_precision(gt, preds, .5)["ap"] == pytest.approx(1.0)
    preds_bad = [(np.array([[50, 50, 60, 60], [0, 0, 10, 10]]), np.array([.9, .8]))]
    assert average_precision(gt, preds_bad, .5)["ap"] == pytest.approx(0.25)
    st = detection_iou_stats(gt, [np.array([[0, 0, 10, 10]])])
    assert st["recall"] == 0.5 and st["mean_iou_matched"] == pytest.approx(1.0)


def test_e2e_confusion():
    r = e2e_confusion([("CONFORME", "CONFORME"), ("NON_CONFORME", "NON_CONFORME"),
                       ("NON_CONFORME", "INDETERMINE"), ("CONFORME", "NON_CONFORME"), ("INCONNU", "NON_DETECTE")])
    assert r["violation_recall"] == 0.5 and r["violation_precision_vs_known"] == 0.5

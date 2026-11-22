"""Rapport académique 4 pages (DOCX + PDF) généré à partir des résultats réels."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .data import Results, f, findings

ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
MUTED = RGBColor(0x52, 0x51, 0x4E)
BODY_PT = 10

BIBLIO = [
    "Ahmad, H. M., & Rahimi, A. (2025). SH17: A dataset for human safety and personal protective equipment detection "
    "in manufacturing industry. Journal of Safety Science and Resilience. doi:10.1016/j.jnlssr.2024.09.002 (arXiv:2407.04590).",
    "Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. CVPR.",
    "Liu, W., Anguelov, D., Erhan, D., et al. (2016). SSD: Single Shot MultiBox Detector. ECCV.",
    "Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics (AGPL-3.0).",
    "Howard, A., Sandler, M., Chu, G., et al. (2019). Searching for MobileNetV3. ICCV.",
    "Zhang, Y., Sun, P., Jiang, Y., et al. (2022). ByteTrack: Multi-object tracking by associating every detection box. "
    "ECCV, LNCS 13682, 1-21. doi:10.1007/978-3-031-20047-2_1.",
    "Nath, N. D., Behzadan, A. H., & Paal, S. G. (2020). Deep learning for site safety: Real-time detection of personal "
    "protective equipment. Automation in Construction, 112, 103085. doi:10.1016/j.autcon.2020.103085.",
    "Wang, Z., Wu, Y., Yang, L., et al. (2021). Fast personal protective equipment detection for real construction sites "
    "using deep learning approaches. Sensors, 21(10), 3478. doi:10.3390/s21103478.",
]


# ----------------------------------------------------------------------------- helpers
def _shade(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _no_borders(table) -> None:
    tbl = table._tbl
    borders = OxmlElement("w:tblBorders")
    for b in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{b}"); e.set(qn("w:val"), "nil"); borders.append(e)
    tbl.tblPr.append(borders)


def _para(doc_or_cell, text: str = "", size: float = BODY_PT, bold=False, italic=False, color=None,
          align=None, after: float = 2, before: float = 0):
    p = doc_or_cell.add_paragraph()
    pf = p.paragraph_format
    pf.space_after, pf.space_before, pf.line_spacing = Pt(after), Pt(before), 1.0
    if align:
        p.alignment = align
    if text:
        _runs(p, text, size, bold, italic, color)
    return p


def _runs(p, text: str, size: float = BODY_PT, bold=False, italic=False, color=None) -> None:
    """Texte avec gras inline **...**."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.font.size = Pt(size)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if color is not None:
            r.font.color.rgb = color


def _h(doc, text: str, size: float = 12) -> None:
    p = _para(doc, "", after=2, before=5)
    p.paragraph_format.keep_with_next = True
    _runs(p, text, size, bold=True, color=ACCENT)


def _bullets(doc, items: list[str], size: float = BODY_PT) -> None:
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.0
        _runs(p, it, size)


def _table(doc, rows: list[list[str]], widths_cm: list[float], size: float = 8.5, header=True):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths_cm[j])
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            _runs(p, str(val), size, bold=header and i == 0)
            if header and i == 0:
                _shade(c, "E8EDF3")
    return t


def _images_row(doc, items: list[tuple[Path | None, float, str]]) -> None:
    """Rangée d'images (chemin, largeur cm, légende) dans un tableau sans bordure."""
    items = [it for it in items if it[0] and Path(it[0]).exists()]
    if not items:
        return
    t = doc.add_table(rows=2, cols=len(items))
    _no_borders(t)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, (img, w, cap) in enumerate(items):
        p = t.cell(0, j).paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_picture(str(img), width=Cm(w))
        c = t.cell(1, j).paragraphs[0]
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(2)
        _runs(c, cap, 8, italic=True, color=MUTED)


def _page_break(doc) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------------------- contenu
def build(r: Results, figs: dict, out_docx: Path, scale: float = 1.0) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(1.9))
    sec.top_margin, sec.bottom_margin = Cm(1.6), Cm(1.6)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    sec.footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    _runs(sec.footer.paragraphs[0], f"{r.meta['sous_titre']} — {r.meta['annee']}", 8, color=MUTED)
    if r.draft:
        _runs(sec.header.paragraphs[0], ("BROUILLON DE MISE EN PAGE — données de smoke-test, résultats NON significatifs" if r.smoke else "BROUILLON — incomplet : " + "; ".join(m.split(" (")[0] for m in r.missing)),
              9, bold=True, color=RGBColor(0xD9, 0x30, 0x25))

    y, c, e = r.yolo, r.cnn, r.e2e
    fd = findings(r)
    ATTR_FR = {'helmet': 'casque', 'vest': 'gilet'}
    yf, yc = y["finetuned"], y["coco_yolov8n"]
    yu = y["finetuned_ultralytics_test"]
    lab = r.labels
    n_persons = sum(v["persons"] for k, v in lab.items() if k in ("train", "val", "test"))
    bench = (r.bench_cpu or {}).get("runs", [])
    best_cpu = min(bench, key=lambda b: b["total_ms_median"]) if bench else None

    # ================================================================== PAGE 1
    _para(doc, r.meta["titre"], 16, bold=True, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    _para(doc, r.meta["sous_titre"], 11, align=WD_ALIGN_PARAGRAPH.CENTER, color=MUTED, after=1)
    _para(doc, ", ".join(r.meta["auteurs"]) + f" — {r.meta['formation']}, {r.meta['etablissement']}", 10,
          align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
    _para(doc, f"Encadrant : {r.meta['encadrant']} — Année {r.meta['annee']}", 9, color=MUTED,
          align=WD_ALIGN_PARAGRAPH.CENTER, after=6)

    box = doc.add_table(rows=1, cols=1); _shade(box.cell(0, 0), "F3F5F8")
    bp = box.cell(0, 0).paragraphs[0]
    _runs(bp, "**Résumé.** Nous proposons une chaîne complète de contrôle du port des EPI : un détecteur **YOLOv8n** "
              "fine-tuné sur le dataset industriel **SH17** localise les personnes, un **CNN MobileNetV3-Small** "
              "estime sur chaque personne la probabilité de **casque porté** et de **gilet porté**, puis des règles par "
              f"zone produisent un statut conforme / non conforme / indéterminé et des alertes dédupliquées. Sur le test : "
              f"AP50 personnes **{f(yf['AP50'])}** (contre {f(yc['AP50'])} pour YOLOv8n COCO), F1 casque "
              f"**{f(c['helmet']['test_at_t_opt']['f1'])}**, F1 gilet **{f(c['vest']['test_at_t_opt']['f1'])}**, rappel des "
              f"infractions de bout en bout **{f(e.get('violation_recall'), pct=True)}**"
              + (f" ; inférence locale **{f(best_cpu['fps_median'], 1)} FPS** (i7-1165G7, sans GPU NVIDIA)." if best_cpu else "."),
          9.5)
    bp.paragraph_format.space_after = Pt(2)

    _h(doc, "1. Contexte")
    _para(doc, "Dans les usines (phosphates, automobile, logistique portuaire…), une part importante des accidents graves "
               "survient lorsque les opérateurs ne portent pas leurs équipements de protection individuelle (EPI) : casque, "
               "gilet haute visibilité, gants. Le contrôle visuel humain est intermittent ; les caméras déjà installées "
               "permettent un contrôle continu, à condition de disposer d'un système fiable, explicable et peu coûteux.")
    _h(doc, "2. Problématique")
    _para(doc, "Comment détecter automatiquement les employés **non conformes** en distinguant un EPI **porté** d'un EPI "
               "simplement **présent** dans l'image (casque tenu à la main, posé), tout en gérant les occlusions, les "
               "personnes lointaines et les cas ambigus, et en fonctionnant en temps réel sur un ordinateur portable sans GPU ?")
    _h(doc, "3. Objectifs")
    _bullets(doc, [
        "Chaîne imposée par le sujet : **détection des personnes (YOLO) → classification casque/gilet (CNN) → alerte**.",
        "Statut à trois états (vert conforme, rouge non conforme, **jaune indéterminé**) avec EPI manquants et confiances.",
        "Suivi temporel des personnes (identifiants) et **déduplication des alertes** : une personne n'est pas comptée à chaque image.",
        "Statistiques par zone (bâtiments A, B…), tableau de conformité, vidéo annotée, export CSV.",
        "Application temps réel (webcam) et évaluation rigoureuse : mAP/IoU, précision/rappel/F1, matrices de confusion, vitesse.",
    ])
    examples = sorted((r.kaggle / "examples").glob("*.jpg"))[:2]
    _images_row(doc, [(p, 8.2 * scale, f"Prédiction réelle sur une image test SH17 ({p.stem.split('_')[1]})") for p in examples])
    _page_break(doc)

    # ================================================================== PAGE 2
    _h(doc, "4. Données : dataset SH17")
    integ, leak = r.integrity, r.leakage
    _table(doc, [
        ["Source", "Licence", "Images", "Annotations", "Classes utilisées (indices sh17.yaml)"],
        ["SH17 (Ahmad & Rahimi, 2025) — Kaggle / GitHub", "CC BY-NC-SA 4.0 (images Pexels)", f(integ["n_images"]),
         f"{f(integ['n_annotations'])} boîtes, YOLO", "person (0), helmet (10), head (12), safety-vest (16)"],
    ], [4.2, 3.2, 1.6, 2.6, 5.6])
    _para(doc, "", after=2)
    _para(doc, f"**Intégrité vérifiée** : {f(integ['bad_lines'])} ligne invalide, {f(integ['bad_class_ids'])} classe hors "
               f"plage, {f(integ['n_images_without_label'])} image sans label. L'ordre des classes du README ne correspond "
               "pas aux indices YOLO ; la correspondance de `sh17.yaml` a été **contrôlée empiriquement** "
               f"(têtes dans une personne : {f(r.mapping['rates']['head_in_person'], pct=True)}, casques sur une tête : "
               f"{f(r.mapping['rates']['helmet_on_head'], pct=True)}). Les images (jusqu'à 8192 px) sont réduites à "
               f"{r.run_cfg['max_side']} px.")
    rules = lab["rules"]
    _para(doc, "**Labels « porté » dérivés et vérifiables.** SH17 annote des objets, pas le port. Pour chaque personne : "
               f"casque porté si ≥ {int(100 * rules['helmet_on_head'])} % d'un casque se trouve dans la zone de tête (tête élargie de "
               f"{int(100 * rules.get('head_zone_up', 0))} % vers le haut) d'une tête appartenant à cette "
               f"personne (tête contenue à ≥ {int(100 * rules['head_in_person_ioa'])} %) ; tête invisible ⇒ label **inconnu**, "
               f"masqué dans la perte. Gilet porté si ≥ {int(100 * rules['vest_in_person_ioa'])} % du gilet est dans la "
               f"personne ; recouvrement entre {int(100 * rules['vest_ambiguous_ioa'])} et "
               f"{int(100 * rules['vest_in_person_ioa'])} % ⇒ inconnu. Personnes < {rules['min_person_height_px']} px exclues.")
    gl, go = leak["leakage_group_split"], leak["leakage_official_split"]
    _para(doc, f"**Split sans fuite.** dHash 64 bits + union-find (Hamming ≤ {leak['max_hamming']}) : "
               f"{f(gl['n_groups_multi_image'])} groupes de quasi-doublons. Le split officiel en place "
               f"{f(go['n_groups_spanning_splits'])} à cheval sur train/val ({f(go['n_images_in_spanning_groups'])} images) ; "
               f"notre split groupé 70/15/15 en a {f(gl['n_groups_spanning_splits'])}.")
    rows = [["Split", "Images", "Personnes", "Casque 1 / 0 / inconnu", "Gilet 1 / 0 / inconnu", "Conformes / non conformes / inconnus"]]
    for s in ("train", "val", "test"):
        v = lab[s]
        hh, vv, gs = v["helmet"], v["vest"], v["gt_status"]
        rows.append([s, f(leak["split_sizes"].get(s, 0)), f(v["persons"]),
                     f"{hh.get('1', 0)} / {hh.get('0', 0)} / {hh.get('-1', 0)}", f"{vv.get('1', 0)} / {vv.get('0', 0)} / {vv.get('-1', 0)}",
                     f"{gs.get('CONFORME', 0)} / {gs.get('NON_CONFORME', 0)} / {gs.get('INCONNU', 0)}"])
    _table(doc, rows, [1.4, 1.5, 1.8, 3.6, 3.6, 5.2])
    _h(doc, "5. Méthodologie et architecture YOLO + CNN")
    _images_row(doc, [(figs["architecture"], 17.0 * scale, "Figure 1 — Pipeline de bout en bout (même code en entraînement et en inférence)")])
    _bullets(doc, [
        "**Détection** : YOLOv8n pré-entraîné COCO, fine-tuné sur la seule classe « person » de SH17 "
        f"({r.run_cfg['yolo_imgsz']} px) ; suivi **ByteTrack** pour des identifiants temporaires.",
        "**ROI** : recadrage de la personne détectée (+10 % de contexte), letterbox 224×224, normalisation ImageNet. "
        "L'association EPI ↔ personne est donc **par construction** (pas d'heuristique de position).",
        "**CNN** : MobileNetV3-Small (ImageNet) à 2 sorties sigmoïdes ; BCE **masquée** pour les labels inconnus, "
        "pondération des positifs, jitter des boîtes (robustesse aux boîtes du détecteur), AdamW + cosinus.",
        "**Décision** : seuils t_bas/t_haut calibrés sur la validation (précision visée "
        f"{f(r.run_cfg['threshold_target'], pct=True)}) ; entre les deux ⇒ indéterminé. Une tête hors champ, une personne "
        "trop petite ou une détection peu sûre interdisent de conclure à une absence."
        + (f" Sur ce run, la précision visée n'est atteinte à aucun seuil de validation pour "
           f"{' et '.join(ATTR_FR[a] for a in fd['band_empty'])} : bande vide (t_bas = t_haut), les indéterminés "
           "proviennent alors des seules règles de visibilité." if fd["band_empty"] else ""),
        "**Temps** : lissage des probabilités par track, alerte si non-conformité persistante (5 images), une seule alerte par "
        "personne et par EPI manquant (délai de réarmement 30 s).",
    ])
    _page_break(doc)

    # ================================================================== PAGE 3
    _h(doc, "6. Entraînement")
    hist = r.cnn_hist
    ytime = r.run_cfg  # paramètres
    cnn_info = {}
    try:
        import json
        cnn_info = json.loads((r.kaggle / "provenance" / "run_state.json").read_text(encoding="utf-8"))["data"]
    except Exception:
        pass
    yolo_epochs = len(r.yolo_hist) if r.yolo_hist is not None else "n.d."
    _table(doc, [
        ["", "YOLOv8n (personnes)", "MobileNetV3-Small (casque, gilet)"],
        ["Matériel", r.env.get("gpu") or "CPU", r.env.get("gpu") or "CPU"],
        ["Époques effectuées (max.)", f"{yolo_epochs} ({ytime['yolo_epochs']})", f"{len(hist)} ({ytime['cnn_epochs']})"],
        ["Lot / taille d'entrée", f"{ytime['yolo_batch']} / {ytime['yolo_imgsz']} px", f"{ytime['cnn_batch']} / 224 px"],
        ["Durée mesurée", f(cnn_info.get('yolo_train_time_s', 0) / 60, 1) + " min",
         f((cnn_info.get('cnn_train') or {}).get('train_time_s', 0) / 60, 1) + " min"],
        ["Échantillons d'entraînement", f(leak["split_sizes"].get("train", 0)) + " images",
         f(lab["train"]["persons"]) + " personnes"],
    ], [4.5, 6.0, 6.5])
    _h(doc, "7. Résultats expérimentaux (split test, jamais vu)")
    _table(doc, [
        ["Détecteur (classe personne)", "AP50", "AP50-95", f"Précision@{yf['at_conf']}", f"Rappel@{yf['at_conf']}", "IoU moyen"],
        ["YOLOv8n COCO (sans fine-tuning)", f(yc["AP50"]), f(yc["AP50_95"]), f(yc["precision"]), f(yc["recall"]), f(yc["mean_iou_matched"])],
        ["YOLOv8n fine-tuné SH17", f(yf["AP50"]), f(yf["AP50_95"]), f(yf["precision"]), f(yf["recall"]), f(yf["mean_iou_matched"])],
        ["Validateur Ultralytics (fine-tuné)", f(yu["mAP50"]), f(yu["mAP50_95"]), f(yu["precision"]), f(yu["recall"]), "—"],
    ], [5.6, 1.8, 1.9, 2.6, 2.4, 2.0])
    _para(doc, f"Avec une procédure d'évaluation identique pour les deux modèles, {fd['yolo_txt']}.", 9.5, after=2)
    rows = [["CNN (seuil t_opt)", "t_bas / t_opt / t_haut", "Précision", "Rappel", "F1", "Rappel « absent »", "AUC", "Couverture 3 états"]]
    for a, nm in (("helmet", "Casque porté"), ("vest", "Gilet porté")):
        m, th, ts = c[a]["test_at_t_opt"], c[a]["thresholds_from_val"], c[a]["test_three_state"]
        rows.append([nm, f"{f(th['t_low'], 2)} / {f(th['t_opt'], 2)} / {f(th['t_high'], 2)}", f(m["precision"]), f(m["recall"]),
                     f(m["f1"]), f(m["recall_absent"]), f(m["roc_auc"]), f(ts["coverage"], pct=True)])
    _table(doc, rows, [2.6, 3.0, 1.7, 1.5, 1.3, 2.4, 1.3, 2.4])
    _images_row(doc, [(figs["detector"], 8.2 * scale, "Figure 2 — YOLOv8n COCO vs fine-tuné (test)"),
                      (r.plot("cnn_learning_curves.png"), 8.6 * scale, "Figure 3 — Courbes d'apprentissage du CNN")])
    _images_row(doc, [(r.plot("cnn_cm_helmet.png"), 5.3 * scale, "Figure 4 — Matrice de confusion casque"),
                      (r.plot("cnn_cm_vest.png"), 5.3 * scale, "Figure 5 — Matrice de confusion gilet"),
                      (r.plot("e2e_compliance_cm.png"), 6.3 * scale, "Figure 6 — Conformité de bout en bout")])
    _para(doc, f"**Bout en bout** ({f(e['n_gt_persons_evaluated'])} personnes test) : rappel des infractions "
               f"{f(e.get('violation_recall'), pct=True)}, précision des infractions (personnes à statut connu) "
               f"{f(e.get('violation_precision_vs_known'), pct=True)}, exactitude sur les cas tranchés "
               f"{f(e.get('accuracy_on_decided_known'), pct=True)}, taux d'indéterminés {f(e.get('indeterminate_rate_known'), pct=True)}, "
               f"personnes non détectées {f(e.get('miss_detection_rate'), pct=True)}. Sur les {fd['conf_total']} personnes "
               f"réellement conformes, {fd['conf_ok']} sont reconnues conformes et {fd['conf_false_alert']} reçoivent une "
               "fausse alerte.", 9.5)
    _page_break(doc)

    # ================================================================== PAGE 4
    _h(doc, "8. Application temps réel et tableau de conformité")
    _para(doc, "Application **Streamlit** (webcam via streamlit-webrtc en mode principal, images, vidéos, tableau de bord "
               "historique, export CSV, vidéo annotée) et application OpenCV autonome de repli. Les modèles sont chargés une "
               "seule fois et préchauffés ; le CNN n'est réévalué qu'une image sur trois par personne suivie.")
    if best_cpu:
        _para(doc, f"**Vitesse mesurée sur le PC cible** ({r.bench_cpu['cpu']}) : détection {f(best_cpu['detection_ms_median'], 0)} ms, "
                   f"classification {f(best_cpu['classification_ms_median'], 0)} ms, total {f(best_cpu['total_ms_median'], 0)} ms "
                   f"par image (médiane, moteur {best_cpu['backend']}), soit **{f(best_cpu['fps_median'], 1)} FPS**.", 9.5)
    if r.demo:
        d = r.demo
        res = d["resume"]
        _images_row(doc, [(d["frame"], 9.0 * scale, "Figure 7 — Image extraite de la vidéo annotée (pipeline réel)"),
                          (figs.get("zones"), 7.6 * scale, "Figure 8 — Personnes uniques par zone (vidéo)")])
        _para(doc, f"Vidéo de démonstration : {d['source'].strip()[:160]} — {f(res.get('frames', 0))} images traitées à "
                   f"{f(res.get('processing_fps'), 1)} FPS.", 8.5, italic=True, color=MUTED)
        p = d["persons"].head(6)
        rows = [["ID", "Zone", "Durée (s)", "Statut final", "% non conf.", "P(casque)", "P(gilet)", "EPI manquants", "Alertes"]]
        for _, row in p.iterrows():
            rows.append([str(row.track_id), str(row.zone)[:28], f(float(row.last_seen_s - row.first_seen_s), 1),
                         str(row.statut_final).replace("_", " ").lower(), f(float(row.pct_non_conforme), 1),
                         f(row.helmet_p_moy, 2), f(row.vest_p_moy, 2), str(row.epi_manquants or "—"), str(row.alertes)])
        _table(doc, rows, [0.9, 3.6, 1.6, 2.4, 1.7, 1.6, 1.5, 2.3, 1.3], size=8)
        _para(doc, f"Extrait du tableau de conformité ({len(d['persons'])} personnes uniques, {len(d['events'])} alertes "
                   "dédupliquées ; fichier complet dans livrables/).", 8.5, italic=True, color=MUTED)
        if r.meta.get("observation_demo"):
            _para(doc, f"**{r.meta['observation_demo']}**", 9)
    _h(doc, "9. Limites")
    _bullets(doc, [
        "Labels « porté » dérivés géométriquement : erreurs possibles en cas de foules ou de boîtes imprécises ; le recadrage "
        "d'une personne peut contenir l'EPI d'un voisin.",
        "Dataset SH17 issu de photos Pexels (bonnes conditions) : écart de domaine avec des caméras de surveillance (angle, "
        "flou, faible lumière) ; une validation sur site serait nécessaire.",
        "Gants annotés mais petits et souvent invisibles : **non traités** (extension future) ; U-Net (option) non implémenté.",
        f"**Fort déséquilibre** : {f(fd['share_non_conf'], pct=True)} des personnes test sont non conformes (casques et gilets "
        "rares dans SH17). La précision élevée des alertes reflète en partie ce déséquilibre ; les personnes conformes, peu "
        "représentées, sont moins bien reconnues (fausses alertes).",
    ], 9.5)
    _h(doc, "10. Conclusion et perspectives")
    _para(doc, "Le système répond à la chaîne demandée — détection, classification des EPI, alerte — avec des résultats "
               "mesurés sur un split sans fuite, un statut indéterminé explicite et une application temps réel sur CPU. "
               "Perspectives : adaptation de domaine sur des vidéos d'usine annotées, détection des gants et des chaussures, "
               "calibration des seuils par zone, quantification INT8 OpenVINO, anonymisation (floutage des visages) conforme au RGPD.", 9.5)
    _h(doc, "Bibliographie", 10.5)
    for ref in BIBLIO:
        _para(doc, ref, 8, after=0)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_docx)
    return out_docx

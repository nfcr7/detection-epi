"""Présentation de soutenance (~10 diapositives, 16:9) + script oral, à partir des résultats réels."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from .data import Results, f, findings

DARK = RGBColor(0x26, 0x2A, 0x31)
YELLOW = RGBColor(0xF2, 0xB7, 0x05)
INK = RGBColor(0x1F, 0x1F, 0x1F)
MUTED = RGBColor(0x5A, 0x59, 0x55)
CARD = RGBColor(0xF1, 0xF0, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
GREEN, RED = RGBColor(0x2E, 0x9E, 0x44), RGBColor(0xD9, 0x30, 0x25)
HEAD, BODY = "Arial", "Calibri"
W, H = Inches(13.333), Inches(7.5)


def _bg(slide, color):
    fill = slide.background.fill
    fill.solid(); fill.fore_color.rgb = color


def _text(slide, x, y, w, h, text, size=16, bold=False, color=INK, font=BODY, align=PP_ALIGN.LEFT,
          anchor=MSO_ANCHOR.TOP, name=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        parts = line.split("**")
        for k, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size, r.font.bold, r.font.name = Pt(size), bold or k % 2 == 1, font
            r.font.color.rgb = color
    return tb


def _title(slide, text, dark=False):
    _text(slide, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9), text, 32, True,
          WHITE if dark else INK, HEAD, name="Titre")


def _card(slide, x, y, w, h, color=CARD, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.08
    s.fill.solid(); s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def _badge(slide, x, y, label, d=Inches(0.55)):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    c.fill.solid(); c.fill.fore_color.rgb = YELLOW
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(16), True, HEAD
    r.font.color.rgb = DARK
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def _stat(slide, x, y, w, value, label, color=INK):
    _text(slide, x, y, w, Inches(0.9), value, 40, True, color, HEAD)
    _text(slide, x, y + Inches(0.85), w, Inches(0.7), label, 13, False, MUTED)


def _pic(slide, path, x, y, w=None, h=None):
    if path and Path(path).exists():
        return slide.shapes.add_picture(str(path), x, y, w, h)
    return None


def _bar_chart(slide, x, y, w, h, categories, series: list[tuple[str, list[float], RGBColor]], title):
    cd = CategoryChartData()
    cd.categories = categories
    for name, vals, _ in series:
        cd.add_series(name, [round(v or 0, 3) for v in vals])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, x, y, w, h, cd)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = INK
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    va = ch.value_axis
    va.maximum_scale, va.minimum_scale = 1.0, 0.0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE4, 0xE3, 0xDF)
    va.tick_labels.font.size = Pt(11); va.tick_labels.font.color.rgb = MUTED
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12); ca.tick_labels.font.color.rgb = MUTED
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 80, -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.00", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(11); dl.font.color.rgb = INK
    for s, (_, _, col) in zip(plot.series, series):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = col
    return gf


def build(r: Results, figs: dict, out: Path) -> tuple[Path, list[tuple[str, str]]]:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    blank = prs.slide_layouts[6]
    y, c, e = r.yolo, r.cnn, r.e2e
    yf, yc = y["finetuned"], y["coco_yolov8n"]
    fd = findings(r)
    bench = (r.bench_cpu or {}).get("runs", [])
    best_cpu = min(bench, key=lambda b: b["total_ms_median"]) if bench else None
    script: list[tuple[str, str]] = []

    def new(title, dark=False, notes=""):
        s = prs.slides.add_slide(blank)
        _bg(s, DARK if dark else WHITE)
        if title:
            _title(s, title, dark)
        s.notes_slide.notes_text_frame.text = notes
        script.append((title or r.meta["titre"], notes))
        if r.draft:
            _text(s, Inches(8.3), Inches(7.05), Inches(4.8), Inches(0.35), ("BROUILLON — smoke-test, non significatif" if r.smoke else "BROUILLON — démo manquante"),
                  11, True, RED, align=PP_ALIGN.RIGHT)
        return s

    # 1 ---------------------------------------------------------------- titre
    s = new(None, True, "Bonjour. Je présente le projet 11 : un système de vision par ordinateur qui vérifie automatiquement "
                        "le port du casque et du gilet de sécurité en usine, de la détection des personnes jusqu'à l'alerte.")
    _text(s, Inches(0.8), Inches(1.9), Inches(11.5), Inches(1.9), r.meta["titre"], 38, True, WHITE, HEAD)
    _text(s, Inches(0.8), Inches(4.0), Inches(11), Inches(0.6), r.meta["sous_titre"], 20, False, YELLOW)
    _text(s, Inches(0.8), Inches(5.1), Inches(11), Inches(1.2),
          [", ".join(r.meta["auteurs"]), f"{r.meta['formation']} — {r.meta['etablissement']} — {r.meta['annee']}"],
          16, False, RGBColor(0xD9, 0xD8, 0xD2))

    # 2 ---------------------------------------------------------------- contexte
    s = new("Contexte et problématique", notes=(
        "Dans les usines, une grande partie des accidents graves survient quand les EPI ne sont pas portés. Le contrôle humain "
        "est ponctuel. La difficulté n'est pas de voir un casque dans l'image, mais de savoir s'il est porté par la bonne "
        "personne, malgré les occlusions et les personnes lointaines, et de le faire en temps réel sur un simple PC portable."))
    _card(s, Inches(0.6), Inches(1.5), Inches(6.0), Inches(5.3))
    _text(s, Inches(0.95), Inches(1.8), Inches(5.4), Inches(4.8), [
        "**Contexte** : usines (phosphates, automobile, ports) où le non-port du casque, du gilet ou des gants cause des accidents.",
        "**Limite actuelle** : contrôle visuel humain, intermittent et non tracé.",
        "**Problématique** : détecter automatiquement les employés **non conformes**, en distinguant un EPI **porté** d'un EPI "
        "simplement **présent**, avec gestion des cas ambigus.",
        "**Contrainte** : temps réel sur CPU Intel (pas de GPU NVIDIA)."], 16)
    ex = sorted((r.kaggle / "examples").glob("*.jpg"))
    if ex:
        _pic(s, ex[0], Inches(7.0), Inches(1.5), w=Inches(5.7))
        _text(s, Inches(7.0), Inches(6.55), Inches(5.7), Inches(0.4), "Prédiction réelle du système sur une image test SH17",
              11, color=MUTED)

    # 3 ---------------------------------------------------------------- objectifs
    s = new("Objectifs", notes=(
        "Nos objectifs suivent la chaîne imposée par le sujet : détecter les personnes avec YOLO, classifier casque et gilet "
        "avec un CNN, puis décider et alerter. Nous avons ajouté un statut indéterminé, le suivi des personnes pour ne pas "
        "compter chaque image, des statistiques par zone et une application webcam en temps réel."))
    goals = [("1", "Détecter", "les personnes avec YOLOv8n fine-tuné"), ("2", "Classifier", "casque et gilet portés (CNN)"),
             ("3", "Décider", "conforme / non conforme / indéterminé"), ("4", "Suivre", "IDs ByteTrack, alertes dédupliquées"),
             ("5", "Analyser", "statistiques par zone, tableau de conformité"), ("6", "Déployer", "webcam temps réel, vidéo, CSV")]
    for i, (n, t, d) in enumerate(goals):
        x = Inches(0.6) + (i % 3) * Inches(4.15)
        yy = Inches(1.6) + (i // 3) * Inches(2.7)
        _card(s, x, yy, Inches(3.85), Inches(2.4))
        _badge(s, x + Inches(0.3), yy + Inches(0.3), n)
        _text(s, x + Inches(1.05), yy + Inches(0.32), Inches(2.6), Inches(0.6), t, 22, True, INK, HEAD)
        _text(s, x + Inches(0.3), yy + Inches(1.15), Inches(3.3), Inches(1.1), d, 16, False, MUTED)

    # 4 ---------------------------------------------------------------- dataset
    lab, leak, integ = r.labels, r.leakage, r.integrity
    n_persons = sum(lab[k]["persons"] for k in ("train", "val", "test"))
    gl, go = leak["leakage_group_split"], leak["leakage_official_split"]
    s = new("Dataset SH17 et labels « porté »", notes=(
        f"Nous utilisons SH17, un dataset industriel public de {integ['n_images']} images, sous licence CC BY-NC-SA. "
        "Il annote séparément personnes, têtes, casques et gilets. Nous en dérivons pour chaque personne un label casque porté "
        "quand un casque recouvre sa tête, et inconnu quand la tête est invisible. Pour éviter les fuites, les images "
        f"quasi identiques sont regroupées par hachage perceptuel : le split officiel en mélangeait {go['n_groups_spanning_splits']} "
        f"groupes entre train et validation ; notre split groupé en a {gl['n_groups_spanning_splits']}."))
    _stat(s, Inches(0.6), Inches(1.6), Inches(3.0), f(integ["n_images"]), "images industrielles (Pexels)")
    _stat(s, Inches(3.8), Inches(1.6), Inches(3.0), f(n_persons), "personnes étiquetées (≥ 48 px)")
    _stat(s, Inches(7.0), Inches(1.6), Inches(3.0), f(gl["n_groups_spanning_splits"]), "groupe de quasi-doublons à cheval\nsur deux splits (split groupé)", GREEN)
    _stat(s, Inches(10.2), Inches(1.6), Inches(2.6), f(go["n_groups_spanning_splits"]), "dans le split officiel\n(fuite évitée)", RED)
    _card(s, Inches(0.6), Inches(3.75), Inches(12.1), Inches(3.2))
    _text(s, Inches(0.95), Inches(3.95), Inches(5.6), Inches(2.9), [
        "**Casque porté** : casque recouvrant la tête de cette personne",
        "**Tête invisible** ⇒ label inconnu, ignoré par la perte",
        "**Gilet porté** : ≥ 60 % du gilet dans la personne",
        "Licence CC BY-NC-SA 4.0, usage académique"], 16)
    _pic(s, r.plot("label_examples.png"), Inches(6.9), Inches(3.9), h=Inches(2.95))

    # 5 ---------------------------------------------------------------- architecture
    s = new("Architecture globale", notes=(
        "Le pipeline : YOLO détecte et suit les personnes ; chaque personne est recadrée et envoyée au CNN, qui renvoie la "
        "probabilité de casque porté et de gilet porté. L'association est donc directe, sans heuristique. Les règles par zone "
        "décident du statut avec une bande d'incertitude, puis l'application annote, alerte et calcule les statistiques. "
        "Le même code est utilisé à l'entraînement sur Kaggle et à l'inférence locale."))
    _pic(s, figs["architecture"], Inches(0.6), Inches(1.5), w=Inches(12.1))
    for i, (t, d) in enumerate([("Association par construction", "1 recadrage = 1 personne = 1 prédiction"),
                                ("Trois états", "seuils calibrés + visibilité ⇒ indéterminé"),
                                ("Temps réel", "suivi, lissage, 1 alerte par personne")]):
        x = Inches(0.6) + i * Inches(4.15)
        _card(s, x, Inches(4.9), Inches(3.85), Inches(1.9))
        _text(s, x + Inches(0.3), Inches(5.1), Inches(3.3), Inches(0.5), t, 18, True, INK, HEAD)
        _text(s, x + Inches(0.3), Inches(5.7), Inches(3.3), Inches(1.0), d, 15, False, MUTED)

    # 6 ---------------------------------------------------------------- YOLO
    s = new("Détection des personnes : YOLOv8n", notes=(
        f"Nous avons fine-tuné YOLOv8n sur la classe personne de SH17. Sur le test, l'AP50 vaut {f(yc['AP50'])} pour le "
        f"modèle COCO d'origine et {f(yf['AP50'])} après fine-tuning, avec un IoU moyen de {f(yf['mean_iou_matched'])} "
        f"pour les détections appariées : {fd['yolo_txt']}. La comparaison utilise exactement la même procédure "
        "d'évaluation pour les deux modèles."))
    cats = ["AP50", "AP50-95", "Précision", "Rappel", "IoU moyen"]
    keys = ["AP50", "AP50_95", "precision", "recall", "mean_iou_matched"]
    _bar_chart(s, Inches(0.6), Inches(1.4), Inches(7.4), Inches(5.6), cats,
               [("YOLOv8n COCO", [yc.get(k) for k in keys], ORANGE),
                ("YOLOv8n fine-tuné SH17", [yf.get(k) for k in keys], BLUE)], "Split test — classe personne")
    _card(s, Inches(8.4), Inches(1.5), Inches(4.3), Inches(5.4))
    _stat(s, Inches(8.75), Inches(1.8), Inches(3.8), f(yf["AP50"]), "AP50 après fine-tuning", BLUE)
    _text(s, Inches(8.75), Inches(3.6), Inches(3.7), Inches(3.2), [
        f"Entrée {r.run_cfg['yolo_imgsz']} px, {len(r.yolo_hist) if r.yolo_hist is not None else 'n.d.'} époques",
        "Suivi ByteTrack (IDs temporaires)",
        f"Rappel {f(yf['recall'])} à conf. {yf['at_conf']}",
        f"Écart d'AP50 vs COCO : {'+' if fd['d_ap50'] >= 0 else ''}{f(fd['d_ap50'])}"], 15)

    # 7 ---------------------------------------------------------------- CNN
    s = new("Classification casque / gilet : MobileNetV3-Small", notes=(
        f"Le CNN MobileNetV3-Small classe chaque personne. Sur le test, le F1 vaut {f(c['helmet']['test_at_t_opt']['f1'])} pour le "
        f"casque et {f(c['vest']['test_at_t_opt']['f1'])} pour le gilet, avec une AUC de {f(c['helmet']['test_at_t_opt']['roc_auc'])} "
        f"et {f(c['vest']['test_at_t_opt']['roc_auc'])}. Les seuils sont choisis sur la validation ; entre seuil bas et seuil haut, "
        "le système répond indéterminé plutôt que de produire une fausse alerte."
        + (" Sur ce run, la précision visée n'a pas été atteinte : les deux seuils sont confondus et l'indéterminé ne vient que "
           "des règles de visibilité." if fd["band_empty"] else "")))
    mk = [("precision", "Précision"), ("recall", "Rappel"), ("f1", "F1"), ("recall_absent", "Rappel absent"), ("roc_auc", "AUC")]
    _bar_chart(s, Inches(0.6), Inches(1.4), Inches(6.9), Inches(5.6), [l for _, l in mk],
               [("Casque", [c["helmet"]["test_at_t_opt"].get(k) for k, _ in mk], BLUE),
                ("Gilet", [c["vest"]["test_at_t_opt"].get(k) for k, _ in mk], ORANGE)], "Split test — seuil t_opt")
    _pic(s, r.plot("cnn_cm_helmet.png"), Inches(7.8), Inches(1.5), w=Inches(2.55))
    _pic(s, r.plot("cnn_cm_vest.png"), Inches(10.2), Inches(1.5), w=Inches(2.55))
    _pic(s, r.plot("cnn_learning_curves.png"), Inches(7.8), Inches(4.2), w=Inches(4.95))

    # 8 ---------------------------------------------------------------- bout en bout
    s = new("Résultats de bout en bout", notes=(
        f"De bout en bout, sur {e['n_gt_persons_evaluated']} personnes du test, le système retrouve "
        f"{f(e.get('violation_recall'), pct=True)} des infractions, avec une précision de {f(e.get('violation_precision_vs_known'), pct=True)} "
        f"sur les personnes dont le statut est connu. Attention : {f(fd['share_non_conf'], pct=True)} des personnes du test "
        "sont non conformes, donc cette précision est en partie portée par le déséquilibre. Le point faible est la "
        f"reconnaissance des personnes conformes : {fd['conf_ok']} sur {fd['conf_total']} seulement."))
    _pic(s, r.plot("e2e_compliance_cm.png"), Inches(0.6), Inches(1.5), w=Inches(7.0))
    _stat(s, Inches(8.0), Inches(1.6), Inches(4.6), f(e.get("violation_recall"), pct=True), "des infractions détectées (rappel)", RED)
    _stat(s, Inches(8.0), Inches(3.3), Inches(4.6), f(e.get("violation_precision_vs_known"), pct=True), "précision des alertes (statut connu)")
    _stat(s, Inches(8.0), Inches(5.0), Inches(4.6), f"{fd['conf_ok']} / {fd['conf_total']}", "personnes conformes reconnues\n(classe rare : point faible)", MUTED)

    # 9 ---------------------------------------------------------------- application
    fps_txt = f(best_cpu["fps_median"], 1) if best_cpu else "n.d."
    s = new("Application : détection webcam en temps réel", notes=(
        f"L'application Streamlit fonctionne en direct sur la webcam : boîtes vertes, rouges ou jaunes, identifiants, EPI "
        f"manquants, FPS, alertes horodatées et statistiques par zone. Sur le PC portable cible, nous mesurons {fps_txt} images "
        "par seconde. Elle traite aussi images et vidéos, exporte le tableau de conformité en CSV et la vidéo annotée." + (" " + r.meta["observation_demo"] if r.meta.get("observation_demo") else "")))
    frame = r.demo["frame"] if r.demo else None
    _pic(s, frame, Inches(0.6), Inches(1.4), w=Inches(7.4))
    _card(s, Inches(8.4), Inches(1.5), Inches(4.3), Inches(5.4))
    _stat(s, Inches(8.75), Inches(1.75), Inches(3.8), fps_txt, "FPS mesurés sur " + ((__import__("re").search(r"i[3579]-\w+", r.bench_cpu["cpu"]) or [r.bench_cpu["cpu"][:20]])[0] if r.bench_cpu else "CPU") + " (sans GPU NVIDIA)", BLUE)
    _text(s, Inches(8.75), Inches(3.55), Inches(3.7), Inches(3.3), [
        "Webcam (streamlit-webrtc), image, vidéo", "Vert / rouge / jaune + EPI manquants",
        "IDs, alertes dédupliquées, zones", "Export CSV et vidéo annotée"], 15)

    # 10 --------------------------------------------------------------- conclusion
    s = new("Conclusion et perspectives", True, notes=(
        "En conclusion, la chaîne détection, classification et alerte est complète, évaluée sans fuite et utilisable en temps "
        "réel sur CPU. Ses limites principales sont l'écart entre photos et caméras d'usine, le fort déséquilibre du dataset, "
        "qui pénalise la reconnaissance des personnes conformes, et l'absence des gants. Les "
        "perspectives sont l'adaptation à de vraies vidéos d'usine, l'ajout des gants et l'anonymisation des visages. Merci."))
    _card(s, Inches(0.6), Inches(1.6), Inches(5.9), Inches(5.2), RGBColor(0x33, 0x38, 0x41))
    _card(s, Inches(6.8), Inches(1.6), Inches(5.9), Inches(5.2), RGBColor(0x33, 0x38, 0x41))
    _text(s, Inches(0.95), Inches(1.85), Inches(5.3), Inches(0.6), "Bilan", 22, True, YELLOW, HEAD)
    _text(s, Inches(0.95), Inches(2.6), Inches(5.3), Inches(4.0), [
        "Chaîne YOLO → CNN → alerte complète", "Labels « porté » vérifiables, split sans fuite",
        "Statut indéterminé explicite", f"Temps réel sur CPU ({fps_txt} FPS)"], 17, color=WHITE)
    _text(s, Inches(7.15), Inches(1.85), Inches(5.3), Inches(0.6), "Limites et perspectives", 22, True, YELLOW, HEAD)
    _text(s, Inches(7.15), Inches(2.6), Inches(5.3), Inches(4.0), [
        "Photos Pexels ≠ caméras d'usine : adaptation de domaine", "Gants non traités : extension future",
        f"Déséquilibre : {f(fd['share_non_conf'], pct=True)} de non-conformes", "Floutage des visages (RGPD), INT8 OpenVINO"], 17, color=WHITE)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out, script


def write_script(script: list[tuple[str, str]], path: Path) -> Path:
    lines = ["# Script oral de la soutenance", "", "Durée visée : 12 à 15 minutes (≈ 1 min 15 par diapositive).", ""]
    for i, (t, n) in enumerate(script, 1):
        lines += [f"## Diapositive {i} — {t}", "", n, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

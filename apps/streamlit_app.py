"""Application Streamlit — Surveillance de la conformité EPI (Projet 11).

Lancement : streamlit run apps/streamlit_app.py
Modes : webcam temps réel (principal), image(s), vidéo, tableau de bord (historique réel), modèles.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe import history  # noqa: E402
from ppe.config import load_config  # noqa: E402
from ppe.constants import (ATTRIBUTE_LABELS_FR, STATUS_COMPLIANT, STATUS_INDETERMINATE,  # noqa: E402
                           STATUS_LABELS_FR, STATUS_NON_COMPLIANT)
from ppe.events import zone_statistics  # noqa: E402
from ppe.pipeline import PPEPipeline  # noqa: E402
from ppe.video import VideoWriter, process_video  # noqa: E402

OUT = ROOT / "outputs"
STATUS_COLORS_HEX = {STATUS_COMPLIANT: "#2e9e44", STATUS_NON_COMPLIANT: "#d93025", STATUS_INDETERMINATE: "#f2b705"}

st.set_page_config(page_title="EPI Monitor — Projet 11", page_icon="🦺", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem}
.kpi{border-radius:10px;padding:10px 14px;border:1px solid rgba(128,128,128,.25)}
.kpi .v{font-size:1.6rem;font-weight:700}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;color:#fff;font-weight:600;font-size:.8rem}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- ressources (chargées une fois)
@st.cache_resource(show_spinner="Chargement des modèles…")
def get_pipeline(backend: str, kind: str) -> PPEPipeline:
    """Une instance pour image/vidéo et une pour la webcam (états de session indépendants)."""
    return PPEPipeline(load_config(overrides={"models": {"backend": backend}}))


def kpis(persons: pd.DataFrame, events: pd.DataFrame | None = None, fps: float | None = None, per_row: int = 4) -> None:
    n = len(persons) if persons is not None else 0
    c = int((persons.statut_final == STATUS_COMPLIANT).sum()) if n else 0
    nc = int((persons.statut_final == STATUS_NON_COMPLIANT).sum()) if n else 0
    ind = int((persons.statut_final == STATUS_INDETERMINATE).sum()) if n else 0
    rate = f"{100 * c / (c + nc):.0f} %" if (c + nc) else "—"
    vals = [("Personnes", n), ("Conformes", c), ("Non conformes", nc), ("Indéterminées", ind), ("Taux conformité", rate)]
    if events is not None:
        vals.append(("Alertes", len(events)))
    if fps is not None:
        vals.append(("FPS", f"{fps:.1f}"))
    cols = []
    for i in range(0, len(vals), per_row):
        cols += st.columns(per_row)
    for col, (k, v) in zip(cols, vals):
        col.markdown(f"<div class='kpi'><div>{k}</div><div class='v'>{v}</div></div>", unsafe_allow_html=True)


def fr_status(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    df = df.copy()
    for c in ("statut_final", "status"):
        if c in df:
            df[c] = df[c].map(lambda s: STATUS_LABELS_FR.get(s, s))
    return df


def csv_button(df: pd.DataFrame, label: str, name: str, key: str) -> None:
    st.download_button(label, (df if df is not None else pd.DataFrame()).to_csv(index=False).encode("utf-8-sig"),
                       file_name=name, mime="text/csv", key=key, disabled=df is None or df.empty)


def persons_from_result(res, image_name: str) -> pd.DataFrame:
    rows = []
    for p in res.persons:
        rows.append({"image": image_name, "personne": p.track_id, "zone": p.zone, "statut": STATUS_LABELS_FR[p.status],
                     "epi_manquants": ", ".join(ATTRIBUTE_LABELS_FR.get(m, m) for m in p.missing),
                     "epi_incertains": ", ".join(ATTRIBUTE_LABELS_FR.get(m, m) for m in p.uncertain),
                     "p_casque": None if p.probs.get("helmet") is None else round(p.probs["helmet"], 3),
                     "p_gilet": None if p.probs.get("vest") is None else round(p.probs["vest"], 3),
                     "conf_detection": round(p.det_conf, 3), "raisons": "; ".join(p.reasons)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- barre latérale
cfg = load_config()
st.sidebar.title("🦺 EPI Monitor")
st.sidebar.caption("Projet 11 — YOLO (personnes) → CNN (casque/gilet) → conformité → alertes")
backend = st.sidebar.radio("Moteur d'inférence", ["auto", "pytorch", "openvino"], horizontal=True,
                           help="auto = OpenVINO (iGPU Intel Iris Xe) si le modèle a été exporté (scripts/export_openvino.py), sinon PyTorch CPU.")
try:
    pipe = get_pipeline(backend, "batch")
except Exception as e:  # erreurs de chargement visibles et explicites
    st.error(f"Impossible de charger le pipeline : {e}")
    st.stop()

summary = pipe.status_summary()
if pipe.models_ready:
    st.sidebar.success("Modèles entraînés chargés (mode réel)")
else:
    st.sidebar.warning("**Mode partiel** : modèles entraînés absents. Importer `ppe_artifacts.zip` "
                       "(`python scripts/import_artifacts.py …`). Sans CNN, toutes les personnes sont *indéterminées* ; "
                       "aucun résultat n'est simulé.")
with st.sidebar.expander("Modèles chargés", expanded=False):
    st.json(summary)

zone_names = pipe.zones.names
zone = st.sidebar.selectbox("Zone industrielle", zone_names, help="Zone affectée à la source (caméra, vidéo, image).")
z = pipe.zones.get(zone)
st.sidebar.markdown("EPI requis : " + ", ".join(f"**{ATTRIBUTE_LABELS_FR.get(r, r)}**" for r in z.required))
if z.description:
    st.sidebar.caption(z.description)

with st.sidebar.expander("Seuils de décision (avancé)"):
    st.caption(f"Origine actuelle : {pipe.threshold_origin}. Bande [bas, haut] = zone d'incertitude → statut indéterminé.")
    t_low, t_high = {}, {}
    for a in pipe.attributes:
        lo, hi = st.slider(f"{ATTRIBUTE_LABELS_FR[a]} : seuils bas / haut", 0.0, 1.0,
                           (float(pipe.t_low[a]), float(pipe.t_high[a])), 0.01, key=f"th_{a}")
        t_low[a], t_high[a] = lo, hi
    det_conf = st.slider("Confiance minimale de détection", 0.1, 0.9, float(pipe.cfg["detector"]["conf"]), 0.05)
    if st.button("Appliquer les seuils"):
        for p in (pipe, get_pipeline(backend, "live")):
            p.set_thresholds(t_low, t_high)
            p.detector.conf = det_conf
        st.success("Seuils appliqués.")

st.title("Surveillance de la conformité EPI en usine")
tab_live, tab_img, tab_vid, tab_dash, tab_models = st.tabs(
    ["📹 Webcam temps réel", "🖼️ Images", "🎞️ Vidéo", "📊 Tableau de bord", "ℹ️ Modèles & résultats"])


# ----------------------------------------------------------------------------- 1. WEBCAM
class LiveState:
    """État partagé entre le thread vidéo (WebRTC) et l'interface."""

    def __init__(self, pipeline: PPEPipeline, zone: str):
        self.pipeline = pipeline
        self.lock = threading.Lock()
        self.zone = zone
        self.session_id = history.new_session_id("webcam")
        self.fps = 0.0
        self.last_t = None
        self.writer: VideoWriter | None = None
        self.record_path: Path | None = None
        self.n_events_saved = 0
        self.error: str | None = None
        pipeline.start_session("webcam", zone, tracking=True)

    def process(self, img: np.ndarray) -> np.ndarray:
        now = time.perf_counter()
        if self.last_t is not None:
            inst = 1.0 / max(now - self.last_t, 1e-6)
            self.fps = inst if self.fps == 0 else 0.85 * self.fps + 0.15 * inst
        self.last_t = now
        try:
            res = self.pipeline.process_frame(img, fps=self.fps)
            out = res.annotated
            if res.new_events:
                ev = self.pipeline.session.events.events_df().iloc[self.n_events_saved:]
                history.append(ev, "events", self.session_id)
                self.n_events_saved += len(ev)
        except Exception as e:  # on n'interrompt pas le flux : l'erreur est affichée dans l'interface
            self.error = str(e)
            out = img
        with self.lock:
            if self.writer is not None:
                if out.shape[1] % 2 or out.shape[0] % 2:
                    out = out[: out.shape[0] // 2 * 2, : out.shape[1] // 2 * 2]
                self.writer.write(out)
        return out

    def start_recording(self) -> Path:
        with self.lock:
            if self.writer is None:
                self.record_path = OUT / "recordings" / f"webcam_{dt.datetime.now():%Y%m%d_%H%M%S}.mp4"
                self.writer = VideoWriter(self.record_path, max(5.0, min(self.fps or 10.0, 30.0)), (640, 480))
        return self.record_path

    def stop_recording(self) -> Path | None:
        with self.lock:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        return self.record_path

    def tables(self):
        with self.pipeline.lock:
            ev = self.pipeline.session.events
            return ev.persons_df(self.pipeline.cfg["events"]["min_track_frames"]), ev.events_df()


with tab_live:
    st.subheader("Détection en temps réel depuis la webcam")
    try:
        import os
        if os.environ.get("PPE_DISABLE_WEBRTC") == "1":  # tests automatisés (AppTest n'a pas de runtime WebRTC)
            raise RuntimeError("composant WebRTC désactivé (PPE_DISABLE_WEBRTC=1)")
        from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
        webrtc_ok = True
    except Exception as e:
        webrtc_ok = False
        st.error(f"streamlit-webrtc indisponible ({e}). Utiliser l'application de repli : "
                 "`python apps/webcam_opencv.py`.")
    if webrtc_ok:
        live_pipe = get_pipeline(backend, "live")
        if "live_state" not in st.session_state or st.session_state.get("live_zone") != zone:
            st.session_state.live_state = LiveState(live_pipe, zone)
            st.session_state.live_zone = zone
        state: LiveState = st.session_state.live_state

        class Processor(VideoProcessorBase):
            def recv(self, frame):
                import av
                img = frame.to_ndarray(format="bgr24")
                return av.VideoFrame.from_ndarray(state.process(img), format="bgr24")

        c1, c2 = st.columns([3, 2])
        with c1:
            st.caption("Cliquer sur **START** pour démarrer la caméra et **STOP** pour l'arrêter. "
                       "Vert = conforme, rouge = non conforme, jaune = indéterminé.")
            ctx = webrtc_streamer(
                key="ppe-live", mode=WebRtcMode.SENDRECV, video_processor_factory=Processor,
                media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
                async_processing=True, rtc_configuration={"iceServers": []},
                translations={"start": "DÉMARRER", "stop": "ARRÊTER", "select_device": "Choisir la caméra"})
            r1, r2, r3 = st.columns(3)
            if r1.button("⏺️ Enregistrer", disabled=state.writer is not None):
                p = state.start_recording()
                st.toast(f"Enregistrement : {p.name}")
            if r2.button("⏹️ Arrêter l'enregistrement", disabled=state.writer is None):
                state.stop_recording()
            if r3.button("🔄 Nouvelle session"):
                state.stop_recording()
                st.session_state.live_state = LiveState(live_pipe, zone)
                st.rerun()
            if state.record_path and state.record_path.exists() and state.writer is None:
                st.download_button("⬇️ Télécharger la vidéo annotée", state.record_path.read_bytes(),
                                   file_name=state.record_path.name, mime="video/mp4")
            st.caption("En cas d'incompatibilité navigateur/caméra : `python apps/webcam_opencv.py` (repli OpenCV).")

        with c2:
            @st.fragment(run_every=1.0)
            def live_panel():
                persons, events = state.tables()
                kpis(persons, events, state.fps, per_row=4)
                if state.error:
                    st.error(f"Erreur de traitement : {state.error}")
                st.markdown("**Alertes horodatées (dédupliquées par personne)**")
                st.dataframe(fr_status(events.iloc[::-1]).head(30), use_container_width=True, height=220,
                             hide_index=True)
                st.markdown("**Statistiques par zone (personnes uniques suivies)**")
                st.dataframe(zone_statistics(persons, events), use_container_width=True, hide_index=True)
                history.replace_session(persons, "persons", state.session_id)

            live_panel()
        st.markdown("**Tableau de conformité de la session (une ligne par personne suivie)**")
        persons, events = state.tables()
        st.dataframe(fr_status(persons), use_container_width=True, hide_index=True)
        b1, b2 = st.columns(2)
        with b1:
            csv_button(persons, "⬇️ Tableau de conformité (CSV)", f"conformite_{state.session_id}.csv", "live_p")
        with b2:
            csv_button(events, "⬇️ Alertes (CSV)", f"alertes_{state.session_id}.csv", "live_e")


# ----------------------------------------------------------------------------- 2. IMAGES
with tab_img:
    st.subheader("Analyse d'images")
    files = st.file_uploader("Importer une ou plusieurs images", type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True)
    if files:
        sid = history.new_session_id("images")
        all_rows, all_events = [], []
        for f in files:
            data = np.frombuffer(f.getvalue(), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                st.error(f"{f.name} : image illisible ou format non supporté.")
                continue
            try:
                res = pipe.process_image(img, zone, source=f.name)
            except Exception as e:
                st.error(f"{f.name} : erreur d'inférence ({e}).")
                continue
            st.markdown(f"##### {f.name}")
            a, b = st.columns(2)
            a.image(img[..., ::-1], caption="Avant", use_container_width=True)
            b.image(res.annotated[..., ::-1], caption="Après (détections)", use_container_width=True)
            df = persons_from_result(res, f.name)
            if df.empty:
                st.info("Aucune personne détectée.")
            else:
                st.dataframe(df, use_container_width=True, hide_index=True)
            all_rows.append(df)
            ev = pipe.session.events.events_df()
            ev["image"] = f.name
            all_events.append(ev)
            ok, buf = cv2.imencode(".jpg", res.annotated)
            st.download_button("⬇️ Image annotée", buf.tobytes(), file_name=f"annote_{Path(f.name).stem}.jpg",
                               mime="image/jpeg", key=f"dl_{f.name}")
        table = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
        events = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
        if not table.empty:
            st.markdown("**Tableau de conformité (toutes les images)**")
            st.dataframe(table, use_container_width=True, hide_index=True)
            csv_button(table, "⬇️ Exporter le tableau (CSV)", f"conformite_images_{sid}.csv", "img_csv")
            key = f"saved_{'|'.join(sorted(f.name for f in files))}"
            if not st.session_state.get(key):
                persons_hist = table.rename(columns={"personne": "track_id"}).assign(
                    source=table.image, statut_final=table.statut.map({v: k for k, v in STATUS_LABELS_FR.items()}),
                    frames=1)
                history.append(persons_hist[["track_id", "source", "zone", "statut_final", "epi_manquants", "frames"]],
                               "persons", sid)
                history.append(events, "events", sid)
                st.session_state[key] = True


# ----------------------------------------------------------------------------- 3. VIDÉO
with tab_vid:
    st.subheader("Analyse d'une vidéo")
    up = st.file_uploader("Importer une vidéo", type=["mp4", "avi", "mov", "mkv"])
    c1, c2 = st.columns(2)
    max_frames = c1.number_input("Nombre maximal d'images à traiter (0 = toute la vidéo)", 0, 100000, 0, 50)
    max_width = c2.selectbox("Largeur de traitement", [640, 960, 1280], index=1,
                             help="Réduire la largeur accélère le traitement CPU.")
    if up is not None and st.button("▶️ Analyser la vidéo", type="primary"):
        (OUT / "uploads").mkdir(parents=True, exist_ok=True)
        src = OUT / "uploads" / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{Path(up.name).name}"
        src.write_bytes(up.getvalue())
        out_path = OUT / "videos" / f"annote_{src.stem}.mp4"
        bar = st.progress(0.0, text="Traitement…")
        t0 = time.time()

        def prog(i, n):
            if n:
                el = time.time() - t0
                bar.progress(min(i / n, 1.0), text=f"Image {i}/{n} — ETA {el / i * (n - i):.0f} s")
        try:
            r = process_video(pipe, src, out_path, zone, source_name=up.name, max_frames=max_frames or None,
                              max_width=max_width, progress=prog)
        except Exception as e:
            st.error(f"Erreur pendant le traitement de la vidéo : {e}")
        else:
            sid = history.new_session_id("video")
            history.append(r["events"], "events", sid)
            history.append(r["persons"], "persons", sid)
            st.session_state.video_result = r
    r = st.session_state.get("video_result")
    if r:
        st.success(f"{r['frames']} images traitées à {r['processing_fps']:.1f} FPS "
                   f"(détection {r['mean_detection_ms']:.0f} ms, classification {r['mean_classification_ms']:.0f} ms "
                   f"par image en moyenne). Encodage : {r['writer_backend']}.")
        out_path = Path(r["output"])
        a, b = st.columns([3, 2])
        with a:
            if out_path.exists():
                st.video(str(out_path))
                st.download_button("⬇️ Télécharger la vidéo annotée", out_path.read_bytes(), file_name=out_path.name,
                                   mime="video/mp4")
        with b:
            kpis(r["persons"], r["events"], per_row=3)
            st.markdown("**Statistiques par zone**")
            st.dataframe(zone_statistics(r["persons"], r["events"]), hide_index=True, use_container_width=True)
        st.markdown("**Tableau de conformité (une ligne par personne suivie)**")
        st.dataframe(fr_status(r["persons"]), hide_index=True, use_container_width=True)
        st.markdown("**Alertes**")
        st.dataframe(fr_status(r["events"]), hide_index=True, use_container_width=True)
        x, y = st.columns(2)
        with x:
            csv_button(r["persons"], "⬇️ Tableau de conformité (CSV)", f"conformite_{out_path.stem}.csv", "vid_p")
        with y:
            csv_button(r["events"], "⬇️ Alertes (CSV)", f"alertes_{out_path.stem}.csv", "vid_e")


# ----------------------------------------------------------------------------- 4. TABLEAU DE BORD
with tab_dash:
    st.subheader("Historique des événements (données réelles du pipeline)")
    ev, pe = history.load("events"), history.load("persons")
    if ev.empty and pe.empty:
        st.info("Aucun historique pour l'instant : analyser une image, une vidéo ou lancer la webcam.")
    else:
        f1, f2 = st.columns(2)
        zones_sel = f1.multiselect("Zones", sorted(set(pe.get("zone", pd.Series(dtype=str)).dropna())
                                                  | set(ev.get("zone", pd.Series(dtype=str)).dropna())))
        sources = f2.multiselect("Sources", sorted(set(pe.get("source", pd.Series(dtype=str)).dropna().astype(str))))
        if zones_sel:
            ev = ev[ev.zone.isin(zones_sel)] if not ev.empty else ev
            pe = pe[pe.zone.isin(zones_sel)] if not pe.empty else pe
        if sources:
            ev = ev[ev.source.astype(str).isin(sources)] if not ev.empty else ev
            pe = pe[pe.source.astype(str).isin(sources)] if not pe.empty else pe
        kpis(pe, ev, per_row=6)
        stats = zone_statistics(pe, ev) if not pe.empty else pd.DataFrame()
        g1, g2 = st.columns(2)
        if not stats.empty:
            long = stats.melt(id_vars="zone", value_vars=["conformes", "non_conformes", "indetermines"],
                              var_name="statut", value_name="nombre")
            g1.plotly_chart(px.bar(long, x="zone", y="nombre", color="statut", barmode="stack",
                                   color_discrete_map={"conformes": STATUS_COLORS_HEX[STATUS_COMPLIANT],
                                                       "non_conformes": STATUS_COLORS_HEX[STATUS_NON_COMPLIANT],
                                                       "indetermines": STATUS_COLORS_HEX[STATUS_INDETERMINATE]},
                                   title="Personnes par zone et statut"), use_container_width=True)
        if not ev.empty:
            miss = ev.missing.fillna("").str.split("+").explode().map(lambda m: ATTRIBUTE_LABELS_FR.get(m, m))
            g2.plotly_chart(px.histogram(miss[miss != ""], title="EPI manquants (alertes)"), use_container_width=True)
            ev_t = ev.copy()
            ev_t["timestamp"] = pd.to_datetime(ev_t.timestamp, errors="coerce")
            st.plotly_chart(px.histogram(ev_t, x="timestamp", color="zone", nbins=40, title="Chronologie des alertes"),
                            use_container_width=True)
        st.markdown("**Statistiques par zone**")
        st.dataframe(stats, hide_index=True, use_container_width=True)
        st.markdown("**Historique des alertes**")
        st.dataframe(fr_status(ev), hide_index=True, use_container_width=True)
        st.markdown("**Historique du tableau de conformité**")
        st.dataframe(fr_status(pe), hide_index=True, use_container_width=True)
        a, b, c = st.columns(3)
        with a:
            csv_button(ev, "⬇️ Alertes (CSV)", "historique_alertes.csv", "h_e")
        with b:
            csv_button(pe, "⬇️ Conformité (CSV)", "historique_conformite.csv", "h_p")
        with c:
            if st.checkbox("Confirmer l'effacement") and st.button("🗑️ Effacer l'historique"):
                history.clear()
                st.rerun()


# ----------------------------------------------------------------------------- 5. MODÈLES
with tab_models:
    st.subheader("Modèles et résultats d'entraînement")
    st.json(summary)
    res_dir = ROOT / "results" / "kaggle"
    if not res_dir.exists():
        st.info("Aucun résultat d'entraînement importé. Exécuter le notebook Kaggle puis "
                "`python scripts/import_artifacts.py ppe_artifacts.zip`.")
    else:
        imported = ROOT / "models" / "IMPORTED.json"
        if imported.exists():
            info = json.loads(imported.read_text(encoding="utf-8"))
            if info.get("smoke_test"):
                st.error("Les modèles importés proviennent d'un SMOKE TEST : résultats non significatifs.")
            st.caption(f"Importé le {info['imported_at']} depuis {Path(info['source_zip']).name}")
        for name in ("yolo_metrics.json", "cnn_metrics.json", "compliance_e2e.json", "split_leakage_report.json"):
            p = res_dir / "metrics" / name
            if p.exists():
                with st.expander(name):
                    st.json(json.loads(p.read_text(encoding="utf-8")))
        plots = sorted((res_dir / "plots").glob("*.png"))
        for i in range(0, len(plots), 2):
            cols = st.columns(2)
            for col, p in zip(cols, plots[i:i + 2]):
                col.image(str(p), caption=p.name, use_container_width=True)

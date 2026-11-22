"""Application webcam autonome OpenCV (repli si le streaming navigateur est indisponible).

Usage : python apps/webcam_opencv.py [--camera 0] [--zone "Batiment A - Production"] [--backend openvino]
Touches : q = quitter | r = démarrer/arrêter l'enregistrement | z = zone suivante | s = capture d'écran
À la fermeture : tableau de conformité, alertes et statistiques par zone exportés en CSV dans outputs/webcam/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe import history  # noqa: E402
from ppe.config import load_config  # noqa: E402
from ppe.events import zone_statistics  # noqa: E402
from ppe.pipeline import PPEPipeline  # noqa: E402
from ppe.video import VideoWriter  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="index de caméra ou chemin/URL de flux")
    ap.add_argument("--zone", default=None)
    ap.add_argument("--backend", choices=["auto", "pytorch", "openvino"], default="auto")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--max-seconds", type=float, default=None, help="arrêt automatique (tests)")
    ap.add_argument("--no-window", action="store_true", help="sans affichage (tests / serveur)")
    a = ap.parse_args(argv)

    pipe = PPEPipeline(load_config(overrides={"models": {"backend": a.backend}}))
    print("Modèles :", pipe.status_summary())
    zones = pipe.zones.names
    zone = a.zone or zones[0]
    cam = int(a.camera) if a.camera.isdigit() else a.camera
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW) if isinstance(cam, int) and sys.platform == "win32" else cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        print(f"Caméra {a.camera} inaccessible (autorisations Windows > Confidentialité > Caméra ?)")
        return 1
    out_dir = ROOT / "outputs" / "webcam" / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = history.new_session_id("webcam-opencv")
    pipe.start_session("webcam", zone, tracking=True)
    writer, fps, last, t0, n_saved = None, 0.0, None, time.time(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lecture caméra impossible")
                break
            now = time.perf_counter()
            if last is not None:
                inst = 1 / max(now - last, 1e-6)
                fps = inst if fps == 0 else 0.85 * fps + 0.15 * inst
            last = now
            res = pipe.process_frame(frame, fps=fps)
            out = res.annotated
            if writer is not None:
                cv2.circle(out, (out.shape[1] - 20, 20), 8, (0, 0, 255), -1)
                writer.write(out)
            for ev in res.new_events:
                print(f"[ALERTE] {ev.timestamp} zone={ev.zone} ID={ev.track_id} manque={ev.missing}")
            if res.new_events:
                evdf = pipe.session.events.events_df().iloc[n_saved:]
                history.append(evdf, "events", sid)
                n_saved += len(evdf)
            if not a.no_window:
                cv2.imshow("EPI Monitor - q:quitter r:enregistrer z:zone s:capture", out)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("r"):
                    if writer is None:
                        writer = VideoWriter(out_dir / "enregistrement.mp4", max(5.0, min(fps or 10, 30)),
                                             (out.shape[1], out.shape[0]))
                        print("Enregistrement démarré")
                    else:
                        writer.close(); writer = None
                        print("Enregistrement arrêté")
                if k == ord("z"):
                    zone = zones[(zones.index(zone) + 1) % len(zones)]
                    pipe.session.zone = zone
                    print("Zone :", zone)
                if k == ord("s"):
                    cv2.imwrite(str(out_dir / f"capture_{int(time.time())}.jpg"), out)
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.close()
        cv2.destroyAllWindows()
        ev = pipe.session.events
        persons, events = ev.persons_df(pipe.cfg["events"]["min_track_frames"]), ev.events_df()
        persons.to_csv(out_dir / "tableau_conformite.csv", index=False, encoding="utf-8-sig")
        events.to_csv(out_dir / "alertes.csv", index=False, encoding="utf-8-sig")
        zone_statistics(persons, events).to_csv(out_dir / "statistiques_zones.csv", index=False, encoding="utf-8-sig")
        history.append(persons, "persons", sid)
        print(f"Résultats exportés dans {out_dir} ({len(persons)} personnes, {len(events)} alertes, {fps:.1f} FPS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

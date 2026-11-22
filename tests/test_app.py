"""Test de l'application Streamlit (exécution réelle du script via streamlit.testing)."""
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "apps" / "streamlit_app.py"


@pytest.fixture(scope="module")
def app():
    import os

    from streamlit.testing.v1 import AppTest

    os.environ["PPE_DISABLE_WEBRTC"] = "1"  # le composant WebRTC exige un serveur réel (testé manuellement)
    at = AppTest.from_file(str(APP), default_timeout=240)
    at.run()
    return at


def test_app_renders_without_exception(app):
    assert not app.exception, [e.value for e in app.exception]
    errors = [e.value for e in app.error if "PPE_DISABLE_WEBRTC" not in e.value]
    assert not errors, errors
    labels = [t.label for t in app.tabs]
    assert labels[0].endswith("Webcam temps réel")  # fonction principale en premier
    assert any("Vidéo" in t for t in labels) and any("Images" in t for t in labels)


def test_zone_selection(app):
    sb = app.sidebar.selectbox[0]
    assert "Batiment C - Maintenance" in sb.options
    sb.select("Batiment C - Maintenance").run()
    assert not app.exception
    assert any("Casque" in m.value for m in app.sidebar.markdown)

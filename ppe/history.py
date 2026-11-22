"""Historique persistant des événements et des tableaux de conformité (fichiers CSV locaux).

Uniquement des données issues du pipeline réel ; aucun enregistrement simulé.
"""
from __future__ import annotations

import datetime as dt
import threading
import uuid
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT

_LOCK = threading.Lock()


def history_dir(base: str | Path | None = None) -> Path:
    d = Path(base) if base else PROJECT_ROOT / "outputs" / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_session_id(source: str) -> str:
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{source[:20]}-{uuid.uuid4().hex[:6]}"


def append(df: pd.DataFrame, kind: str, session_id: str, base: str | Path | None = None) -> Path:
    """kind : 'events' ou 'persons'. Ajoute les lignes avec l'identifiant de session."""
    path = history_dir(base) / f"{kind}_history.csv"
    if df is None or df.empty:
        return path
    df = df.copy()
    df.insert(0, "session_id", session_id)
    df.insert(1, "recorded_at", dt.datetime.now().isoformat(timespec="seconds"))
    with _LOCK:
        if path.exists():
            old_cols = pd.read_csv(path, nrows=0).columns.tolist()
            if old_cols != df.columns.tolist():  # schéma différent : on réécrit proprement
                full = pd.concat([pd.read_csv(path), df], ignore_index=True)
                full.to_csv(path, index=False)
                return path
        df.to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


def replace_session(df: pd.DataFrame, kind: str, session_id: str, base: str | Path | None = None) -> Path:
    """Remplace les lignes d'une session (utile pour le tableau de conformité mis à jour en direct)."""
    path = history_dir(base) / f"{kind}_history.csv"
    with _LOCK:
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if not old.empty and "session_id" in old:
            old = old[old.session_id != session_id]
        new = df.copy()
        if not new.empty:
            new.insert(0, "session_id", session_id)
            new.insert(1, "recorded_at", dt.datetime.now().isoformat(timespec="seconds"))
        full = pd.concat([old, new], ignore_index=True) if not old.empty else new
        if not full.empty:
            full.to_csv(path, index=False)
    return path


def load(kind: str, base: str | Path | None = None) -> pd.DataFrame:
    path = history_dir(base) / f"{kind}_history.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def clear(base: str | Path | None = None) -> None:
    with _LOCK:
        for kind in ("events", "persons"):
            p = history_dir(base) / f"{kind}_history.csv"
            if p.exists():
                p.unlink()

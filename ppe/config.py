"""Chargement de la configuration (YAML) et des métadonnées de modèles."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def resolve(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        with open(path, encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        _deep_update(cfg, copy.deepcopy(overrides))
    return cfg


def load_model_config(cfg: dict) -> dict | None:
    p = resolve(cfg["models"]["model_config"])
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def thresholds_from(cfg: dict, model_cfg: dict | None, attributes=("helmet", "vest")) -> tuple[dict, dict, str]:
    """Retourne (t_low, t_high, origine)."""
    comp = cfg["compliance"]
    mode = comp.get("thresholds", "auto")
    if mode == "auto" and model_cfg and "thresholds" in model_cfg:
        th = model_cfg["thresholds"]
        return ({a: float(th[a]["t_low"]) for a in attributes},
                {a: float(th[a]["t_high"]) for a in attributes}, "calibres (validation)")
    if isinstance(mode, dict):
        return ({a: float(mode[a]["t_low"]) for a in attributes},
                {a: float(mode[a]["t_high"]) for a in attributes}, "configuration")
    return ({a: float(comp["default_t_low"]) for a in attributes},
            {a: float(comp["default_t_high"]) for a in attributes}, "par defaut")

"""Traçabilité : empreinte du code partagé, versions, hachage de fichiers."""
from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent

# Fichiers déterminant l'architecture, les classes et le prétraitement : ils doivent être
# identiques entre le notebook Kaggle et l'application locale.
CRITICAL_FILES = ("constants.py", "preprocess.py", "cnn.py", "labels.py")


def code_hash(files: tuple[str, ...] = CRITICAL_FILES, pkg_dir: Path = PKG_DIR) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        p = pkg_dir / name
        h.update(name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor()}
    for mod in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python", "pandas", "scikit-learn"):
        try:
            from importlib.metadata import version
            info[mod] = version(mod)
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return info

"""Runtime path resolution for both source-tree execution and frozen PyInstaller builds."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return directory containing bundled read-only resources (config/data/assets defaults)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_data_root() -> Path:
    """Return writable root directory for config, data, assets, and logs."""
    if is_frozen():
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "NIKKE_PC_Automation"
        return Path.home() / "NIKKE_PC_Automation"
    return Path(__file__).resolve().parent.parent


def ensure_user_data_seeded() -> Path:
    """Copy default config/, data/, and assets/ into writable data_root on first frozen launch."""
    data_root = get_data_root()
    bundle_root = get_bundle_root()
    data_root.mkdir(parents=True, exist_ok=True)

    for folder in ("config", "data", "assets", "games"):
        src = bundle_root / folder
        dst = data_root / folder
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)

    for log_sub in ("runtime", "incidents", "summaries"):
        (data_root / "logs" / log_sub).mkdir(parents=True, exist_ok=True)

    return data_root

"""Unit tests for ConfigManager and JSON Schema validation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager


def test_load_default_configs() -> None:
    cfg = ConfigManager(ROOT_DIR)
    settings = cfg.load_settings()
    assert settings["window"]["target_resolution"]["width"] == 1280
    assert settings["window"]["target_resolution"]["height"] == 720
    assert settings["safety"]["block_gem_spending"] is True

    roi = cfg.load_selectors_roi()
    assert roi["resolution"] == "1280x720"
    assert "lobby" in roi["screens"]

    hotkeys = cfg.load_hotkeys()
    assert hotkeys["actions"]["ACTION_NEXT_STAGE"] == "t"

    profile = cfg.load_profile("default_daily")
    assert profile["profile_name"] == "default_daily"
    assert len(profile["tasks"]) >= 1

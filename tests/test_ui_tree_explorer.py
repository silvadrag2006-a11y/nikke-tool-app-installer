"""Unit tests for Safe UI Tree Explorer & Visual UI-Update Diff Analyzer."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager
from tools.ui_tree_explorer import analyze_ui_update, discover_ui_candidates, is_safe_candidate


def test_safe_candidate_filter_blocks_gems_and_cash_shop() -> None:
    assert is_safe_candidate("Ark", [835, 455, 975, 515]) is True
    assert is_safe_candidate("Cash Shop", [312, 434, 434, 466]) is False
    assert is_safe_candidate("Use 300 Gem", [500, 400, 620, 440]) is False
    assert is_safe_candidate("5153", [550, 14, 610, 38]) is False


def test_discover_candidates_and_ui_update_diff() -> None:
    lobby_path = ROOT_DIR / "logs" / "lobby_1280x720.png"
    if not lobby_path.exists():
        return
    frame = cv2.imread(str(lobby_path))
    cands = discover_ui_candidates(frame, include_contours=True)
    assert len(cands) > 0

    cfg = ConfigManager(ROOT_DIR)
    selectors = cfg.load_selectors_roi()
    # Unchanged Lobby -> anchor should report UNCHANGED
    rep = analyze_ui_update(frame, "lobby", selectors, ROOT_DIR / "assets" / "resolution_1280x720")
    assert any(item["status"] == "UNCHANGED" for item in rep)

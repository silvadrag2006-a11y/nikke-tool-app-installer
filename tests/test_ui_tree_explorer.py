"""Unit tests for Safe UI Tree Explorer & Visual UI-Update Diff Analyzer."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.ui_tree_explorer import analyze_ui_update, discover_ui_candidates, is_safe_candidate


def test_safe_candidate_filter_blocks_gems_and_cash_shop() -> None:
    assert is_safe_candidate("Battle", [835, 455, 975, 515]) is True
    assert is_safe_candidate("Cash Shop", [312, 434, 434, 466]) is False
    assert is_safe_candidate("Use 300 Gem", [500, 400, 620, 440]) is False
    assert is_safe_candidate("5153", [550, 14, 610, 38]) is False


def test_discover_candidates_and_ui_update_diff(tmp_path: Path) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 200), (240, 280), (40, 180, 255), -1)
    cv2.circle(frame, (170, 240), 16, (255, 255, 255), -1)

    cands = discover_ui_candidates(frame, include_contours=True)
    assert len(cands) > 0

    assets_dir = tmp_path / "assets"
    (assets_dir / "anchors").mkdir(parents=True)
    tmpl = frame[200:280, 100:240].copy()
    cv2.imwrite(str(assets_dir / "anchors" / "home.png"), tmpl)

    selectors = {
        "resolution": "1280x720",
        "screens": {
            "home": {
                "anchors": [{"name": "home_anchor", "asset_key": "anchors/home.png", "box": [90, 190, 250, 290]}],
                "rois": {},
            }
        },
    }
    rep = analyze_ui_update(frame, "home", selectors, assets_dir)
    assert rep[0]["status"] == "UNCHANGED"

"""Unit tests for Phase 2 UI Maintenance Workbench helper functions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.asset_cropper import build_asset_filename, save_and_verify_asset
from tools.roi_calibrator import save_selectors_with_backup, validate_roi_box


def test_roi_validation_and_backup_save(tmp_path: Path) -> None:
    assert validate_roi_box([10, 20, 100, 120])[0] is True
    assert validate_roi_box([10, 20, 1400, 120])[0] is False
    assert validate_roi_box([100, 20, 50, 120])[0] is False

    target = tmp_path / "selectors_roi.json"
    target.write_text('{"resolution": "1280x720", "screens": {}}', encoding="utf-8")

    new_data = {"resolution": "1280x720", "screens": {"lobby": {"anchors": [], "rois": {}}}}
    backup = save_selectors_with_backup(new_data, target)
    assert backup is not None and backup.exists()

    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert "lobby" in loaded["screens"]


def test_asset_cropper_naming_and_self_check(tmp_path: Path) -> None:
    fname = build_asset_filename("Arena", "Btn", "Refresh Free")
    assert fname == "arena_btn_refresh_free.png"

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(frame, (200, 150), (280, 210), (40, 180, 255), -1)
    cv2.circle(frame, (240, 180), 12, (255, 255, 255), -1)

    dest = tmp_path / "buttons" / fname
    ok, score = save_and_verify_asset(frame, [200, 150, 280, 210], dest, self_check_threshold=0.95)
    assert dest.exists()
    assert ok is True
    assert score >= 0.99

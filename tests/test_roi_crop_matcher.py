from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.roi_crop_matcher import (
    load_known_crop_index,
    match_or_save_unknown_crop,
)


def test_roi_crop_matcher_saves_unknown_and_matches_known(tmp_path: Path) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.circle(frame, (965, 575), 45, (230, 80, 210), -1)

    # First time: unknown -> saves compact 96x96 crop into unknown_crops/
    lbl1, xy1, saved1 = match_or_save_unknown_crop(frame, cv_root=tmp_path)
    assert lbl1 is None
    assert xy1 is not None and abs(xy1[0] - 965) <= 10
    assert saved1 is not None and saved1.exists()

    # Duplicate frame -> skipped (saved2 is None)
    _, _, saved2 = match_or_save_unknown_crop(frame.copy(), cv_root=tmp_path)
    assert saved2 is None

    # User moves crop into known_crops/nautika_ult_qte/ -> instant recognition!
    known_dir = tmp_path / "known_crops" / "nautika_ult_qte"
    known_dir.mkdir(parents=True)
    saved1.replace(known_dir / "qte1.png")
    load_known_crop_index(tmp_path, force_reload=True)

    lbl2, xy2, saved3 = match_or_save_unknown_crop(frame, cv_root=tmp_path)
    assert lbl2 == "nautika_ult_qte"
    assert xy2 is not None
    assert saved3 is None

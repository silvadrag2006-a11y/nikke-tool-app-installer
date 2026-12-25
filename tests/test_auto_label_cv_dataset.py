from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.auto_label_cv_dataset import (
    auto_label_cards,
    auto_label_screens,
    classify_screen_by_ocr_text,
)


def test_classify_screen_by_ocr_text() -> None:
    assert classify_screen_by_ocr_text("round: 1/20 battle intel") == "combat"
    assert classify_screen_by_ocr_text("gates of horn and ivory adaptive") == "combat_choice"
    assert classify_screen_by_ocr_text("challenge success") == "success"
    assert classify_screen_by_ocr_text("victory tap to continue") == "victory"
    assert classify_screen_by_ocr_text("mission failed defeat") == "defeat"
    assert classify_screen_by_ocr_text("random unknown text") == "_needs_review"


def test_auto_label_screens_and_cards_mocked(tmp_path: Path) -> None:
    unsorted_s = tmp_path / "screens" / "_unsorted"
    unsorted_s.mkdir(parents=True)
    img = np.full((720, 1280, 3), 40, dtype=np.uint8)
    cv2.imwrite(str(unsorted_s / "f1.png"), img)

    class _FakeOcr:
        def read_boxes(self, _bgr):
            return [((10, 10, 100, 30), "Round: 2/20 Battle Intel", 0.95)]

    sc_counts = auto_label_screens(dataset_root=tmp_path, ocr_engine=_FakeOcr())
    assert sc_counts == {"combat": 1}
    assert (tmp_path / "screens" / "combat" / "f1.png").exists()

    # Create clean reference skill card and matching in-game crop
    ref_dir = tmp_path / "cleaned" / "skills" / "semmelweis"
    ref_dir.mkdir(parents=True)
    rng = np.random.default_rng(42)
    ref_img = rng.integers(0, 255, (192, 128, 3), dtype=np.uint8)
    cv2.imwrite(str(ref_dir / "skill1.png"), ref_img)

    unsorted_c = tmp_path / "cards" / "_unsorted"
    unsorted_c.mkdir(parents=True)
    cv2.imwrite(str(unsorted_c / "c1.png"), ref_img)

    c_counts = auto_label_cards(dataset_root=tmp_path, min_score=0.80)
    assert c_counts == {"semmelweis_skill1": 1}
    assert (tmp_path / "cards" / "semmelweis_skill1" / "c1.png").exists()

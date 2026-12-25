from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.ally_target_solver import (
    MODAL_ALLY_BOXES_1280,
    choose_ally_by_constraints,
    detect_modal_portrait_boxes,
    identify_modal_allies,
)


def test_detect_modal_portrait_boxes_dynamic() -> None:
    frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    for bx in (210, 375, 540, 705):
        frame[335:445, bx : bx + 110] = 200
    boxes = detect_modal_portrait_boxes(frame)
    assert len(boxes) == 4
    assert abs((boxes[0][0] + boxes[0][2]) // 2 - 265) <= 4


def test_constraint_based_ally_target_selection(tmp_path: Path) -> None:
    portraits = tmp_path / "portraits"
    portraits.mkdir()
    rng = np.random.default_rng(11)
    p_sem = rng.integers(0, 255, (120, 120, 3), dtype=np.uint8)
    p_nau = rng.integers(0, 255, (120, 120, 3), dtype=np.uint8)
    cv2.imwrite(str(portraits / "semmelweis.png"), p_sem)
    cv2.imwrite(str(portraits / "nautika.png"), p_nau)

    prydwen_json = tmp_path / "prydwen_skills.json"
    prydwen_json.write_text(
        json.dumps(
            {
                "characters": {
                    "semmelweis": {"slug": "semmelweis", "roles": ["Support"]},
                    "nautika": {"slug": "nautika", "roles": ["DPS"]},
                }
            }
        ),
        encoding="utf-8",
    )

    # Put Semmelweis at slot 0 and Nautika at slot 2
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    x0, y0, x1, y1 = MODAL_ALLY_BOXES_1280[0]
    frame[y0:y1, x0:x1] = p_sem
    x2_0, y2_0, x2_1, y2_1 = MODAL_ALLY_BOXES_1280[2]
    frame[y2_0:y2_1, x2_0:x2_1] = p_nau

    allies = identify_modal_allies(frame, portraits_dir=portraits, min_score=0.80)
    assert allies[0][2] == "semmelweis"
    assert allies[1][2] == "nautika"

    # Case 1: Offensive buff with healthy team -> chooses Nautika (slot 2) over slot 0!
    c_buff = choose_ally_by_constraints(allies, skill_kind="buff", ally_hp_ratios=[0.9, 0.9, 0.9, 0.9], prydwen_json=prydwen_json)
    assert c_buff is not None and c_buff.character_slug == "nautika"

    # Case 2: Heal when slot 0 (Semmelweis) is critically low HP -> chooses Semmelweis (slot 0)!
    c_heal = choose_ally_by_constraints(allies, skill_kind="heal", ally_hp_ratios=[0.20, 0.9, 0.95, 0.9], prydwen_json=prydwen_json)
    assert c_heal is not None and c_heal.character_slug == "semmelweis"

    # Case 3: HP-drain buff when Nautika is <28% HP -> survival guard avoids Nautika!
    c_drain = choose_ally_by_constraints(allies, skill_kind="hp_drain_buff", ally_hp_ratios=[0.85, 0.85, 0.20, 0.85], prydwen_json=prydwen_json)
    assert c_drain is not None and c_drain.character_slug == "semmelweis"

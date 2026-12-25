from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.constraint_memory import (
    ConstraintMemory,
    extract_aura_icon_crops,
    needs_scroll_to_read_more,
)


def test_constraint_memory_curiosity_and_online_learning(tmp_path: Path) -> None:
    mem = ConstraintMemory(tmp_path / "constraint_memory.json")
    rng = np.random.default_rng(33)
    icon = rng.integers(30, 240, (20, 20, 3), dtype=np.uint8)

    assert mem.lookup(icon) is None
    learned = mem.upsert_from_tooltip(icon, "Boss gains [Counter] and reflects DMG.")
    assert learned.avoid_attack is True
    assert learned.risk_delta < 0

    # Persisted reload recognizes the same icon immediately
    mem2 = ConstraintMemory(tmp_path / "constraint_memory.json")
    hit = mem2.lookup(icon.copy())
    assert hit is not None and hit.avoid_attack is True


def test_extract_aura_icon_crops_and_scroll_detection() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Enemy click center at (220, 415) -> bar_y=370 -> icon strip y=340..366
    frame[344:360, 200:216] = (20, 40, 235)
    crops = extract_aura_icon_crops(frame, [(220, 415)])
    assert len(crops) >= 1

    clipped_boxes = [((100, 530, 500, 560), "Phase 2 effect continues...", 0.95), ((100, 570, 500, 600), "More details", 0.95)]
    assert needs_scroll_to_read_more(clipped_boxes) is True

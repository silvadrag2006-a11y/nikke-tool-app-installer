from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.decision_core import (
    FEATURE_DIM,
    ActionCandidate,
    MultiLayerDecisionBrain,
    detect_battlefield_targets,
    detect_dynamic_hand_slots,
)


def test_detect_dynamic_hand_slots_handles_11_scaled_cards_and_hp_targets() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rng = np.random.default_rng(77)
    # 11 scaled-down cards (~68px wide each)
    for i in range(11):
        x1 = 190 + i * 70
        frame[560:685, x1 : x1 + 66] = rng.integers(30, 230, (125, 66, 3), dtype=np.uint8)

    slots = detect_dynamic_hand_slots(frame)
    assert len(slots) >= 10

    # Draw 1 red enemy HP bar on left and 1 green ally HP bar on right (BGR)
    frame[300:308, 200:260] = (20, 30, 230)
    frame[320:328, 680:740] = (30, 210, 40)
    enemies, allies = detect_battlefield_targets(frame)
    assert len(enemies) == 1 and abs(enemies[0][0] - 230) <= 5
    assert len(allies) == 1 and abs(allies[0][0] - 710) <= 5


def test_multilayer_brain_online_feedback_avoids_stuck_action(tmp_path: Path) -> None:
    brain = MultiLayerDecisionBrain(weights_path=tmp_path / "brain.json")
    f_bad = np.zeros(FEATURE_DIM, dtype=np.float32)
    f_bad[0] = 1.0
    f_bad[14] = 1.0  # failed recently

    f_good = np.zeros(FEATURE_DIM, dtype=np.float32)
    f_good[0] = 1.0
    f_good[5] = 1.0  # buff

    for _ in range(5):
        brain.update_feedback(f_bad, reward=0.0, lr=0.05)
        brain.update_feedback(f_good, reward=1.0, lr=0.05)

    ranked = brain.rank(
        [
            ActionCandidate("card", (540, 620), "CardSlot-2", "bad", f_bad),
            ActionCandidate("card", (460, 620), "CardSlot-1", "good", f_good),
        ]
    )
    assert ranked[0][0].label == "CardSlot-1"
    brain.save()
    assert (tmp_path / "brain.json").exists()

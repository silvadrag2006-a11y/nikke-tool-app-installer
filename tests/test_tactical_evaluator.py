from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.card_battle_ai import BloodtitheState, IncantationCard
from core.autonomous.tactical_evaluator import (
    BattleIntelRules,
    TacticalEvaluator,
    UnitAuraState,
    parse_battle_intel_rules,
    sense_unit_auras,
)


def test_sense_unit_auras_afflatus_and_buffs() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Enemy at (220, 415) -> HP bar around y=370; put Red (Beast) afflatus badge at x=165..185, y=360..380
    frame[360:380, 165:185] = (20, 20, 230)  # BGR red -> Beast
    # Put 2 blue buff icons above HP bar (y=348..358)
    frame[348:358, 195:205] = (230, 150, 20)
    frame[348:358, 215:225] = (230, 150, 20)

    auras = sense_unit_auras(frame, enemy_points=[(220, 415)], ally_points=[])
    assert len(auras) == 1
    assert auras[0].afflatus == "beast"
    assert auras[0].buff_count >= 2


def test_parse_battle_intel_and_tactical_evaluator() -> None:
    rules = parse_battle_intel_rules("Boss is weak to Mental DMG and activates Counter when hit.")
    assert rules.prefer_dmg_type == "mental"
    assert rules.avoid_counter_attacks is True

    ev = TacticalEvaluator()
    heal_card = IncantationCard(0, "Rubuska", "skill2", "heal", star_rank=1)
    drain_card = IncantationCard(1, "Semmelweis", "skill1", "attack", star_rank=1)
    hand = [heal_card, drain_card]

    # When HP is critically low (22%), Risk + Proportion must rank Heal above HP-drain Attack
    s_heal = ev.score_card(heal_card, hand, team_hp_ratio=0.22, intel_rules=rules)
    s_drain = ev.score_card(drain_card, hand, team_hp_ratio=0.22, intel_rules=rules)
    assert s_heal.total_score > s_drain.total_score
    assert s_drain.risk < 0

    # Risk acceptance: during Bloodtithe golden burst, risk penalty on HP-drain is relaxed
    bt_burst = BloodtitheState(bloodtithe_points=60, max_bloodtithe=64, buff_ready=True)
    s_drain_burst = ev.score_card(drain_card, hand, team_hp_ratio=0.22, bt_state=bt_burst, intel_rules=rules)
    assert s_drain_burst.risk > s_drain.risk

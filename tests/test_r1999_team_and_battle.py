"""Unit tests for R1999-P4 TeamAdvisor and CardBattleAI."""

from __future__ import annotations

from pathlib import Path

from core.autonomous import CardBattleAI, IncantationCard, TeamAdvisor


def test_team_advisor_ranks_full_match_and_afflatus_advantage():
    root = Path(__file__).resolve().parent.parent
    advisor = TeamAdvisor.from_files(
        root / "games" / "reverse_1999" / "knowledge" / "roster_sample.json",
        root / "games" / "reverse_1999" / "knowledge" / "meta_teams_seed.json",
    )

    recs_vs_plant = advisor.recommend(content_tag="boss", enemy_afflatus="plant")
    assert len(recs_vs_plant) == 3
    assert recs_vs_plant[0].match_status == "FULL_MATCH"
    # Beast has afflatus advantage vs Plant, so Melania team should lead.
    assert recs_vs_plant[0].comp_id == "beast_moxie_rush"
    assert recs_vs_plant[0].afflatus_bonus > 0
    assert "Melania" in recs_vs_plant[0].members

    recs_vs_mineral = advisor.recommend(content_tag="story", enemy_afflatus="mineral")
    # Star has advantage vs Mineral.
    star_rec = next(r for r in recs_vs_mineral if r.comp_id == "star_crit_starter")
    assert star_rec.match_status == "FULL_MATCH"
    assert star_rec.afflatus_bonus > 0


def test_card_battle_ai_prioritizes_ultimate_merge_and_low_hp_heal():
    ai = CardBattleAI(low_hp_threshold=0.55)
    hand = [
        IncantationCard(0, "Regulus", "s1", "attack", star_rank=1, afflatus="star"),
        IncantationCard(1, "Regulus", "s1", "attack", star_rank=1, afflatus="star"),
        IncantationCard(2, "Apple", "heal", "heal", star_rank=1, afflatus="star"),
        IncantationCard(3, "Melania", "ult", "ultimate", star_rank=3, afflatus="beast", is_ultimate=True),
    ]

    # Healthy team: casts Ultimate first, merges Regulus s1 pair, then plays remaining best card.
    healthy_actions = ai.plan_turn(hand, action_points=3, team_hp_ratio=0.90, enemy_afflatus="mineral")
    assert len(healthy_actions) == 3
    assert healthy_actions[0].action_type == "play_card"
    assert healthy_actions[0].slots == (3,)
    assert healthy_actions[1].action_type == "merge_cards"
    assert healthy_actions[1].slots == (0, 1)

    # Low HP team: skips merge and prioritizes Heal immediately after Ultimate.
    low_hp_actions = ai.plan_turn(hand, action_points=2, team_hp_ratio=0.30, enemy_afflatus="mineral")
    assert len(low_hp_actions) == 2
    assert low_hp_actions[0].slots == (3,)  # Ultimate
    assert low_hp_actions[1].slots == (2,)  # Heal

"""Unit tests for Kornblume public JSON DB client & ML/EV upgrade planner."""

from __future__ import annotations

from pathlib import Path

from core.autonomous import KornblumeDB, plan_character_upgrade


def test_kornblume_db_loads_official_data_and_plans_character():
    root = Path(__file__).resolve().parent.parent
    db = KornblumeDB(root / "games" / "reverse_1999" / "knowledge" / "kornblume")

    assert len(db.arcanists) >= 100
    assert len(db.formulas) >= 30
    assert len(db.stages) >= 50

    plan = plan_character_upgrade(
        db,
        character_name="6",
        from_insight=0,
        to_insight=3,
        from_resonance=1,
        to_resonance=10,
        include_euphoria=True,
    )
    assert plan.character == "6"
    assert plan.rarity == 6
    assert plan.afflatus.lower() == "intellect"
    assert "Sharpodonty" in plan.non_stage_items
    assert len(plan.farmable_deficits) > 0
    assert len(plan.stage_plan) > 0
    assert plan.total_stamina_needed > 0
    assert all(step.runs >= 1 and step.total_stamina > 0 for step in plan.stage_plan)

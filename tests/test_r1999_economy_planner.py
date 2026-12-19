"""Unit tests for R1999-P3 Economy & Priority Planner and .env loader."""

from __future__ import annotations

from pathlib import Path

from core.autonomous import EconomyPlanner, ScreenNode, UIGraph, load_dotenv_if_present


def test_load_dotenv_does_not_override_existing_env(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('TEST_KEY_A="from_file"\nTEST_KEY_B=hello\n# comment\n', encoding="utf-8")
    monkeypatch.setenv("TEST_KEY_A", "already_set")
    monkeypatch.delenv("TEST_KEY_B", raising=False)

    loaded = load_dotenv_if_present(env_file)
    assert loaded == ["TEST_KEY_B"]
    assert __import__("os").environ["TEST_KEY_A"] == "already_set"
    assert __import__("os").environ["TEST_KEY_B"] == "hello"


def test_economy_planner_respects_stamina_deficits_and_safety():
    root = Path(__file__).resolve().parent.parent
    planner = EconomyPlanner.from_file(
        root / "games" / "reverse_1999" / "knowledge" / "economy_seed.json"
    )

    graph = UIGraph()
    for sid in ("home", "wilderness_hub"):
        graph.upsert_node(ScreenNode(screen_id=sid))
    graph.record_edge("home", "wilderness_hub", hotspot_id="btn_wild")

    plan = planner.build_plan(
        stamina=100,
        deficits=["dust"],
        event_active=False,
        completed_today={"daily_mail_claim": 1},
        graph=graph,
        current_screen_id="home",
    )

    # Summon/Gacha must always be blocked.
    assert "summon_gacha" in plan.blocked_forbidden
    step_ids = [s.activity_id for s in plan.steps]
    assert "daily_mail_claim" not in step_ids  # already completed today
    assert "summon_gacha" not in step_ids
    assert "story_puzzle" not in step_ids  # moved to manual reminders
    assert "wilderness_building_layout" not in step_ids

    # Pneuma Analysis (free daily) runs twice before spending stamina.
    pneuma = next(s for s in plan.steps if s.activity_id == "pneuma_analysis")
    assert pneuma.runs == 2 and pneuma.stamina_spent == 0

    # Dust deficit boosts The Poussiere above Mintage Aesthetics.
    stamina_steps = [s for s in plan.steps if s.stamina_spent > 0]
    assert stamina_steps[0].activity_id == "resource_the_poussiere"
    assert plan.remaining_stamina >= 0
    assert sum(s.stamina_spent for s in plan.steps) + plan.remaining_stamina == 100

    # BFS navigation path attached when graph knows the route.
    wild_step = next(s for s in plan.steps if s.activity_id == "wilderness_daily_collect")
    assert wild_step.navigation_path == ["wilderness_hub"]

    # Manual/puzzle modes show up as reminders, never auto-clicked.
    reminder_ids = {r.activity_id for r in plan.reminders}
    assert {"story_puzzle", "wilderness_building_layout"} <= reminder_ids

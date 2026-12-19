"""Unit tests for Frontier-Guided BFS and CoverageTracker."""

from __future__ import annotations

from pathlib import Path

from core.autonomous import (
    CoverageTracker,
    Hotspot,
    SafetyGuard,
    ScreenNode,
    UIGraph,
    find_nearest_frontier,
)


def test_find_nearest_frontier_routes_back_to_unexplored_root():
    guard = SafetyGuard()
    g = UIGraph()
    g.upsert_node(
        ScreenNode(
            screen_id="main_lobby",
            screen_type="lobby",
            hotspots={
                "hs_crew": Hotspot("hs_crew", [0.84, 0.56, 0.93, 0.67], label="Crew", risk_level="safe", source="vlm", explored=True),
                "hs_enter": Hotspot("hs_enter", [0.73, 0.44, 0.92, 0.55], label="Enter Show", risk_level="safe", source="vlm", explored=False),
            },
        )
    )
    g.upsert_node(
        ScreenNode(
            screen_id="crew_roster",
            screen_type="lobby",
            hotspots={
                "hs_back": Hotspot("hs_back", [0.02, 0.04, 0.06, 0.09], label="Back", risk_level="safe", source="vlm", explored=True),
            },
        )
    )
    g.record_edge("main_lobby", "crew_roster", hotspot_id="hs_crew")
    g.record_edge("crew_roster", "main_lobby", hotspot_id="hs_back")

    target, path = find_nearest_frontier(g, "crew_roster", guard, allow_caution=True)
    assert target == "main_lobby"
    assert len(path) == 1
    assert path[0].hotspot_id == "hs_back"


def test_coverage_tracker_reports_visited_and_missing_modes():
    root = Path(__file__).resolve().parent.parent
    tracker = CoverageTracker.from_annotated_zones(
        root / "games" / "reverse_1999" / "knowledge" / "annotated_zones.json"
    )
    g = UIGraph()
    g.upsert_node(ScreenNode(screen_id="character_roster"))
    g.upsert_node(ScreenNode(screen_id="resource_mintage"))
    rep = tracker.evaluate(g)
    assert "Crew" in rep.visited_targets
    assert "Resource" in rep.visited_targets
    assert "Insight" in rep.missing_targets
    assert "Artificial Somnambulism" in rep.missing_targets
    assert 0.0 < rep.coverage_pct < 100.0

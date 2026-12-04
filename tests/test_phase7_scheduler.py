"""Unit tests for Phase 7: SessionStateManager, Reset Handler, Red-Dot Triage & DAG Planner."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.scheduler.planner import (
    DependencyPlanner,
    NodeRuntimeState,
    RedDotCategory,
    classify_red_dot,
)
from core.scheduler.session_state import (
    SessionStateManager,
    compute_server_cycle_ids,
    is_in_reset_grace_window,
)


def test_server_cycle_id_reset_and_grace_window(tmp_path: Path) -> None:
    # 2026-12-04 19:59:30 UTC (30s before 20:00 UTC reset) -> cycle 2026-12-03
    t_before = datetime(2026, 12, 4, 19, 59, 30, tzinfo=timezone.utc)
    c1, _ = compute_server_cycle_ids(t_before, server_reset_hour_utc=20)
    assert c1 == "2026-12-03"
    assert is_in_reset_grace_window(t_before, server_reset_hour_utc=20, grace_seconds=60) is True

    # 2026-12-04 20:05:00 UTC -> new cycle 2026-12-04
    t_after = datetime(2026, 12, 4, 20, 5, 0, tzinfo=timezone.utc)
    c2, _ = compute_server_cycle_ids(t_after, server_reset_hour_utc=20)
    assert c2 == "2026-12-04"

    state_path = tmp_path / "session_state.json"
    summaries_dir = tmp_path / "summaries"
    mgr = SessionStateManager(state_path, summaries_dir, server_reset_hour_utc=20)
    assert mgr.load_or_reset(now_utc=t_before) is False
    mgr.update_task("advise", "COMPLETED", checkpoint={"attempts_done": 5})

    # Same cycle reload preserves COMPLETED
    mgr2 = SessionStateManager(state_path, summaries_dir, server_reset_hour_utc=20)
    assert mgr2.load_or_reset(now_utc=t_before) is False
    assert mgr2.get_task_status("advise") == "COMPLETED"

    # Crossing reset archives old summary and resets tasks
    assert mgr2.load_or_reset(now_utc=t_after) is True
    assert (summaries_dir / "summary_2026-12-03.json").exists()
    assert mgr2.get_task_status("advise") == "PENDING"


def test_red_dot_triage_and_dag_backward_unlock() -> None:
    assert classify_red_dot("outpost") == RedDotCategory.URGENT_YIELD
    assert classify_red_dot("nikke") == RedDotCategory.POWER_SPIKE
    assert classify_red_dot("missions") == RedDotCategory.BATCH_CLAIM
    assert classify_red_dot("cash_shop") == RedDotCategory.IGNORE_RED_DOT

    planner = DependencyPlanner.from_file(ROOT_DIR / "data" / "unlock_dependency_graph.json")
    # Interception is locked; campaign is feasible and unlocks interception + sim_room!
    rt_map = {
        "outpost": NodeRuntimeState(status="COMPLETED"),
        "interception": NodeRuntimeState(status="PENDING", is_locked=True),
        "simulation_room": NodeRuntimeState(status="PENDING", efficiency_eta=0.6),
        "campaign": NodeRuntimeState(status="PENDING", fail_risk=0.05),
    }
    chosen = planner.select_next_task(
        ["outpost", "interception", "simulation_room", "campaign"],
        rt_map,
        feasibility_map={("campaign", "interception"): 0.95, ("campaign", "simulation_room"): 0.95},
    )
    assert chosen is not None
    assert chosen.mode == "campaign"
    assert chosen.is_unlock_prerequisite is True

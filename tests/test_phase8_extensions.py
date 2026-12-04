"""Unit tests for Phase 8: SquadAdvisor, Upstream Sync & BotWorker queue telemetry."""

from __future__ import annotations

import json
import queue
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.squad_advisor import MatchTier, SquadAdvisor
from tools.upstream_sync import merge_advise_db, merge_alias_map
from ui.dashboard import BotWorker, TelemetryEvent


def test_squad_advisor_matching_burst_and_special_arena() -> None:
    advisor = SquadAdvisor.from_files(
        ROOT_DIR / "data" / "nikke_alias_map.json",
        ROOT_DIR / "data" / "community_comps.json",
    )
    assert advisor.normalize_name("rh") == "red_hood"
    assert advisor.normalize_name("DKW") == "d_killer_wife"

    # Full match using aliases
    recs_full = advisor.recommend({"liter", "crown", "rh", "sbs", "naga"}, mode="campaign")
    assert recs_full[0].match_tier == MatchTier.FULL_MATCH
    assert recs_full[0].burst_valid is True

    # Substitutable match (missing Red Hood & SBS -> uses Alice & Modernia)
    recs_sub = advisor.recommend({"liter", "crown", "alice", "modernia", "naga"}, mode="campaign")
    assert recs_sub[0].match_tier == MatchTier.SUBSTITUTABLE_MATCH
    assert recs_sub[0].burst_valid is True

    # Special Arena 3-team non-overlapping allocation
    teams = advisor.allocate_special_arena_teams(
        {"liter", "d_killer_wife", "crown", "naga", "red_hood", "alice", "modernia", "cinderella", "scarlet_black_shadow"}
    )
    all_assigned = [nid for team in teams for nid in team]
    assert len(all_assigned) == len(set(all_assigned))


def test_upstream_sync_preserves_verified_local(tmp_path: Path) -> None:
    advise_path = tmp_path / "advise_answers.json"
    advise_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "nikkes": {
                    "rapi": {
                        "display_name": "Rapi",
                        "dialogues": [
                            {
                                "question": "Q1",
                                "best_answer": "Local Verified",
                                "points": 120,
                                "verified_local": True,
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    stats = merge_advise_db(
        advise_path,
        {
            "nikkes": {
                "rapi": {
                    "display_name": "Rapi",
                    "dialogues": [
                        {"question": "Q1", "best_answer": "Upstream Override", "points": 120},
                        {"question": "Q2", "best_answer": "New Upstream Q2", "points": 120},
                    ],
                }
            }
        },
    )
    assert stats["added_dialogues"] == 1
    merged = json.loads(advise_path.read_text(encoding="utf-8"))
    assert merged["nikkes"]["rapi"]["dialogues"][0]["best_answer"] == "Local Verified"
    assert len(merged["nikkes"]["rapi"]["dialogues"]) == 2

    alias_path = tmp_path / "nikke_alias_map.json"
    alias_path.write_text('{"schema_version":"1.0","nikkes":{}}', encoding="utf-8")
    res = merge_alias_map(alias_path, {"nikkes": {"crown": {"display_name": "Crown", "aliases": ["crown"]}}})
    assert res["added_nikkes"] == 1


def test_bot_worker_queue_and_emergency_stop() -> None:
    cmd_q: queue.Queue[str] = queue.Queue()
    tel_q: queue.Queue[TelemetryEvent] = queue.Queue()
    worker = BotWorker(cmd_q, tel_q, profile_name="default_daily")
    worker.start()
    time.sleep(0.3)
    cmd_q.put("EMERGENCY_STOP")
    worker.join(timeout=3.0)
    assert not worker.is_alive()

    events = []
    while not tel_q.empty():
        events.append(tel_q.get_nowait())
    assert any(e.kind == "STATE" and e.payload.get("bot_status") == "SAFE_HALTED" for e in events)

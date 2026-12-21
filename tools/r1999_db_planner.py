"""CLI for Kornblume public Reverse: 1999 DB sync, roster reconciliation & ML upgrade planning."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from core.autonomous import KornblumeDB, plan_character_upgrade, sync_kornblume_db  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Reverse: 1999 Kornblume DB & Upgrade Planner")
    parser.add_argument("--game-id", default="reverse_1999")
    parser.add_argument("--sync", action="store_true", help="Download latest public JSON DB from windbow27/kornblume")
    parser.add_argument("--list-chars", action="store_true", help="List all released characters in DB")
    parser.add_argument("--reconcile-roster", action="store_true", help="Clean roster.json against official arcanists.json")
    parser.add_argument("--char", default="", help="Character name to plan (e.g. '6', 'Ezio Auditore', 'Melania')")
    parser.add_argument("--from-insight", type=int, default=0)
    parser.add_argument("--to-insight", type=int, default=3)
    parser.add_argument("--from-res", type=int, default=1)
    parser.add_argument("--to-res", type=int, default=10)
    parser.add_argument("--euphoria", action="store_true", help="Include Euphoria materials")
    args = parser.parse_args()

    game_dir = ROOT / "games" / args.game_id
    db_dir = game_dir / "knowledge" / "kornblume"
    roster_path = game_dir / "knowledge" / "roster.json"

    if args.sync:
        summary = sync_kornblume_db(db_dir)
        print("Synced Kornblume DB:", json.dumps(summary, ensure_ascii=False, indent=2))

    db = KornblumeDB(db_dir)

    if args.reconcile_roster:
        before, after, removed = db.reconcile_roster(roster_path)
        print(
            json.dumps(
                {"before": before, "after": after, "removed": removed},
                ensure_ascii=False,
                indent=2,
            )
        )

    if args.list_chars:
        print(json.dumps(db.list_arcanist_names(), ensure_ascii=False))
        return 0

    if args.char:
        plan = plan_character_upgrade(
            db,
            character_name=args.char,
            from_insight=args.from_insight,
            to_insight=args.to_insight,
            from_resonance=args.from_res,
            to_resonance=args.to_res,
            include_euphoria=args.euphoria,
        )
        print(json.dumps(asdict(plan), ensure_ascii=False, indent=2))
        return 0

    if not (args.sync or args.reconcile_roster):
        print("Use --sync, --reconcile-roster, --list-chars, or --char <Name> [--from-insight 0 --to-insight 3 --euphoria].")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

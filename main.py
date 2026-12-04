"""Main CLI entry point for Universal Game Automation Studio."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager
from core.flow_engine import BackendAdapter, FlowEngine
from core.game_manager import GameManager
from core.paths import ensure_user_data_seeded

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("game_auto_main")


def run_cli(
    game_id: str,
    dry_run_override: bool | None,
    max_ticks: int | None,
    execute: bool,
) -> int:
    data_root = ensure_user_data_seeded()
    cfg = ConfigManager(data_root)
    settings = cfg.load_settings()

    gm = GameManager(data_root)
    game = gm.load_game(game_id)
    selectors = gm.load_selectors(game_id)
    flow_data = gm.load_flow(game_id)

    dry_run = bool(settings["safety"].get("dry_run", True)) if dry_run_override is None else dry_run_override
    logger.info(
        "Loaded game '%s' (backend=%s, rules=%d, dry_run=%s)",
        game.display_name,
        game.backend,
        len(flow_data.get("rules", [])),
        dry_run,
    )

    if execute:
        backend = BackendAdapter(
            game,
            dry_run=dry_run,
            click_delay_range_ms=tuple(settings["safety"].get("click_delay_range_ms", [80, 180])),
        )
        engine = FlowEngine(game, selectors, flow_data, backend=backend)
        engine.run_loop(poll_interval_sec=0.5, max_ticks=max_ticks)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal Game Automation Studio")
    parser.add_argument("--game", default="template_pc_game", help="Game ID in games/")
    parser.add_argument("--dry-run", action="store_true", help="Force dry-run mode (no real clicks)")
    parser.add_argument("--max-ticks", type=int, default=None, help="Stop after N polling ticks")
    parser.add_argument("--run", action="store_true", help="Execute flow loop on target game")
    args = parser.parse_args()
    return run_cli(
        game_id=args.game,
        dry_run_override=True if args.dry_run else None,
        max_ticks=args.max_ticks,
        execute=args.run,
    )


if __name__ == "__main__":
    raise SystemExit(main())

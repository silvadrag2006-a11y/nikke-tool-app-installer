"""Main CLI entry point for NIKKE PC Automation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager
from core.paths import ensure_user_data_seeded
from core.runner import LiveRunner
from core.scheduler.planner import DependencyPlanner, NodeRuntimeState
from core.scheduler.session_state import SessionStateManager
from core.state_machine.base import MachineStatus

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nikke_main")


def build_runtime(
    profile_name: str,
    dry_run_override: bool | None,
    force_recheck: bool,
    execute: bool = False,
) -> int:
    data_root = ensure_user_data_seeded()
    cfg = ConfigManager(data_root)
    settings = cfg.load_settings()
    selectors = cfg.load_selectors_roi()
    hotkeys_cfg = cfg.load_hotkeys()
    profile = cfg.load_profile(profile_name)

    dry_run = bool(settings["safety"].get("dry_run", True))
    if dry_run_override is not None:
        dry_run = dry_run_override

    session = SessionStateManager(
        state_path=data_root / "logs" / "session_state.json",
        summaries_dir=data_root / "logs" / "summaries",
        profile_name=profile["profile_name"],
        server_reset_hour_utc=int(settings["runtime"]["server_reset_hour_utc"]),
    )
    reset_happened = session.load_or_reset(force_recheck=force_recheck)
    logger.info(
        "Session ready (cycle=%s, reset=%s, dry_run=%s)",
        session.state["server_cycle_id"],
        reset_happened,
        dry_run,
    )

    planner = DependencyPlanner.from_file(data_root / "data" / "unlock_dependency_graph.json")
    enabled_modes = [t["mode"] for t in profile["tasks"] if t.get("enabled", True)]
    rt_map = {m: NodeRuntimeState(status=session.get_task_status(m)) for m in enabled_modes}
    next_task = planner.select_next_task(enabled_modes, rt_map)
    if next_task:
        logger.info("Top planned task: %s (score=%.2f, reason=%s)", next_task.mode, next_task.score, next_task.reason)
    else:
        logger.info("No pending tasks remaining for cycle %s.", session.state["server_cycle_id"])
        return 0

    if execute:
        runner = LiveRunner(data_root, settings, selectors, hotkeys_cfg, dry_run=dry_run)
        while next_task is not None:
            status = runner.run_mode(next_task.mode)
            mapped = "COMPLETED" if status == MachineStatus.COMPLETED else status.value
            session.update_task(next_task.mode, mapped, notes=f"CLI run -> {status.value}")
            rt_map[next_task.mode] = NodeRuntimeState(status=mapped)
            next_task = planner.select_next_task(enabled_modes, rt_map)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NIKKE PC Automation")
    parser.add_argument("--profile", default="default_daily", help="Profile name in config/profiles/")
    parser.add_argument("--dry-run", action="store_true", help="Force dry-run mode (no real clicks)")
    parser.add_argument("--force-recheck", action="store_true", help="Re-evaluate completed/blocked tasks")
    parser.add_argument("--run", action="store_true", help="Execute planned tasks on live NIKKE PC window")
    args = parser.parse_args()
    return build_runtime(
        profile_name=args.profile,
        dry_run_override=True if args.dry_run else None,
        force_recheck=args.force_recheck,
        execute=args.run,
    )


if __name__ == "__main__":
    raise SystemExit(main())

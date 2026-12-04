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
from core.input.controller import GlobalHotkeyManager, InputController
from core.input.hotkeys import HotkeyEngine
from core.scheduler.planner import DependencyPlanner, NodeRuntimeState
from core.scheduler.session_state import SessionStateManager
from core.state_machine.popup_interceptor import PopupInterceptor
from core.watchdog.incident_logger import IncidentLogger
from core.watchdog.watchdog import Watchdog

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nikke_main")


def build_runtime(profile_name: str, dry_run_override: bool | None, force_recheck: bool) -> int:
    cfg = ConfigManager(ROOT_DIR)
    settings = cfg.load_settings()
    _ = cfg.load_selectors_roi()
    hotkeys_cfg = cfg.load_hotkeys()
    profile = cfg.load_profile(profile_name)

    dry_run = bool(settings["safety"].get("dry_run", True))
    if dry_run_override is not None:
        dry_run = dry_run_override

    input_ctrl = InputController(
        target_width=settings["window"]["target_resolution"]["width"],
        target_height=settings["window"]["target_resolution"]["height"],
        click_delay_range_ms=tuple(settings["safety"].get("click_delay_range_ms", [80, 180])),
        allow_background_input=bool(settings["window"].get("allow_background_input", False)),
        dry_run=dry_run,
    )
    _hotkeys = HotkeyEngine(hotkeys_cfg, input_ctrl)
    _interceptor = PopupInterceptor(block_gem_spending=bool(settings["safety"]["block_gem_spending"]))
    _watchdog = Watchdog(default_state_timeout_sec=float(settings["safety"]["state_timeout_sec"]))
    _incident_logger = IncidentLogger(
        ROOT_DIR / "logs" / "incidents",
        keep_days=int(settings["runtime"].get("keep_incident_days", 14)),
        enabled=bool(settings["runtime"].get("save_incident_screenshots", True)),
    )

    session = SessionStateManager(
        state_path=ROOT_DIR / "logs" / "session_state.json",
        summaries_dir=ROOT_DIR / "logs" / "summaries",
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

    planner = DependencyPlanner.from_file(ROOT_DIR / "data" / "unlock_dependency_graph.json")
    enabled_modes = [t["mode"] for t in profile["tasks"] if t.get("enabled", True)]
    rt_map = {m: NodeRuntimeState(status=session.get_task_status(m)) for m in enabled_modes}
    next_task = planner.select_next_task(enabled_modes, rt_map)
    if next_task:
        logger.info("Top planned task: %s (score=%.2f, reason=%s)", next_task.mode, next_task.score, next_task.reason)
    else:
        logger.info("No pending tasks remaining for cycle %s.", session.state["server_cycle_id"])

    gm = GlobalHotkeyManager()
    gm.unregister_all()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NIKKE PC Automation")
    parser.add_argument("--profile", default="default_daily", help="Profile name in config/profiles/")
    parser.add_argument("--dry-run", action="store_true", help="Force dry-run mode (no real clicks)")
    parser.add_argument("--force-recheck", action="store_true", help="Re-evaluate completed/blocked tasks")
    args = parser.parse_args()
    return build_runtime(
        profile_name=args.profile,
        dry_run_override=True if args.dry_run else None,
        force_recheck=args.force_recheck,
    )


if __name__ == "__main__":
    raise SystemExit(main())

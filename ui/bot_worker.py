"""Background FlowEngine worker and thread-safe telemetry event model."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from core.config_loader import ConfigManager
from core.flow_engine import BackendAdapter, FlowEngine
from core.game_manager import GameManager
from core.paths import ensure_user_data_seeded

DATA_ROOT = ensure_user_data_seeded()


@dataclass
class TelemetryEvent:
    """Thread-safe message pushed from BotWorker to GUI Dashboard."""

    kind: str  # "STATE", "LOG", "RULES", "HEARTBEAT"
    payload: dict[str, Any] = field(default_factory=dict)


class BotWorker(threading.Thread):
    """Background worker running FlowEngine for the selected game."""

    def __init__(
        self,
        cmd_queue: queue.Queue[str],
        telemetry_queue: queue.Queue[TelemetryEvent],
        game_id: str,
    ) -> None:
        super().__init__(daemon=True)
        self.cmd_queue = cmd_queue
        self.telemetry_queue = telemetry_queue
        self.game_id = game_id
        self._running = True
        self._paused = False
        self._stop_after_step = False
        self.bot_status = "IDLE"

    def _emit_log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.telemetry_queue.put(TelemetryEvent("LOG", {"time": ts, "level": level, "message": message}))

    def _emit_state(self, game_id: str, state: str, elapsed: float, last_action: str) -> None:
        self.telemetry_queue.put(
            TelemetryEvent(
                "STATE",
                {
                    "bot_status": self.bot_status,
                    "game_id": game_id,
                    "state": state,
                    "elapsed": elapsed,
                    "last_action": last_action,
                },
            )
        )

    def run(self) -> None:
        cfg = ConfigManager(DATA_ROOT)
        settings = cfg.load_settings()
        gm = GameManager(DATA_ROOT)
        game = gm.load_game(self.game_id)
        selectors = gm.load_selectors(self.game_id)
        flow_data = gm.load_flow(self.game_id)
        dry_run = bool(settings["safety"].get("dry_run", True))

        backend = BackendAdapter(
            game,
            dry_run=dry_run,
            click_delay_range_ms=tuple(settings["safety"].get("click_delay_range_ms", [80, 180])),
        )
        engine = FlowEngine(game, selectors, flow_data, backend=backend)
        pause_ev = threading.Event()
        stop_ev = threading.Event()

        self.bot_status = "RUNNING"
        self._emit_log("INFO", f"Started '{game.display_name}' ({game.backend}, dry_run={dry_run}).")
        started = time.monotonic()

        def _on_tick(outcome: Any) -> None:
            while True:
                try:
                    cmd = self.cmd_queue.get_nowait()
                except queue.Empty:
                    break
                if cmd == "PAUSE":
                    self._paused = True
                    pause_ev.set()
                    self.bot_status = "PAUSED"
                    self._emit_log("WARN", "Paused by user.")
                elif cmd == "RESUME":
                    self._paused = False
                    pause_ev.clear()
                    self.bot_status = "RUNNING"
                    self._emit_log("INFO", "Resumed.")
                elif cmd == "STOP_AFTER_STEP":
                    self._stop_after_step = True
                    self._emit_log("INFO", "Stopping after current step.")
                elif cmd == "EMERGENCY_STOP":
                    self._running = False
                    stop_ev.set()
                    pause_ev.clear()
                    self.bot_status = "SAFE_HALTED"
                    self._emit_log("ERROR", "EMERGENCY STOP triggered! Halted immediately.")

            act = outcome.matched_rule_id or "scanning"
            self._emit_state(game.game_id, game.backend.upper(), time.monotonic() - started, act)
            if outcome.matched_rule_id:
                self._emit_log("INFO", f"Rule '{outcome.matched_rule_name}' executed ({outcome.actions_executed} actions).")
            if self._stop_after_step or stop_ev.is_set():
                stop_ev.set()

        try:
            engine.run_loop(poll_interval_sec=0.5, pause_event=pause_ev, stop_event=stop_ev, on_tick=_on_tick)
        except Exception as exc:
            self._emit_log("ERROR", f"Flow error: {exc}")

        if self.bot_status != "SAFE_HALTED":
            self.bot_status = "IDLE"
        self._emit_state(game.game_id, self.bot_status, time.monotonic() - started, "stopped")

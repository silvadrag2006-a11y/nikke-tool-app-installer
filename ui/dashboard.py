"""Modern Dark-Themed Desktop Dashboard for NIKKE PC Automation (Queue-decoupled)."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.adb_backend import AdbBackend
from core.capture.window_capture import WindowCapturer, normalize_resolution
from core.config_loader import ConfigManager
from core.flow_engine import BackendAdapter, FlowEngine
from core.game_manager import GameManager
from core.input.controller import is_running_as_admin
from core.paths import ensure_user_data_seeded, get_data_root, is_frozen
from core.runner import LiveRunner
from core.scheduler.planner import DependencyPlanner, NodeRuntimeState
from core.scheduler.session_state import SessionStateManager
from core.squad_advisor import SquadAdvisor
from core.state_machine.base import MachineStatus
from core.updater import check_for_update, download_and_launch_installer
from core.version import APP_VERSION

DATA_ROOT = ensure_user_data_seeded()

# Modern Slate Dark Theme Tokens
COLORS = {
    "bg": "#0B1120",
    "card": "#111827",
    "panel": "#1E293B",
    "border": "#334155",
    "fg": "#F8FAFC",
    "muted": "#94A3B8",
    "accent": "#38BDF8",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
}


@dataclass
class TelemetryEvent:
    """Thread-safe message pushed from BotWorker to GUI Dashboard."""

    kind: str  # "STATE", "LOG", "QUEUE", "FRAME", "HEARTBEAT"
    payload: dict[str, Any] = field(default_factory=dict)


class BotWorker(threading.Thread):
    """Background worker thread decoupled from Tkinter UI via command & telemetry queues."""

    def __init__(
        self,
        cmd_queue: queue.Queue[str],
        telemetry_queue: queue.Queue[TelemetryEvent],
        profile_name: str,
        game_id: str | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.cmd_queue = cmd_queue
        self.telemetry_queue = telemetry_queue
        self.profile_name = profile_name
        self.game_id = game_id
        self._running = True
        self._paused = False
        self._stop_after_step = False
        self.bot_status = "IDLE"

    def _emit_log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.telemetry_queue.put(
            TelemetryEvent("LOG", {"time": ts, "level": level, "message": message})
        )

    def _emit_state(self, mode: str, state: str, elapsed: float, last_action: str, retries: int = 0) -> None:
        self.telemetry_queue.put(
            TelemetryEvent(
                "STATE",
                {
                    "bot_status": self.bot_status,
                    "mode": mode,
                    "state": state,
                    "elapsed": elapsed,
                    "last_action": last_action,
                    "retries": retries,
                },
            )
        )

    def run(self) -> None:
        cfg = ConfigManager(DATA_ROOT)
        settings = cfg.load_settings()
        selectors = cfg.load_selectors_roi()
        hotkeys_cfg = cfg.load_hotkeys()
        profile = cfg.load_profile(self.profile_name)
        planner = DependencyPlanner.from_file(DATA_ROOT / "data" / "unlock_dependency_graph.json")
        session = SessionStateManager(
            state_path=DATA_ROOT / "logs" / "session_state.json",
            summaries_dir=DATA_ROOT / "logs" / "summaries",
            profile_name=profile["profile_name"],
            server_reset_hour_utc=int(settings["runtime"]["server_reset_hour_utc"]),
        )
        session.load_or_reset()

        if self.game_id and self.game_id != "legacy_nikke_daily":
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
            self._emit_log("INFO", f"Started Universal Flow '{game.display_name}' ({game.backend}, dry_run={dry_run}).")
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
                    elif cmd == "RESUME":
                        self._paused = False
                        pause_ev.clear()
                        self.bot_status = "RUNNING"
                    elif cmd in ("STOP_AFTER_STEP", "EMERGENCY_STOP"):
                        self._running = False
                        stop_ev.set()
                        pause_ev.clear()
                        self.bot_status = "SAFE_HALTED" if cmd == "EMERGENCY_STOP" else "IDLE"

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
            self.bot_status = "IDLE"
            self._emit_state(game.game_id, "IDLE", 0.0, "flow_stopped")
            return

        runner = LiveRunner(DATA_ROOT, settings, selectors, hotkeys_cfg)
        pause_ev = threading.Event()
        stop_ev = threading.Event()

        self.bot_status = "RUNNING"
        self._emit_log("INFO", f"Started worker with profile '{self.profile_name}' (dry_run={settings['safety'].get('dry_run', True)}).")

        enabled = [t["mode"] for t in profile["tasks"] if t.get("enabled", True)]
        step_started = time.monotonic()

        def _drain_cmds() -> None:
            while True:
                try:
                    cmd = self.cmd_queue.get_nowait()
                except queue.Empty:
                    break
                if cmd == "PAUSE":
                    self._paused = True
                    pause_ev.set()
                    self.bot_status = "PAUSED"
                    self._emit_log("WARN", "Bot paused by user.")
                elif cmd == "RESUME":
                    self._paused = False
                    pause_ev.clear()
                    self.bot_status = "RUNNING"
                    self._emit_log("INFO", "Bot resumed.")
                elif cmd == "STOP_AFTER_STEP":
                    self._stop_after_step = True
                    self._emit_log("INFO", "Will stop cleanly after current task.")
                elif cmd == "EMERGENCY_STOP":
                    self.bot_status = "SAFE_HALTED"
                    self._running = False
                    stop_ev.set()
                    pause_ev.clear()
                    self._emit_log("ERROR", "EMERGENCY STOP triggered! Halted immediately.")
                    self._emit_state("-", "SAFE_HALTED", 0.0, "emergency_stop", 0)

        while self._running:
            _drain_cmds()
            if not self._running:
                break

            if self._paused:
                self._emit_state("paused", "PAUSED", time.monotonic() - step_started, "waiting_resume")
                time.sleep(0.25)
                continue

            rt_map = {m: NodeRuntimeState(status=session.get_task_status(m)) for m in enabled}
            queue_rows = []
            for t in profile["tasks"]:
                m = t["mode"]
                st = session.get_task_status(m) if t.get("enabled", True) else "DISABLED"
                sc = planner.score_node(m, rt_map) if t.get("enabled", True) else 0.0
                queue_rows.append({"mode": m, "priority": t["priority"], "status": st, "score": f"{sc:.1f}"})
            self.telemetry_queue.put(TelemetryEvent("QUEUE", {"rows": queue_rows}))

            nxt = planner.select_next_task(enabled, rt_map)
            if nxt is None:
                self.bot_status = "IDLE"
                self._emit_log("INFO", "All enabled tasks complete for current cycle. Entering idle.")
                self._emit_state("idle", "ALL_DONE", 0.0, "cycle_complete")
                break

            self._emit_log("INFO", f"Running mode '{nxt.mode}' ({nxt.reason})...")
            try:
                status = runner.run_mode(
                    nxt.mode,
                    pause_event=pause_ev,
                    stop_event=stop_ev,
                    on_step=lambda m, st, act: (
                        _drain_cmds(),
                        self._emit_state(m, st, time.monotonic() - step_started, act),
                    ),
                )
                mapped = "COMPLETED" if status == MachineStatus.COMPLETED else status.value
                session.update_task(nxt.mode, mapped, notes=f"Run -> {status.value}")
                self._emit_log("INFO", f"Mode '{nxt.mode}' finished with status: {mapped}.")
                if status == MachineStatus.SAFE_HALTED:
                    self.bot_status = "SAFE_HALTED"
                    self._emit_log("ERROR", "Halting worker due to SAFE_HALTED.")
                    break
            except Exception as exc:
                session.update_task(nxt.mode, "FAILED_ERROR", cooldown_sec=900, notes=str(exc))
                self._emit_log("ERROR", f"Mode '{nxt.mode}' error: {exc}")

            if self._stop_after_step:
                self.bot_status = "IDLE"
                self._emit_log("INFO", "Stopped cleanly after step as requested.")
                self._emit_state("idle", "STOPPED", 0.0, "stop_after_step")
                break

            time.sleep(0.4)


class DashboardApp:
    """Modern dark-mode Desktop GUI for controlling & monitoring NIKKE PC Automation."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Universal Game Automation Studio")
        self.root.geometry("1260x780")
        self.root.minsize(960, 660)
        self.root.configure(bg=COLORS["bg"])

        self.cfg = ConfigManager(DATA_ROOT)
        self.settings = self.cfg.load_settings()
        icon_path = DATA_ROOT / "assets" / "app_icon.ico"
        if icon_path.exists():
            try:
                self.root.iconbitmap(str(icon_path))
            except Exception:
                pass
        self.cmd_queue: queue.Queue[str] = queue.Queue()
        self.telemetry_queue: queue.Queue[TelemetryEvent] = queue.Queue()
        self.worker: BotWorker | None = None
        self.live_preview_enabled = tk.BooleanVar(value=False)
        self.log_filter_var = tk.StringVar(value="ALL")
        self.log_buffer: list[tuple[str, str, str]] = []
        self.mini_photo: ImageTk.PhotoImage | None = None

        self.capturer = WindowCapturer(
            title_pattern=self.settings["window"]["title_pattern"],
            target_width=int(self.settings["window"]["target_resolution"]["width"]),
            target_height=int(self.settings["window"]["target_resolution"]["height"]),
        )

        self._apply_styles()
        self._build_layout()
        self._refresh_games()
        self._refresh_profiles()
        self._refresh_incidents()
        self._check_window_badge()
        self.root.after(180, self._poll_telemetry)

    def _apply_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=COLORS["bg"], foreground=COLORS["fg"], font=("Segoe UI", 9))
        style.configure("Card.TFrame", background=COLORS["card"])
        style.configure("Panel.TFrame", background=COLORS["panel"])
        style.configure("TLabel", background=COLORS["card"], foreground=COLORS["fg"])
        style.configure("Muted.TLabel", background=COLORS["card"], foreground=COLORS["muted"], font=("Segoe UI", 8))
        style.configure("Header.TLabel", background=COLORS["card"], foreground=COLORS["accent"], font=("Segoe UI", 10, "bold"))
        style.configure("TButton", background=COLORS["panel"], foreground=COLORS["fg"], padding=(10, 5), borderwidth=1, relief="flat")
        style.map(
            "TButton",
            background=[("active", "#334155"), ("pressed", "#475569")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["panel"],
            background=COLORS["panel"],
            foreground=COLORS["fg"],
            arrowcolor=COLORS["accent"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["panel"],
            darkcolor=COLORS["panel"],
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["panel"])],
            foreground=[("readonly", COLORS["fg"])],
            selectbackground=[("readonly", COLORS["accent"])],
            selectforeground=[("readonly", "#0B1120")],
        )
        style.configure(
            "TCheckbutton",
            background=COLORS["card"],
            foreground=COLORS["fg"],
            indicatorcolor=COLORS["panel"],
        )
        style.map(
            "TCheckbutton",
            background=[("active", COLORS["card"])],
            foreground=[("active", "#FFFFFF")],
            indicatorcolor=[("selected", COLORS["accent"])],
        )
        style.configure("Treeview", background=COLORS["panel"], foreground=COLORS["fg"], fieldbackground=COLORS["panel"], rowheight=26, borderwidth=0)
        style.map("Treeview", background=[("selected", "#0284C7")], foreground=[("selected", "#FFFFFF")])
        style.configure("Treeview.Heading", background=COLORS["card"], foreground=COLORS["accent"], font=("Segoe UI", 9, "bold"))
        style.configure("Vertical.TScrollbar", background=COLORS["panel"], troughcolor=COLORS["card"], arrowcolor=COLORS["muted"])

    def _build_layout(self) -> None:
        # 1. Top Bar (2 responsive rows so controls never clip on smaller windows)
        top = tk.Frame(self.root, bg=COLORS["card"], padx=12, pady=8, highlightbackground=COLORS["border"], highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        top_row1 = tk.Frame(top, bg=COLORS["card"])
        top_row1.pack(fill=tk.X, pady=(0, 6))
        tk.Label(top_row1, text="GAME AUTO STUDIO", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 12, "bold")).pack(side=tk.LEFT, padx=(0, 12))
        tk.Label(top_row1, text="Game:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        self.game_var = tk.StringVar(value="template_pc_game")
        self.game_combo = ttk.Combobox(top_row1, textvariable=self.game_var, state="readonly", width=20)
        self.game_combo.pack(side=tk.LEFT, padx=(4, 10))
        tk.Label(top_row1, text="Profile:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        self.profile_var = tk.StringVar(value="default_daily")
        self.profile_combo = ttk.Combobox(top_row1, textvariable=self.profile_var, state="readonly", width=15)
        self.profile_combo.pack(side=tk.LEFT, padx=(4, 10))

        self.badge_gem = self._make_badge(top_row1, "GEM GUARD: LOCKED", COLORS["green"], "#052E16")
        self.badge_gem.pack(side=tk.RIGHT, padx=4)
        self.badge_win = self._make_badge(top_row1, "WIN: CHECKING", COLORS["amber"], "#451A03")
        self.badge_win.pack(side=tk.RIGHT, padx=4)
        self.badge_bot = self._make_badge(top_row1, "BOT: IDLE", COLORS["panel"], COLORS["fg"])
        self.badge_bot.pack(side=tk.RIGHT, padx=4)

        top_row2 = tk.Frame(top, bg=COLORS["card"])
        top_row2.pack(fill=tk.X)
        self._make_btn(top_row2, "▶ Start", COLORS["green"], "#052E16", self._start_worker).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(top_row2, "⏸ Pause/Resume", COLORS["amber"], "#451A03", self._toggle_pause).pack(side=tk.LEFT, padx=4)
        self._make_btn(top_row2, "⏹ Stop After Step", COLORS["panel"], COLORS["fg"], lambda: self.cmd_queue.put("STOP_AFTER_STEP")).pack(side=tk.LEFT, padx=4)
        self._make_btn(top_row2, "🔄 Reset Day", COLORS["panel"], COLORS["accent"], self._reset_session_day).pack(side=tk.LEFT, padx=4)
        self._make_btn(top_row2, "⛔ EMERGENCY STOP (F8)", COLORS["red"], "#FFFFFF", lambda: self.cmd_queue.put("EMERGENCY_STOP")).pack(side=tk.RIGHT)

        # 2. Main Split Body (symmetric 50/50 responsive grid)
        body = tk.Frame(self.root, bg=COLORS["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        body.columnconfigure(0, weight=1, uniform="col")
        body.columnconfigure(1, weight=1, uniform="col")
        body.rowconfigure(0, weight=1)

        # Left Column: Active State + Task Queue
        left = tk.Frame(body, bg=COLORS["bg"])
        left.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 6))

        state_card = tk.Frame(left, bg=COLORS["card"], padx=12, pady=10, highlightbackground=COLORS["border"], highlightthickness=1)
        state_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(state_card, text="ACTIVE STATE & WATCHDOG", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        self.lbl_state_info = tk.Label(
            state_card,
            text="Mode: -  |  State: IDLE  |  Elapsed: 0.0s\nLast Action: -  |  Watchdog Retries: 0 / 3",
            bg=COLORS["card"],
            fg=COLORS["fg"],
            justify=tk.LEFT,
            font=("Consolas", 9),
        )
        self.lbl_state_info.pack(anchor=tk.W, pady=(6, 0))

        queue_card = tk.Frame(left, bg=COLORS["card"], padx=12, pady=10, highlightbackground=COLORS["border"], highlightthickness=1)
        queue_card.pack(fill=tk.BOTH, expand=True)
        tk.Label(queue_card, text="PRIORITY TASK QUEUE", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 6))
        q_wrap = tk.Frame(queue_card, bg=COLORS["card"])
        q_wrap.pack(fill=tk.BOTH, expand=True)
        self.queue_tree = ttk.Treeview(q_wrap, columns=("mode", "prio", "status", "score"), show="headings")
        for col, title, w in [("mode", "Mode", 140), ("prio", "Priority", 65), ("status", "Status", 130), ("score", "Score", 70)]:
            self.queue_tree.heading(col, text=title)
            self.queue_tree.column(col, width=w, minwidth=55, anchor=tk.W)
        q_scroll = ttk.Scrollbar(q_wrap, orient=tk.VERTICAL, command=self.queue_tree.yview)
        self.queue_tree.configure(yscrollcommand=q_scroll.set)
        self.queue_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        q_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Right Column: Live Mini-View + Log Stream + Incidents
        right = tk.Frame(body, bg=COLORS["bg"])
        right.grid(row=0, column=1, sticky=tk.NSEW, padx=(6, 0))

        preview_card = tk.Frame(right, bg=COLORS["card"], padx=12, pady=8, highlightbackground=COLORS["border"], highlightthickness=1)
        preview_card.pack(fill=tk.X, pady=(0, 8))
        p_hdr = tk.Frame(preview_card, bg=COLORS["card"])
        p_hdr.pack(fill=tk.X)
        tk.Label(p_hdr, text="LIVE MINI-VIEW (16:9)", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Checkbutton(p_hdr, text="Enable Preview", variable=self.live_preview_enabled).pack(side=tk.RIGHT)
        self.preview_canvas = tk.Canvas(preview_card, width=352, height=198, bg="#050810", highlightthickness=0)
        self.preview_canvas.pack(pady=(6, 2))

        log_card = tk.Frame(right, bg=COLORS["card"], padx=12, pady=8, highlightbackground=COLORS["border"], highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        l_hdr = tk.Frame(log_card, bg=COLORS["card"])
        l_hdr.pack(fill=tk.X, pady=(0, 4))
        tk.Label(l_hdr, text="LIVE LOG STREAM", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        log_cmb = ttk.Combobox(l_hdr, textvariable=self.log_filter_var, values=["ALL", "INFO", "WARN", "ERROR"], state="readonly", width=8)
        log_cmb.pack(side=tk.RIGHT)
        log_cmb.bind("<<ComboboxSelected>>", lambda _e: self._render_logs())
        l_wrap = tk.Frame(log_card, bg=COLORS["card"])
        l_wrap.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(l_wrap, height=7, bg="#050810", fg=COLORS["fg"], font=("Consolas", 8), borderwidth=0, wrap=tk.WORD, state=tk.DISABLED)
        l_scroll = ttk.Scrollbar(l_wrap, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=l_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        l_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        inc_card = tk.Frame(right, bg=COLORS["card"], padx=12, pady=8, highlightbackground=COLORS["border"], highlightthickness=1)
        inc_card.pack(fill=tk.X)
        i_hdr = tk.Frame(inc_card, bg=COLORS["card"])
        i_hdr.pack(fill=tk.X)
        tk.Label(i_hdr, text="RECENT INCIDENTS", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Button(i_hdr, text="Open Folder", command=self._open_selected_incident).pack(side=tk.RIGHT)
        self.incident_list = tk.Listbox(inc_card, height=4, bg="#050810", fg="#FBBF24", font=("Consolas", 8), borderwidth=0)
        self.incident_list.pack(fill=tk.X, pady=(4, 0))

        # 3. Bottom Quick Tools Bar
        bottom = tk.Frame(self.root, bg=COLORS["card"], padx=14, pady=8, highlightbackground=COLORS["border"], highlightthickness=1)
        bottom.pack(fill=tk.X, padx=10, pady=(4, 10))
        ttk.Button(bottom, text="🎯 ROI Calibrator", command=lambda: self._launch_tool("tools/roi_calibrator.py")).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="✂️ Asset Cropper", command=lambda: self._launch_tool("tools/asset_cropper.py")).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="➕ New Game", command=self._open_new_game_modal).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="📜 Flow Editor", command=self._open_flow_editor).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="⚙ Profile Manager", command=self._open_profile_manager).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="🛡 Squad Advisor", command=self._open_squad_advisor).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text=f"🔄 Check Update (v{APP_VERSION})", command=self._check_updates).pack(side=tk.LEFT, padx=4)
        dry_lbl = "DRY-RUN: ON (Safe)" if self.settings["safety"].get("dry_run", True) else "DRY-RUN: OFF (LIVE)"
        if not self.settings["safety"].get("dry_run", True) and not is_running_as_admin():
            dry_lbl += " | ⚠ RUN AS ADMIN FOR NIKKE"
        tk.Label(bottom, text=dry_lbl, bg=COLORS["card"], fg=COLORS["green"] if self.settings["safety"].get("dry_run", True) else COLORS["red"], font=("Segoe UI", 9, "bold")).pack(side=tk.RIGHT)

    @staticmethod
    def _make_btn(parent: tk.Widget, text: str, bg: str, fg: str, cmd: Any) -> tk.Button:
        return tk.Button(parent, text=text, bg=bg, fg=fg, activebackground=bg, relief=tk.FLAT, padx=10, pady=4, font=("Segoe UI", 9, "bold"), cursor="hand2", command=cmd)

    @staticmethod
    def _make_badge(parent: tk.Widget, text: str, bg: str, fg: str = "#0B1120") -> tk.Label:
        return tk.Label(parent, text=text, bg=bg, fg=fg, padx=8, pady=3, font=("Segoe UI", 8, "bold"))

    def _refresh_games(self) -> None:
        gm = GameManager(DATA_ROOT)
        game_ids = [g.game_id for g in gm.list_games()] + ["legacy_nikke_daily"]
        self.game_combo["values"] = game_ids
        if game_ids and self.game_var.get() not in game_ids:
            self.game_var.set(game_ids[0])

    def _refresh_profiles(self) -> None:
        pdir = DATA_ROOT / "config" / "profiles"
        names = [p.stem for p in sorted(pdir.glob("*.json"))]
        self.profile_combo["values"] = names
        if names and self.profile_var.get() not in names:
            self.profile_var.set(names[0])

    def _refresh_incidents(self) -> None:
        self.incident_list.delete(0, tk.END)
        idir = DATA_ROOT / "logs" / "incidents"
        if idir.exists():
            dirs = sorted((d.name for d in idir.iterdir() if d.is_dir()), reverse=True)[:10]
            for d in dirs:
                self.incident_list.insert(tk.END, d)

    def _check_window_badge(self) -> None:
        try:
            geom = self.capturer.refresh_window()
            self.badge_win.config(text=f"WIN: {geom.client_width}x{geom.client_height}", bg=COLORS["green"])
            if self.live_preview_enabled.get():
                frame = self.capturer.grab_frame(timeout_sec=1.0)
                rgb = cv2.cvtColor(normalize_resolution(frame, 384, 216), cv2.COLOR_BGR2RGB)
                self.mini_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.preview_canvas.delete("all")
                self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.mini_photo)
        except Exception:
            self.badge_win.config(text="WIN: NOT FOUND", bg=COLORS["amber"])
        self.root.after(1500, self._check_window_badge)

    def _start_worker(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.worker = BotWorker(self.cmd_queue, self.telemetry_queue, self.profile_var.get(), game_id=self.game_var.get())
        self.worker.start()

    def _toggle_pause(self) -> None:
        if not self.worker or not self.worker.is_alive():
            return
        self.cmd_queue.put("RESUME" if self.worker.bot_status == "PAUSED" else "PAUSE")

    def _reset_session_day(self) -> None:
        state_file = DATA_ROOT / "logs" / "session_state.json"
        if state_file.exists():
            state_file.unlink()
        self.queue_tree.delete(*self.queue_tree.get_children())
        self.log_buffer.append((datetime.now().strftime("%H:%M:%S"), "INFO", "Session state reset! All tasks are PENDING."))
        self._render_logs()

    def _poll_telemetry(self) -> None:
        while True:
            try:
                ev = self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
            if ev.kind == "STATE":
                p = ev.payload
                status = p["bot_status"]
                if status == "RUNNING":
                    badge_col, badge_fg = COLORS["green"], "#052E16"
                elif status == "PAUSED":
                    badge_col, badge_fg = COLORS["amber"], "#451A03"
                elif status == "SAFE_HALTED":
                    badge_col, badge_fg = COLORS["red"], "#FFFFFF"
                else:
                    badge_col, badge_fg = COLORS["panel"], COLORS["fg"]
                self.badge_bot.config(text=f"BOT: {status}", bg=badge_col, fg=badge_fg)
                self.lbl_state_info.config(
                    text=f"Mode: {p['mode']}  |  State: {p['state']}  |  Elapsed: {p['elapsed']:.1f}s\nLast Action: {p['last_action']}  |  Watchdog Retries: {p['retries']} / 3"
                )
            elif ev.kind == "QUEUE":
                self.queue_tree.delete(*self.queue_tree.get_children())
                for row in ev.payload["rows"]:
                    self.queue_tree.insert("", tk.END, values=(row["mode"], row["priority"], row["status"], row["score"]))
            elif ev.kind == "LOG":
                p = ev.payload
                self.log_buffer.append((p["time"], p["level"], p["message"]))
                self._render_logs()
        self.root.after(180, self._poll_telemetry)

    def _render_logs(self) -> None:
        flt = self.log_filter_var.get()
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        for ts, lvl, msg in self.log_buffer[-120:]:
            if flt != "ALL" and lvl != flt:
                continue
            self.log_text.insert(tk.END, f"[{ts}] [{lvl}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _open_selected_incident(self) -> None:
        sel = self.incident_list.curselection()
        if not sel:
            return
        folder = DATA_ROOT / "logs" / "incidents" / self.incident_list.get(sel[0])
        if folder.exists():
            os.startfile(str(folder))  # noqa: S606 - local directory open

    def _launch_tool(self, rel_path: str) -> None:
        if is_frozen():
            tool_name = Path(rel_path).stem
            subprocess.Popen([sys.executable, "--tool", tool_name])
        else:
            subprocess.Popen([sys.executable, str(ROOT_DIR / rel_path)], cwd=str(ROOT_DIR))

    def _open_profile_manager(self) -> None:
        pname = self.profile_var.get()
        profile = self.cfg.load_profile(pname)
        win = tk.Toplevel(self.root)
        win.title(f"Profile Manager — {pname}")
        win.configure(bg=COLORS["card"])
        vars_map: dict[str, tk.BooleanVar] = {}
        for idx, t in enumerate(profile["tasks"]):
            v = tk.BooleanVar(value=bool(t.get("enabled", True)))
            vars_map[t["mode"]] = v
            ttk.Checkbutton(win, text=f"{t['priority']}. {t['mode']}", variable=v).grid(row=idx, column=0, sticky=tk.W, padx=14, pady=4)

        def _save() -> None:
            for t in profile["tasks"]:
                t["enabled"] = vars_map[t["mode"]].get()
            out = DATA_ROOT / "config" / "profiles" / f"{pname}.json"
            out.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
            win.destroy()
            messagebox.showinfo("Saved", f"Updated {out.name}")

        ttk.Button(win, text="Save Profile", command=_save).grid(row=len(profile["tasks"]) + 1, column=0, pady=10)

    def _open_squad_advisor(self) -> None:
        advisor = SquadAdvisor.from_files(
            DATA_ROOT / "data" / "nikke_alias_map.json",
            DATA_ROOT / "data" / "community_comps.json",
        )
        win = tk.Toplevel(self.root)
        win.title("Squad Advisor (Suggest-Only)")
        win.configure(bg=COLORS["card"])
        tk.Label(win, text="Owned Nikkes (comma-separated, aliases supported):", bg=COLORS["card"], fg=COLORS["fg"]).pack(anchor=tk.W, padx=12, pady=(10, 4))
        roster_var = tk.StringVar(value="liter, crown, rh, sbs, naga")
        ttk.Entry(win, textvariable=roster_var, width=60).pack(padx=12, pady=4)
        out_lbl = tk.Label(win, text="", bg=COLORS["panel"], fg=COLORS["fg"], justify=tk.LEFT, padx=10, pady=8)
        out_lbl.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        def _run() -> None:
            owned = {x.strip() for x in roster_var.get().split(",") if x.strip()}
            recs = advisor.recommend(owned, mode="campaign")
            lines = [f"[{r.match_tier.value}] {r.title} -> {', '.join(r.resolved_nikkes)} (burst_ok={r.burst_valid})" for r in recs]
            out_lbl.config(text="\n".join(lines) or "No recommendations.")

        ttk.Button(win, text="Analyze Roster", command=_run).pack(pady=(0, 10))
        _run()

    def _open_new_game_modal(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Add New Game Workspace")
        win.configure(bg=COLORS["card"])

        id_var = tk.StringVar(value="my_game")
        name_var = tk.StringVar(value="My Game")
        backend_var = tk.StringVar(value="pc_wgc")
        target_var = tk.StringVar(value="^MyGame$")

        fields = [
            ("Game ID (slug):", id_var),
            ("Display Name:", name_var),
            ("Window Regex / ADB Serial:", target_var),
        ]
        for row_idx, (lbl, var) in enumerate(fields):
            tk.Label(win, text=lbl, bg=COLORS["card"], fg=COLORS["fg"]).grid(row=row_idx, column=0, sticky=tk.W, padx=12, pady=4)
            ttk.Entry(win, textvariable=var, width=30).grid(row=row_idx, column=1, padx=12, pady=4)

        tk.Label(win, text="Backend:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=3, column=0, sticky=tk.W, padx=12, pady=4)
        ttk.Combobox(win, textvariable=backend_var, values=["pc_wgc", "adb"], state="readonly", width=28).grid(row=3, column=1, padx=12, pady=4)

        def _create() -> None:
            try:
                gm = GameManager(DATA_ROOT)
                b = backend_var.get()
                g = gm.create_game(
                    game_id=id_var.get(),
                    display_name=name_var.get(),
                    backend=b,
                    window_title_pattern=target_var.get() if b == "pc_wgc" else "",
                    adb_serial=target_var.get() if b == "adb" else "",
                )
                self._refresh_games()
                self.game_var.set(g.game_id)
                win.destroy()
                messagebox.showinfo("Created", f"Created game '{g.display_name}' in games/{g.game_id}/")
            except Exception as exc:
                messagebox.showerror("Error", str(exc))

        ttk.Button(win, text="Create Game", command=_create).grid(row=4, column=0, columnspan=2, pady=10)

    def _open_flow_editor(self) -> None:
        gid = self.game_var.get()
        if gid == "legacy_nikke_daily":
            messagebox.showinfo("Legacy Mode", "Select a game in games/ to edit its flow.json.")
            return
        gm = GameManager(DATA_ROOT)
        flow = gm.load_flow(gid)
        win = tk.Toplevel(self.root)
        win.title(f"Flow Editor — {gid}")
        win.configure(bg=COLORS["card"])

        txt = tk.Text(win, width=74, height=24, bg="#050810", fg=COLORS["fg"], font=("Consolas", 9))
        txt.pack(padx=12, pady=8, fill=tk.BOTH, expand=True)
        txt.insert("1.0", json.dumps(flow, ensure_ascii=False, indent=2))

        def _save() -> None:
            try:
                parsed = json.loads(txt.get("1.0", tk.END))
                gm.save_flow(gid, parsed)
                win.destroy()
                messagebox.showinfo("Saved", f"Saved flow.json for {gid}")
            except Exception as exc:
                messagebox.showerror("Invalid JSON", str(exc))

        ttk.Button(win, text="Save flow.json", command=_save).pack(pady=(0, 10))

    def _check_updates(self) -> None:
        def _bg() -> None:
            try:
                info = check_for_update()
                if info.available and info.installer_url:
                    def _prompt() -> None:
                        if messagebox.askyesno(
                            "Update Available",
                            f"New version v{info.latest_version} available (current v{info.current_version}).\nDownload & upgrade now?",
                        ):
                            download_and_launch_installer(info.installer_url, silent_upgrade=True)
                    self.root.after(0, _prompt)
                else:
                    self.root.after(
                        0,
                        lambda: messagebox.showinfo("Up to Date", f"You are on the latest version (v{info.current_version})."),
                    )
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showwarning("Update Check Failed", str(exc)))

        threading.Thread(target=_bg, daemon=True).start()


def main() -> int:
    root = tk.Tk()
    DashboardApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

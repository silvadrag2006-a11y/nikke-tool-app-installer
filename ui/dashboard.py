"""Universal Game Automation Studio — Modern Dark-Themed Desktop Dashboard."""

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
from PIL import Image, ImageTk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.adb_backend import AdbBackend
from core.capture.window_capture import WindowCapturer, find_window, normalize_resolution
from core.config_loader import ConfigManager
from core.flow_engine import BackendAdapter, FlowEngine
from core.game_manager import GameManager
from core.input.controller import is_running_as_admin
from core.paths import ensure_user_data_seeded, is_frozen
from core.updater import check_for_update, download_and_launch_installer
from core.version import APP_NAME, APP_VERSION
from ui.db_viewer import build_database_viewer
from ui.window_embedder import WindowEmbedder

DATA_ROOT = ensure_user_data_seeded()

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


class DashboardApp:
    """Modern dark-mode Desktop GUI for Universal Game Automation Studio."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"{APP_NAME} v{APP_VERSION}")
        self.root.geometry("1460x800")
        self.root.minsize(980, 640)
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
        self.embedder = WindowEmbedder()
        self._explore_proc_holder: dict[str, subprocess.Popen[str] | None] = {"proc": None}
        self._ui_zoom = 1.15  # slightly larger default for crisp readability

        self._apply_styles()
        self._build_layout()
        self._apply_zoom(self._ui_zoom)
        self._refresh_games()
        self._refresh_incidents()
        self._check_target_badge()
        self.root.bind_all("<F8>", lambda _e: self._emergency_stop_all())
        self.root.bind_all("<Control-MouseWheel>", self._on_ctrl_wheel)
        self.root.protocol("WM_DELETE_WINDOW", self._on_app_close)
        self.root.after(180, self._poll_telemetry)

    def _apply_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=COLORS["bg"], foreground=COLORS["fg"], font=("Segoe UI", 9))
        style.configure("TLabel", background=COLORS["card"], foreground=COLORS["fg"])
        style.configure("TButton", background=COLORS["panel"], foreground=COLORS["fg"], padding=(10, 5), borderwidth=1, relief="flat")
        style.map(
            "TButton",
            background=[("active", "#334155"), ("pressed", "#475569")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "TEntry",
            fieldbackground=COLORS["panel"],
            foreground=COLORS["fg"],
            insertcolor=COLORS["fg"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["panel"],
            darkcolor=COLORS["panel"],
            padding=4,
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
            padding=3,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["panel"])],
            foreground=[("readonly", COLORS["fg"])],
            selectbackground=[("readonly", COLORS["accent"])],
            selectforeground=[("readonly", "#0B1120")],
        )
        self.root.option_add("*TCombobox*Listbox.background", COLORS["panel"])
        self.root.option_add("*TCombobox*Listbox.foreground", COLORS["fg"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", COLORS["accent"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#0B1120")

        style.configure("TCheckbutton", background=COLORS["card"], foreground=COLORS["fg"], indicatorcolor=COLORS["panel"])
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
        # Unified professional workspace: Left tabbed Game Viewport / DB Viewer + Right compact Sidebar.
        style = ttk.Style()
        style.configure("Dark.TNotebook", background=COLORS["bg"], borderwidth=0)
        style.configure("Dark.TNotebook.Tab", padding=(8, 4))

        shell = tk.Frame(self.root, bg=COLORS["bg"])
        shell.pack(fill=tk.BOTH, expand=True)

        # LEFT: Tabbed pane holding Live Embedded Game Viewport AND Interactive Database Viewer
        self.left_notebook = ttk.Notebook(shell, style="Dark.TNotebook")
        self.left_notebook.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 3), pady=6)

        tab_viewport = tk.Frame(self.left_notebook, bg="#03050A")
        self.left_notebook.add(tab_viewport, text="🎮 Game Viewport")

        self.viewport_host = tk.Frame(tab_viewport, bg="#03050A", highlightbackground=COLORS["border"], highlightthickness=1)
        self.viewport_host.pack(fill=tk.BOTH, expand=True)
        self.viewport_placeholder = tk.Label(
            self.viewport_host,
            text="GAME VIEWPORT\n\nBấm '📌 Embed Game' ở bên phải\nđể nhúng trực tiếp cửa sổ game vào đây\n(tự scale chuẩn 16:9 khi kéo/phóng to cửa sổ)",
            bg="#03050A",
            fg=COLORS["muted"],
            font=("Segoe UI", 11),
            justify=tk.CENTER,
        )
        self.viewport_placeholder.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.viewport_host.bind("<Configure>", self._on_viewport_resize)

        tab_db = tk.Frame(self.left_notebook, bg=COLORS["bg"])
        self.left_notebook.add(tab_db, text="📚 Database Viewer")
        self.db_viewer = build_database_viewer(tab_db, ROOT_DIR / "games" / "reverse_1999", COLORS)
        self.db_viewer.pack(fill=tk.BOTH, expand=True)

        # RIGHT: Compact Fixed-Width Control Sidebar (nothing clips, always readable)
        sidebar = tk.Frame(shell, bg=COLORS["bg"], width=470)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(3, 6), pady=6)
        sidebar.pack_propagate(False)

        # 1. Top Bar (compact 2-row header)
        top = tk.Frame(sidebar, bg=COLORS["card"], padx=10, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        top.pack(fill=tk.X, pady=(0, 4))

        top_row1 = tk.Frame(top, bg=COLORS["card"])
        top_row1.pack(fill=tk.X, pady=(0, 3))
        tk.Label(top_row1, text="GAME AUTO STUDIO", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        self.game_var = tk.StringVar(value="template_pc_game")
        self.game_combo = ttk.Combobox(top_row1, textvariable=self.game_var, state="readonly", width=20)
        self.game_combo.pack(side=tk.RIGHT)
        self.game_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_game_rules())

        badge_row = tk.Frame(top, bg=COLORS["card"])
        badge_row.pack(fill=tk.X, pady=(0, 4))
        self.badge_gem = self._make_badge(badge_row, "GEM GUARD", COLORS["green"], "#052E16")
        self.badge_gem.pack(side=tk.LEFT, padx=(0, 4))
        self.badge_win = self._make_badge(badge_row, "TARGET: CHECKING", COLORS["amber"], "#451A03")
        self.badge_win.pack(side=tk.LEFT, padx=4)
        self.badge_bot = self._make_badge(badge_row, "IDLE", COLORS["panel"], COLORS["fg"])
        self.badge_bot.pack(side=tk.RIGHT)

        top_row2 = tk.Frame(top, bg=COLORS["card"])
        top_row2.pack(fill=tk.X, pady=(0, 3))
        self._make_btn(top_row2, "▶ Start", COLORS["green"], "#052E16", self._start_worker).pack(side=tk.LEFT, padx=(0, 3))
        self._make_btn(top_row2, "⏸ Pause", COLORS["amber"], "#451A03", self._toggle_pause).pack(side=tk.LEFT, padx=2)
        self._make_btn(top_row2, "⏹ Stop", COLORS["panel"], COLORS["fg"], lambda: self.cmd_queue.put("STOP_AFTER_STEP")).pack(side=tk.LEFT, padx=2)
        self._make_btn(top_row2, "⛔ F8", COLORS["red"], "#FFFFFF", lambda: self.cmd_queue.put("EMERGENCY_STOP")).pack(side=tk.RIGHT)

        top_row3 = tk.Frame(top, bg=COLORS["card"])
        top_row3.pack(fill=tk.X)
        self._make_btn(top_row3, "📌 Embed Game", COLORS["accent"], "#082F49", self._embed_game_window).pack(side=tk.LEFT, padx=(0, 3))
        self._make_btn(top_row3, "↩ Detach", COLORS["panel"], COLORS["fg"], self._detach_game_window).pack(side=tk.LEFT, padx=2)
        self._make_btn(top_row3, "🖥 Snap 1v1", COLORS["panel"], COLORS["fg"], self._snap_1v1_layout).pack(side=tk.LEFT, padx=2)

        self.zoom_lbl = tk.Label(top_row3, text="115%", bg=COLORS["card"], fg=COLORS["muted"], font=("Segoe UI", 8, "bold"))
        self.zoom_lbl.pack(side=tk.RIGHT, padx=(2, 0))
        self._make_btn(top_row3, "A+", COLORS["panel"], COLORS["fg"], lambda: self._change_zoom(0.1)).pack(side=tk.RIGHT, padx=1)
        self._make_btn(top_row3, "A-", COLORS["panel"], COLORS["fg"], lambda: self._change_zoom(-0.1)).pack(side=tk.RIGHT, padx=1)

        # 2. Compact Status Strip
        state_card = tk.Frame(sidebar, bg=COLORS["card"], padx=10, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        state_card.pack(fill=tk.X, pady=(0, 4))
        self.lbl_state_info = tk.Label(
            state_card,
            text="Game: -  |  Backend: -  |  Elapsed: 0.0s\nLast Rule: -",
            bg=COLORS["card"],
            fg=COLORS["fg"],
            justify=tk.LEFT,
            font=("Consolas", 8),
        )
        self.lbl_state_info.pack(anchor=tk.W)

        # 3. Main Body: Tabbed Notebook (Auto-Explore inline inside sidebar — zero popup covering the game!)
        self.notebook = ttk.Notebook(sidebar, style="Dark.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 4))

        # Tab 1: Character Upgrade Planner (default — powered by Kornblume public JSON DB!)
        tab_plan = tk.Frame(self.notebook, bg=COLORS["bg"])
        self.notebook.add(tab_plan, text="🎯 Build Plan")
        self._build_upgrade_planner_tab(tab_plan)

        # Tab 2: Focused Goal-Route Explorer (clean, no legacy crew/summary clutter)
        tab_explore = tk.Frame(self.notebook, bg=COLORS["bg"])
        self.notebook.add(tab_explore, text="🤖 Explore")
        self._build_inline_explore_tab(tab_explore)

        # Tab 3: Flow Rules + Live Logs
        tab_main = tk.Frame(self.notebook, bg=COLORS["bg"])
        self.notebook.add(tab_main, text="📜 Rules")

        rules_card = tk.Frame(tab_main, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        rules_card.pack(fill=tk.BOTH, expand=True, pady=(4, 4))
        tk.Label(rules_card, text="FLOW RULES (flow.json)", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 4))
        r_wrap = tk.Frame(rules_card, bg=COLORS["card"])
        r_wrap.pack(fill=tk.BOTH, expand=True)
        self.rules_tree = ttk.Treeview(r_wrap, columns=("prio", "rule_id", "name", "enabled"), show="headings", height=10)
        for col, title, w, stretch in [
            ("prio", "Prio", 42, False),
            ("rule_id", "Rule ID", 150, False),
            ("name", "Description", 260, True),
            ("enabled", "On", 42, False),
        ]:
            self.rules_tree.heading(col, text=title)
            self.rules_tree.column(col, width=w, minwidth=36, stretch=stretch, anchor=tk.W)
        r_scroll = ttk.Scrollbar(r_wrap, orient=tk.VERTICAL, command=self.rules_tree.yview)
        self.rules_tree.configure(yscrollcommand=r_scroll.set)
        self.rules_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        r_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        log_card = tk.Frame(tab_main, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=False, pady=(0, 4))
        l_hdr = tk.Frame(log_card, bg=COLORS["card"])
        l_hdr.pack(fill=tk.X, pady=(0, 3))
        tk.Label(l_hdr, text="LIVE LOG STREAM", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        log_cmb = ttk.Combobox(l_hdr, textvariable=self.log_filter_var, values=["ALL", "INFO", "WARN", "ERROR"], state="readonly", width=7)
        log_cmb.pack(side=tk.RIGHT)
        log_cmb.bind("<<ComboboxSelected>>", lambda _e: self._render_logs())
        l_wrap = tk.Frame(log_card, bg=COLORS["card"])
        l_wrap.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(l_wrap, height=8, bg="#050810", fg=COLORS["fg"], insertbackground=COLORS["fg"], font=("Consolas", 8), borderwidth=0, wrap=tk.WORD, state=tk.DISABLED)
        l_scroll = ttk.Scrollbar(l_wrap, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=l_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        l_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Tab 3: Generic Tools, Preview & Incidents (keeps main Reverse: 1999 UI uncluttered)
        tab_extra = tk.Frame(self.notebook, bg=COLORS["bg"])
        self.notebook.add(tab_extra, text="⚙ Tools")

        tools_card = tk.Frame(tab_extra, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        tools_card.pack(fill=tk.X, pady=(4, 4))
        tk.Label(tools_card, text="LEGACY / GENERIC TOOLS", bg=COLORS["card"], fg=COLORS["muted"], font=("Segoe UI", 8, "bold")).pack(anchor=tk.W, pady=(0, 4))
        t_row1 = tk.Frame(tools_card, bg=COLORS["card"])
        t_row1.pack(fill=tk.X, pady=(0, 3))
        ttk.Button(t_row1, text="➕ New Game", command=self._open_new_game_modal).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(t_row1, text="📜 Flow Editor", command=self._open_flow_editor).pack(side=tk.LEFT, padx=3)
        ttk.Button(t_row1, text="❓ Guide", command=self._open_guide_modal).pack(side=tk.LEFT, padx=3)
        t_row2 = tk.Frame(tools_card, bg=COLORS["card"])
        t_row2.pack(fill=tk.X)
        ttk.Button(t_row2, text="🎯 ROI Calibrator", command=lambda: self._launch_tool("tools/roi_calibrator.py")).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(t_row2, text="✂️ Asset Cropper", command=lambda: self._launch_tool("tools/asset_cropper.py")).pack(side=tk.LEFT, padx=3)
        ttk.Button(t_row2, text=f"🔄 v{APP_VERSION}", command=self._check_updates).pack(side=tk.RIGHT)

        preview_card = tk.Frame(tab_extra, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        preview_card.pack(fill=tk.X, pady=(0, 4))
        p_hdr = tk.Frame(preview_card, bg=COLORS["card"])
        p_hdr.pack(fill=tk.X)
        tk.Label(p_hdr, text="LIVE MINI-VIEW (16:9)", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Checkbutton(p_hdr, text="Enable Preview", variable=self.live_preview_enabled).pack(side=tk.RIGHT)
        self.preview_canvas = tk.Canvas(preview_card, width=320, height=180, bg="#050810", highlightthickness=0)
        self.preview_canvas.pack(pady=(6, 2))

        inc_card = tk.Frame(tab_extra, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        inc_card.pack(fill=tk.BOTH, expand=True)
        i_hdr = tk.Frame(inc_card, bg=COLORS["card"])
        i_hdr.pack(fill=tk.X)
        tk.Label(i_hdr, text="RECENT INCIDENTS", bg=COLORS["card"], fg=COLORS["accent"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Button(i_hdr, text="Open Folder", command=self._open_selected_incident).pack(side=tk.RIGHT)
        self.incident_list = tk.Listbox(inc_card, height=6, bg="#050810", fg="#FBBF24", font=("Consolas", 8), borderwidth=0)
        self.incident_list.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        # 4. Minimal Footer Bar (safety status + hotkey hint)
        bottom = tk.Frame(sidebar, bg=COLORS["card"], padx=8, pady=5, highlightbackground=COLORS["border"], highlightthickness=1)
        bottom.pack(fill=tk.X)
        tk.Label(bottom, text="STOP KHẨN CẤP: bấm F8 (không tắt game)", bg=COLORS["card"], fg=COLORS["amber"], font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        dry_on = bool(self.settings["safety"].get("dry_run", True))
        dry_lbl = "DRY-RUN" if dry_on else "LIVE"
        tk.Label(bottom, text=dry_lbl, bg=COLORS["card"], fg=COLORS["green"] if dry_on else COLORS["red"], font=("Segoe UI", 8, "bold")).pack(side=tk.RIGHT)

    @staticmethod
    def _make_btn(parent: tk.Widget, text: str, bg: str, fg: str, cmd: Any) -> tk.Button:
        return tk.Button(parent, text=text, bg=bg, fg=fg, activebackground=bg, activeforeground=fg, relief=tk.FLAT, padx=10, pady=4, font=("Segoe UI", 9, "bold"), cursor="hand2", command=cmd)

    @staticmethod
    def _make_badge(parent: tk.Widget, text: str, bg: str, fg: str = "#0B1120") -> tk.Label:
        return tk.Label(parent, text=text, bg=bg, fg=fg, padx=8, pady=3, font=("Segoe UI", 8, "bold"))

    def _refresh_games(self) -> None:
        gm = GameManager(DATA_ROOT)
        game_ids = [g.game_id for g in gm.list_games()]
        self.game_combo["values"] = game_ids
        if game_ids and self.game_var.get() not in game_ids:
            self.game_var.set(game_ids[0])
        self._load_selected_game_rules()

    def _load_selected_game_rules(self) -> None:
        self.rules_tree.delete(*self.rules_tree.get_children())
        gid = self.game_var.get()
        if not gid:
            return
        try:
            gm = GameManager(DATA_ROOT)
            flow = gm.load_flow(gid)
            for r in flow.get("rules", []):
                self.rules_tree.insert(
                    "",
                    tk.END,
                    values=(r.get("priority", 0), r.get("rule_id", ""), r.get("name", ""), "Yes" if r.get("enabled", True) else "No"),
                )
        except Exception:
            pass

    def _refresh_incidents(self) -> None:
        self.incident_list.delete(0, tk.END)
        idir = DATA_ROOT / "logs" / "incidents"
        if idir.exists():
            for d in sorted((x.name for x in idir.iterdir() if x.is_dir()), reverse=True)[:10]:
                self.incident_list.insert(tk.END, d)

    def _check_target_badge(self) -> None:
        try:
            gm = GameManager(DATA_ROOT)
            game = gm.load_game(self.game_var.get())
            if game.backend == "adb":
                adb = AdbBackend(serial=game.adb_serial)
                devs = adb.list_devices()
                if devs:
                    self.badge_win.config(text=f"ADB: {devs[0]}", bg=COLORS["green"], fg="#052E16")
                else:
                    self.badge_win.config(text="ADB: NO DEVICE", bg=COLORS["amber"], fg="#451A03")
            else:
                if self.embedder.is_embedded and self.embedder.embedded_hwnd:
                    from core.capture.window_capture import get_window_geometry

                    geom = get_window_geometry(self.embedder.embedded_hwnd)
                    self.badge_win.config(
                        text=f"EMBED: {geom.client_width}x{geom.client_height}",
                        bg=COLORS["green"],
                        fg="#052E16",
                    )
                else:
                    cap = WindowCapturer(game.window_title_pattern, game.target_width, game.target_height)
                    geom = cap.refresh_window()
                    self.badge_win.config(text=f"WIN: {geom.client_width}x{geom.client_height}", bg=COLORS["green"], fg="#052E16")
                    if self.live_preview_enabled.get():
                        frame = cap.grab_frame(timeout_sec=1.0)
                        rgb = cv2.cvtColor(normalize_resolution(frame, 352, 198), cv2.COLOR_BGR2RGB)
                        self.mini_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                        self.preview_canvas.delete("all")
                        self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.mini_photo)
        except Exception:
            self.badge_win.config(text="TARGET: NOT FOUND", bg=COLORS["amber"], fg="#451A03")
        self.root.after(1800, self._check_target_badge)

    def _start_worker(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.worker = BotWorker(self.cmd_queue, self.telemetry_queue, game_id=self.game_var.get())
        self.worker.start()

    def _toggle_pause(self) -> None:
        if not self.worker or not self.worker.is_alive():
            return
        self.cmd_queue.put("RESUME" if self.worker.bot_status == "PAUSED" else "PAUSE")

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
                    col, fg = COLORS["green"], "#052E16"
                elif status == "PAUSED":
                    col, fg = COLORS["amber"], "#451A03"
                elif status == "SAFE_HALTED":
                    col, fg = COLORS["red"], "#FFFFFF"
                else:
                    col, fg = COLORS["panel"], COLORS["fg"]
                self.badge_bot.config(text=f"BOT: {status}", bg=col, fg=fg)
                self.lbl_state_info.config(
                    text=f"Game: {p['game_id']}  |  Backend: {p['state']}  |  Elapsed: {p['elapsed']:.1f}s\nLast Rule: {p['last_action']}"
                )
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
            os.startfile(str(folder))  # noqa: S606

    def _launch_tool(self, rel_path: str) -> None:
        if is_frozen():
            subprocess.Popen([sys.executable, "--tool", Path(rel_path).stem])
        else:
            subprocess.Popen([sys.executable, str(ROOT_DIR / rel_path)], cwd=str(ROOT_DIR))

    def _open_new_game_modal(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Add New Game Workspace")
        win.configure(bg=COLORS["card"])

        id_var = tk.StringVar(value="my_game")
        name_var = tk.StringVar(value="My Game")
        backend_var = tk.StringVar(value="pc_wgc")
        target_var = tk.StringVar(value="^MyGame$")

        for row_idx, (lbl, var) in enumerate(
            [
                ("Game ID (slug):", id_var),
                ("Display Name:", name_var),
                ("Window Regex / ADB Serial:", target_var),
            ]
        ):
            tk.Label(win, text=lbl, bg=COLORS["card"], fg=COLORS["fg"]).grid(row=row_idx, column=0, sticky=tk.W, padx=12, pady=6)
            ttk.Entry(win, textvariable=var, width=32).grid(row=row_idx, column=1, padx=12, pady=6)

        tk.Label(win, text="Backend:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=3, column=0, sticky=tk.W, padx=12, pady=6)
        ttk.Combobox(win, textvariable=backend_var, values=["pc_wgc", "adb"], state="readonly", width=30).grid(row=3, column=1, padx=12, pady=6)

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
                self._load_selected_game_rules()
                win.destroy()
                messagebox.showinfo("Created", f"Created game '{g.display_name}' in games/{g.game_id}/")
            except Exception as exc:
                messagebox.showerror("Error", str(exc))

        ttk.Button(win, text="Create Game", command=_create).grid(row=4, column=0, columnspan=2, pady=12)

    def _open_flow_editor(self) -> None:
        gid = self.game_var.get()
        gm = GameManager(DATA_ROOT)
        flow = gm.load_flow(gid)
        win = tk.Toplevel(self.root)
        win.title(f"Flow Editor — {gid}")
        win.configure(bg=COLORS["card"])

        txt = tk.Text(win, width=74, height=24, bg="#050810", fg=COLORS["fg"], insertbackground=COLORS["fg"], font=("Consolas", 9))
        txt.pack(padx=12, pady=8, fill=tk.BOTH, expand=True)
        txt.insert("1.0", json.dumps(flow, ensure_ascii=False, indent=2))

        def _save() -> None:
            try:
                parsed = json.loads(txt.get("1.0", tk.END))
                gm.save_flow(gid, parsed)
                self._load_selected_game_rules()
                win.destroy()
                messagebox.showinfo("Saved", f"Saved flow.json for {gid}")
            except Exception as exc:
                messagebox.showerror("Invalid JSON", str(exc))

        ttk.Button(win, text="Save flow.json", command=_save).pack(pady=(0, 10))

    def _on_viewport_resize(self, event: tk.Event) -> None:
        """Auto-scale embedded game window to fit viewport container at 16:9."""
        if self.embedder.is_embedded:
            self.embedder.resize_to_fit(event.width, event.height, aspect=16.0 / 9.0)

    def _embed_game_window(self) -> None:
        """Embed the active game window into the left Dashboard viewport (with fallback)."""
        if sys.platform != "win32":
            messagebox.showinfo("Embed Game", "Nhúng cửa sổ chỉ hỗ trợ Windows.")
            return
        try:
            gm = GameManager(DATA_ROOT)
            game = gm.load_game(self.game_var.get())
            found = find_window(game.window_title_pattern) if game.window_title_pattern else None
        except Exception as exc:
            self._append_log("ERROR", f"Embed error: {exc}")
            return
        if found is None:
            self._append_log("WARN", "Chưa tìm thấy cửa sổ game để nhúng.")
            return
        hwnd, title = found
        self.viewport_host.update_idletasks()
        cw = max(1, self.viewport_host.winfo_width())
        ch = max(1, self.viewport_host.winfo_height())
        container_hwnd = int(self.viewport_host.winfo_id())
        ok = self.embedder.embed(hwnd, container_hwnd, cw, ch)
        if ok:
            self.viewport_placeholder.place_forget()
            self._append_log("INFO", f"Đã nhúng '{title}' vào Game Viewport ({cw}x{ch}, auto-scale 16:9).")
        else:
            self._append_log("WARN", f"Windows từ chối SetParent cho '{title}' (khác quyền Admin?). Tự chuyển sang Snap 1v1.")
            self._snap_1v1_layout()

    def _detach_game_window(self) -> None:
        """Safely restore the embedded game window back to a standalone window."""
        if self.embedder.is_embedded:
            self.embedder.detach()
            self.viewport_placeholder.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
            self._append_log("INFO", "Đã tách cửa sổ game trở về trạng thái độc lập.")

    def _change_zoom(self, delta: float) -> None:
        self._apply_zoom(max(0.85, min(1.60, self._ui_zoom + delta)))

    def _on_ctrl_wheel(self, event: tk.Event) -> None:
        self._change_zoom(0.08 if event.delta > 0 else -0.08)

    def _apply_zoom(self, scale: float) -> None:
        self._ui_zoom = round(scale, 2)
        base_pt = max(8, int(round(9.5 * self._ui_zoom)))
        row_h = max(20, int(round(24 * self._ui_zoom)))
        style = ttk.Style()
        style.configure(".", font=("Segoe UI", base_pt))
        style.configure("Treeview", font=("Segoe UI", base_pt), rowheight=row_h)
        style.configure("Treeview.Heading", font=("Segoe UI", base_pt, "bold"))

        def _walk(widget: tk.Widget) -> None:
            if isinstance(widget, tk.Text):
                widget.configure(font=("Consolas", base_pt))
            for child in widget.winfo_children():
                _walk(child)

        _walk(self.root)
        if hasattr(self, "zoom_lbl"):
            self.zoom_lbl.config(text=f"{int(round(self._ui_zoom * 100))}%")

    def _emergency_stop_all(self) -> None:
        self.cmd_queue.put("EMERGENCY_STOP")
        proc = self._explore_proc_holder.get("proc")
        if proc is not None and proc.poll() is None:
            proc.terminate()
            self._append_log("ERROR", "F8 EMERGENCY STOP: đã dừng Auto-Explore (không tắt game).")

    def _build_upgrade_planner_tab(self, parent: tk.Frame) -> None:
        """Pick any Reverse: 1999 character from Kornblume DB & compute optimal ML farm route."""
        ctrl = tk.Frame(parent, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        ctrl.pack(fill=tk.X, pady=(4, 4))

        row1 = tk.Frame(ctrl, bg=COLORS["card"])
        row1.pack(fill=tk.X, pady=(0, 3))
        tk.Label(row1, text="Arcanist:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        char_var = tk.StringVar(value="6")
        char_combo = ttk.Combobox(row1, textvariable=char_var, width=20)
        char_combo.pack(side=tk.LEFT, padx=(4, 6), fill=tk.X, expand=True)

        row2 = tk.Frame(ctrl, bg=COLORS["card"])
        row2.pack(fill=tk.X, pady=(0, 3))
        tk.Label(row2, text="Insight:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        from_i = tk.StringVar(value="0")
        to_i = tk.StringVar(value="3")
        ttk.Entry(row2, textvariable=from_i, width=3).pack(side=tk.LEFT, padx=2)
        tk.Label(row2, text="→", bg=COLORS["card"], fg=COLORS["muted"]).pack(side=tk.LEFT)
        ttk.Entry(row2, textvariable=to_i, width=3).pack(side=tk.LEFT, padx=(2, 8))
        tk.Label(row2, text="Res:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        from_r = tk.StringVar(value="1")
        to_r = tk.StringVar(value="10")
        ttk.Entry(row2, textvariable=from_r, width=3).pack(side=tk.LEFT, padx=2)
        tk.Label(row2, text="→", bg=COLORS["card"], fg=COLORS["muted"]).pack(side=tk.LEFT)
        ttk.Entry(row2, textvariable=to_r, width=3).pack(side=tk.LEFT, padx=(2, 6))
        euph_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            row2, text="Euphoria", variable=euph_var, bg=COLORS["card"], fg=COLORS["fg"],
            selectcolor=COLORS["panel"], activebackground=COLORS["card"], activeforeground=COLORS["fg"],
        ).pack(side=tk.LEFT)

        out = tk.Text(parent, bg="#050810", fg="#E2E8F0", font=("Consolas", 8), wrap=tk.WORD, borderwidth=0)
        out.pack(fill=tk.BOTH, expand=True)

        def _load_names() -> None:
            try:
                from core.autonomous import KornblumeDB

                db = KornblumeDB(ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "kornblume")
                names = db.list_arcanist_names()
                if names:
                    char_combo["values"] = names
            except Exception:
                pass

        _load_names()

        def _run_db_cli(extra: list[str], label: str) -> None:
            script = ROOT_DIR / "tools" / "r1999_db_planner.py"
            cmd = [sys.executable, "-u", str(script), "--game-id", self.game_var.get().strip() or "reverse_1999", *extra]
            out.delete("1.0", tk.END)
            out.insert(tk.END, f"=== {label} ===\n")

            def _worker() -> None:
                try:
                    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                    res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
                    txt = (res.stdout or "") + (res.stderr or "")
                    self.root.after(0, lambda: (out.insert(tk.END, txt), _load_names() if "--sync" in extra else None))
                except Exception as exc:
                    self.root.after(0, lambda: out.insert(tk.END, f"[ERROR] {exc}\n"))

            threading.Thread(target=_worker, daemon=True).start()

        def _plan_char() -> None:
            args = [
                "--char", char_var.get().strip() or "6",
                "--from-insight", from_i.get().strip() or "0",
                "--to-insight", to_i.get().strip() or "3",
                "--from-res", from_r.get().strip() or "1",
                "--to-res", to_r.get().strip() or "10",
            ]
            if euph_var.get():
                args.append("--euphoria")
            _run_db_cli(args, f"FARM PLAN: {char_var.get().strip()}")

        btns = tk.Frame(ctrl, bg=COLORS["card"])
        btns.pack(fill=tk.X)
        self._make_btn(btns, "⚡ Plan Farm", COLORS["green"], "#052E16", _plan_char).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(btns, text="🔄 Sync Kornblume DB", command=lambda: _run_db_cli(["--sync", "--reconcile-roster"], "SYNC DB")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

    def _build_inline_explore_tab(self, parent: tk.Frame) -> None:
        """Compact Reverse: 1999 Auto-Explore controls + live log directly inside right sidebar."""
        ctrl = tk.Frame(parent, bg=COLORS["card"], padx=8, pady=6, highlightbackground=COLORS["border"], highlightthickness=1)
        ctrl.pack(fill=tk.X, pady=(4, 4))

        row1 = tk.Frame(ctrl, bg=COLORS["card"])
        row1.pack(fill=tk.X, pady=(0, 3))
        tk.Label(row1, text="Provider:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        provider_var = tk.StringVar(value="gemini")
        ttk.Combobox(row1, textvariable=provider_var, values=["gemini", "ollama", "none"], width=8, state="readonly").pack(side=tk.LEFT, padx=(3, 8))
        tk.Label(row1, text="Model:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        model_var = tk.StringVar(value="3.5-flash-lite")
        ttk.Combobox(
            row1,
            textvariable=model_var,
            values=["3.5-flash-lite", "3.6-flash", "3.8-flash", "hydrogen", "neon", "argon", "carbon"],
            width=14,
        ).pack(side=tk.LEFT, padx=3)

        row2 = tk.Frame(ctrl, bg=COLORS["card"])
        row2.pack(fill=tk.X, pady=(0, 3))
        tk.Label(row2, text="MaxSteps:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        max_steps_var = tk.StringVar(value="60")
        ttk.Entry(row2, textvariable=max_steps_var, width=5).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(row2, text="NoNew:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        max_no_new_var = tk.StringVar(value="10")
        ttk.Entry(row2, textvariable=max_no_new_var, width=4).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(row2, text="Settle:", bg=COLORS["card"], fg=COLORS["fg"]).pack(side=tk.LEFT)
        settle_var = tk.StringVar(value="1.0")
        ttk.Entry(row2, textvariable=settle_var, width=4).pack(side=tk.LEFT, padx=2)

        row3 = tk.Frame(ctrl, bg=COLORS["card"])
        row3.pack(fill=tk.X, pady=(0, 3))
        execute_var = tk.BooleanVar(value=True)
        probe_scroll_var = tk.BooleanVar(value=True)
        allow_caution_var = tk.BooleanVar(value=True)
        backtrack_var = tk.BooleanVar(value=True)
        for text, var in (("Click thật", execute_var), ("Swipe", probe_scroll_var), ("Caution", allow_caution_var), ("ESC thoát", backtrack_var)):
            tk.Checkbutton(
                row3, text=text, variable=var, bg=COLORS["card"], fg=COLORS["fg"],
                selectcolor=COLORS["panel"], activebackground=COLORS["card"], activeforeground=COLORS["fg"],
            ).pack(side=tk.LEFT, padx=4)

        out = tk.Text(parent, bg="#050810", fg="#E2E8F0", font=("Consolas", 8), wrap=tk.WORD, borderwidth=0)
        out.pack(fill=tk.BOTH, expand=True, pady=(0, 4))

        def _append(line: str) -> None:
            def _do() -> None:
                out.insert(tk.END, line + "\n")
                out.see(tk.END)
            if self.root.winfo_exists():
                self.root.after(0, _do)

        def _run_cli(extra_args: list[str], label: str) -> None:
            proc = self._explore_proc_holder.get("proc")
            if proc is not None and proc.poll() is None:
                messagebox.showwarning("Busy", "Đang có tiến trình chạy. Bấm Stop hoặc F8 trước.")
                return
            cli_path = ROOT_DIR / "tools" / "r1999_explorer_cli.py"
            gid = self.game_var.get().strip() or "reverse_1999"
            cmd = [sys.executable, "-u", str(cli_path), "--game-id", gid, *extra_args]
            _append(f"=== {label} ===")

            def _worker() -> None:
                try:
                    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                    p = subprocess.Popen(
                        cmd, cwd=str(ROOT_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", env=env,
                    )
                    self._explore_proc_holder["proc"] = p
                    assert p.stdout is not None
                    for line in p.stdout:
                        _append(line.rstrip("\r\n"))
                    rc = p.wait()
                    _append(f"=== {label} exited (code={rc}) ===")
                except Exception as exc:
                    _append(f"[ERROR] {exc}")
                finally:
                    self._explore_proc_holder["proc"] = None

            threading.Thread(target=_worker, daemon=True).start()

        def _start() -> None:
            args = [
                "--live", "--provider", provider_var.get(), "--model", model_var.get().strip(),
                "--max-steps", max_steps_var.get().strip() or "60",
                "--max-no-new", max_no_new_var.get().strip() or "10",
                "--settle-sec", settle_var.get().strip() or "1.0",
                "--save",
            ]
            if execute_var.get():
                args.append("--execute")
            if probe_scroll_var.get():
                args.append("--probe-scroll")
            if allow_caution_var.get():
                args.append("--allow-caution")
            if backtrack_var.get():
                args.append("--backtrack-esc")
            if self.embedder.is_embedded and self.embedder.embedded_hwnd:
                args.extend(["--hwnd", str(self.embedder.embedded_hwnd)])
            _run_cli(args, "AUTO-EXPLORE")

        def _stop() -> None:
            p = self._explore_proc_holder.get("proc")
            if p is not None and p.poll() is None:
                p.terminate()
                _append("=== STOPPED BY USER ===")

        b1 = tk.Frame(ctrl, bg=COLORS["card"])
        b1.pack(fill=tk.X, pady=(2, 2))
        self._make_btn(b1, "▶ Start Explore", COLORS["green"], "#052E16", _start).pack(side=tk.LEFT, padx=(0, 3))
        self._make_btn(b1, "⏹ Stop (F8)", COLORS["red"], "#FFFFFF", _stop).pack(side=tk.LEFT, padx=3)
        ttk.Button(b1, text="⚙ Gen Config", command=lambda: _run_cli(["--generate-config", "--include-events"], "GEN-CONFIG")).pack(side=tk.RIGHT)

        def _run_key_learner() -> None:
            proc = self._explore_proc_holder.get("proc")
            if proc is not None and proc.poll() is None:
                messagebox.showwarning("Busy", "Đang có tiến trình chạy. Bấm Stop hoặc F8 trước.")
                return
            script = ROOT_DIR / "tools" / "r1999_keysettings_learner.py"
            cmd = [
                sys.executable, "-u", str(script),
                "--game-id", self.game_var.get().strip() or "reverse_1999",
                "--model", model_var.get().strip() or "3.5-flash-lite",
            ]
            if self.embedder.is_embedded and self.embedder.embedded_hwnd:
                cmd.extend(["--hwnd", str(self.embedder.embedded_hwnd)])
            _append("=== LEARN KEY SETTINGS (scroll mọi tab) ===")

            def _worker() -> None:
                try:
                    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                    p = subprocess.Popen(
                        cmd, cwd=str(ROOT_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", env=env,
                    )
                    self._explore_proc_holder["proc"] = p
                    assert p.stdout is not None
                    for line in p.stdout:
                        _append(line.rstrip("\r\n"))
                    rc = p.wait()
                    _append(f"=== LEARN KEYS exited (code={rc}) ===")
                except Exception as exc:
                    _append(f"[ERROR] {exc}")
                finally:
                    self._explore_proc_holder["proc"] = None

            threading.Thread(target=_worker, daemon=True).start()

        def _run_crew_scanner(deep: bool = False) -> None:
            proc = self._explore_proc_holder.get("proc")
            if proc is not None and proc.poll() is None:
                messagebox.showwarning("Busy", "Đang có tiến trình chạy. Bấm Stop hoặc F8 trước.")
                return
            script = ROOT_DIR / "tools" / "r1999_crew_scanner.py"
            mode = "gemini" if (deep or provider_var.get() == "gemini") else "ocr"
            cmd = [
                sys.executable, "-u", str(script),
                "--game-id", self.game_var.get().strip() or "reverse_1999",
                "--mode", mode,
                "--model", model_var.get().strip() or "3.5-flash-lite",
            ]
            if deep:
                cmd.append("--deep")
            if self.embedder.is_embedded and self.embedder.embedded_hwnd:
                cmd.extend(["--hwnd", str(self.embedder.embedded_hwnd)])
            label = "DEEP SCAN CREW (từng hồ sơ)" if deep else f"SCAN CREW ROSTER (mode={mode})"
            _append(f"=== {label} ===")

            def _worker() -> None:
                try:
                    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                    p = subprocess.Popen(
                        cmd, cwd=str(ROOT_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", env=env,
                    )
                    self._explore_proc_holder["proc"] = p
                    assert p.stdout is not None
                    for line in p.stdout:
                        _append(line.rstrip("\r\n"))
                    rc = p.wait()
                    _append(f"=== {label} exited (code={rc}) ===")
                except Exception as exc:
                    _append(f"[ERROR] {exc}")
                finally:
                    self._explore_proc_holder["proc"] = None

            threading.Thread(target=_worker, daemon=True).start()

        b2 = tk.Frame(ctrl, bg=COLORS["card"])
        b2.pack(fill=tk.X, pady=(2, 0))
        ttk.Button(b2, text="⌨ Learn Keys", command=_run_key_learner).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(b2, text="🧭 Coverage", command=lambda: _run_cli(["--coverage"], "COVERAGE")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

    def _on_app_close(self) -> None:
        """Always stop explorer & detach embedded game window cleanly before closing Dashboard."""
        proc = self._explore_proc_holder.get("proc")
        if proc is not None and proc.poll() is None:
            proc.terminate()
        self._detach_game_window()
        self.root.destroy()

    def _append_log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.telemetry_queue.put(TelemetryEvent("LOG", {"time": ts, "level": level, "message": message}))

    def _get_work_area(self) -> tuple[int, int, int, int]:
        """Return (left, top, width, height) of the primary monitor excluding taskbar."""
        if sys.platform != "win32":
            return (0, 0, self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        ok = ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
        if not ok:
            return (0, 0, self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        return (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)

    def _snap_1v1_layout(self) -> None:
        """Dock real game window into left 62% (16:9) & Dashboard into remaining right 38%."""
        if sys.platform != "win32":
            messagebox.showinfo("1v1 Layout", "Tính năng snap cửa sổ chỉ hỗ trợ Windows.")
            return
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        wx, wy, ww, wh = self._get_work_area()
        game_w = int(round(ww * 0.62))
        game_h = min(wh, int(round(game_w * 9 / 16)) + 36)  # keep ~16:9 client + titlebar
        dash_x = wx + game_w
        dash_w = max(380, ww - game_w)

        if not hasattr(self, "_saved_layout"):
            self._saved_layout: dict[str, Any] = {}

        # Save dashboard geometry before docking
        if "dash" not in self._saved_layout:
            self._saved_layout["dash"] = self.root.geometry()

        # Position Dashboard to fill the exact remaining right pane
        self.root.geometry(f"{dash_w}x{wh}+{dash_x}+{wy}")
        self.root.update_idletasks()

        # Save & position real target game window on the left side (never using risky SetParent)
        try:
            gm = GameManager(DATA_ROOT)
            game = gm.load_game(self.game_var.get())
            found = find_window(game.window_title_pattern) if game.window_title_pattern else None
        except Exception:
            found = None

        if found is None:
            self._append_log("WARN", "Snap 1v1: chưa tìm thấy cửa sổ game, Dashboard đã căn sang phải.")
            return

        hwnd, title = found
        if "game" not in self._saved_layout:
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            self._saved_layout["game"] = (
                hwnd,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
            )
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        # SWP_NOZORDER=0x0004, SWP_SHOWWINDOW=0x0040
        user32.SetWindowPos(hwnd, 0, wx, wy, game_w, game_h, 0x0004 | 0x0040)
        self._last_docked_zone = (wx, wy + game_h, game_w, max(0, wh - game_h))
        self._append_log("INFO", f"Snap 1v1 OK: '{title}' bên trái ({game_w}x{game_h}), Dashboard bên phải ({dash_w}x{wh}).")
        # Auto-fill empty bottom-left strip with Auto-Explore console so no desktop/VS Code peeks through.
        existing = getattr(self, "_explore_win", None)
        if self._last_docked_zone[3] >= 220 and (existing is None or not existing.winfo_exists()):
            self._open_auto_explore_modal()

    def _restore_windows_layout(self) -> None:
        """Restore Dashboard and game window back to their positions before Snap 1v1."""
        saved = getattr(self, "_saved_layout", {})
        if not saved:
            return
        if "dash" in saved:
            self.root.geometry(saved["dash"])
        if sys.platform == "win32" and "game" in saved:
            import ctypes

            hwnd, x, y, w, h = saved["game"]
            ctypes.windll.user32.SetWindowPos(hwnd, 0, x, y, w, h, 0x0004 | 0x0040)
        self._saved_layout = {}
        self._last_docked_zone = None
        self._append_log("INFO", "Đã khôi phục bố cục cửa sổ ban đầu.")

    def _open_auto_explore_modal(self) -> None:
        """Open a dedicated dark UI control panel to run autonomous exploration & planning."""
        existing = getattr(self, "_explore_win", None)
        if existing is not None and existing.winfo_exists():
            existing.lift()
            return
        win = tk.Toplevel(self.root)
        self._explore_win = win
        win.title("Autonomous Explorer & Planner — Reverse: 1999")
        docked = getattr(self, "_last_docked_zone", None)
        if docked and docked[3] >= 220:
            dx, dy, dw, dh = docked
            win.geometry(f"{dw}x{dh}+{dx}+{dy}")
        else:
            win.geometry("820x600")
        win.configure(bg=COLORS["bg"])

        proc_holder: dict[str, subprocess.Popen[str] | None] = {"proc": None}

        # Controls frame
        ctrl = tk.Frame(win, bg=COLORS["card"], padx=12, pady=10, highlightbackground=COLORS["border"], highlightthickness=1)
        ctrl.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(ctrl, text="Game ID:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=0, column=0, sticky="w", padx=4, pady=3)
        game_var = tk.StringVar(value=self.game_var.get() or "reverse_1999")
        ttk.Entry(ctrl, textvariable=game_var, width=18).grid(row=0, column=1, sticky="w", padx=4, pady=3)

        tk.Label(ctrl, text="Provider:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=0, column=2, sticky="w", padx=4, pady=3)
        provider_var = tk.StringVar(value="gemini")
        ttk.Combobox(ctrl, textvariable=provider_var, values=["gemini", "ollama", "none"], width=10, state="readonly").grid(row=0, column=3, sticky="w", padx=4, pady=3)

        tk.Label(ctrl, text="Model:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=0, column=4, sticky="w", padx=4, pady=3)
        model_var = tk.StringVar(value="3.5-flash-lite")
        ttk.Combobox(
            ctrl,
            textvariable=model_var,
            values=["3.5-flash-lite", "3.6-flash", "3.8-flash", "hydrogen", "neon", "argon", "carbon"],
            width=15,
        ).grid(row=0, column=5, sticky="w", padx=4, pady=3)

        # Row 1: numeric limits
        tk.Label(ctrl, text="Max Steps:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=1, column=0, sticky="w", padx=4, pady=3)
        max_steps_var = tk.StringVar(value="60")
        ttk.Entry(ctrl, textvariable=max_steps_var, width=8).grid(row=1, column=1, sticky="w", padx=4, pady=3)

        tk.Label(ctrl, text="Max No-New:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=1, column=2, sticky="w", padx=4, pady=3)
        max_no_new_var = tk.StringVar(value="10")
        ttk.Entry(ctrl, textvariable=max_no_new_var, width=8).grid(row=1, column=3, sticky="w", padx=4, pady=3)

        tk.Label(ctrl, text="Stamina / Deficit:", bg=COLORS["card"], fg=COLORS["fg"]).grid(row=1, column=4, sticky="w", padx=4, pady=3)
        stamina_frame = tk.Frame(ctrl, bg=COLORS["card"])
        stamina_frame.grid(row=1, column=5, sticky="w", padx=4, pady=3)
        stamina_var = tk.StringVar(value="120")
        deficit_var = tk.StringVar(value="dust")
        ttk.Entry(stamina_frame, textvariable=stamina_var, width=5).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(stamina_frame, textvariable=deficit_var, width=10).pack(side=tk.LEFT)

        # Row 2: safety & probe toggles
        toggles = tk.Frame(win, bg=COLORS["bg"])
        toggles.pack(fill=tk.X, padx=12, pady=4)
        execute_var = tk.BooleanVar(value=True)
        probe_scroll_var = tk.BooleanVar(value=True)
        allow_caution_var = tk.BooleanVar(value=True)
        backtrack_var = tk.BooleanVar(value=True)
        for text, var in (
            ("Click thật (--execute)", execute_var),
            ("Vuốt thăm dò (--probe-scroll)", probe_scroll_var),
            ("Vào nhánh caution (--allow-caution)", allow_caution_var),
            ("Tự thoát kẹt ESC (--backtrack-esc)", backtrack_var),
        ):
            tk.Checkbutton(
                toggles,
                text=text,
                variable=var,
                bg=COLORS["bg"],
                fg=COLORS["fg"],
                selectcolor=COLORS["panel"],
                activebackground=COLORS["bg"],
                activeforeground=COLORS["fg"],
            ).pack(side=tk.LEFT, padx=8)

        # Live console output
        out = tk.Text(win, bg="#050810", fg="#E2E8F0", font=("Consolas", 9), wrap=tk.WORD)
        out.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        def _append(line: str) -> None:
            def _do() -> None:
                out.insert(tk.END, line + "\n")
                out.see(tk.END)
            if win.winfo_exists():
                win.after(0, _do)

        def _run_cli(extra_args: list[str], label: str) -> None:
            if proc_holder["proc"] is not None and proc_holder["proc"].poll() is None:
                messagebox.showwarning("Busy", "Đang có tiến trình chạy. Hãy bấm Stop trước.")
                return
            cli_path = ROOT_DIR / "tools" / "r1999_explorer_cli.py"
            cmd = [sys.executable, "-u", str(cli_path), "--game-id", game_var.get().strip() or "reverse_1999", *extra_args]
            _append(f"=== {label}: {' '.join(cmd)} ===")

            def _worker() -> None:
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(ROOT_DIR),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    proc_holder["proc"] = proc
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        _append(line.rstrip("\r\n"))
                    rc = proc.wait()
                    _append(f"=== {label} exited (code={rc}) ===")
                except Exception as exc:
                    _append(f"[ERROR] {exc}")
                finally:
                    proc_holder["proc"] = None

            threading.Thread(target=_worker, daemon=True).start()

        def _start_explore() -> None:
            args = [
                "--live",
                "--provider",
                provider_var.get(),
                "--model",
                model_var.get().strip(),
                "--max-steps",
                max_steps_var.get().strip() or "60",
                "--max-no-new",
                max_no_new_var.get().strip() or "10",
                "--save",
            ]
            if execute_var.get():
                args.append("--execute")
            if probe_scroll_var.get():
                args.append("--probe-scroll")
            if allow_caution_var.get():
                args.append("--allow-caution")
            if backtrack_var.get():
                args.append("--backtrack-esc")
            if self.embedder.is_embedded and self.embedder.embedded_hwnd:
                args.extend(["--hwnd", str(self.embedder.embedded_hwnd)])
            _run_cli(args, "AUTO-EXPLORE")

        def _stop_proc() -> None:
            proc = proc_holder["proc"]
            if proc is not None and proc.poll() is None:
                proc.terminate()
                _append("=== STOPPED BY USER ===")

        btns = tk.Frame(win, bg=COLORS["card"], padx=10, pady=8, highlightbackground=COLORS["border"], highlightthickness=1)
        btns.pack(fill=tk.X, padx=10, pady=(0, 10))
        self._make_btn(btns, "▶ Start Explore", COLORS["green"], "#052E16", _start_explore).pack(side=tk.LEFT, padx=3)
        self._make_btn(btns, "⏹ Stop", COLORS["red"], "#FFFFFF", _stop_proc).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="⚙ Generate Config", command=lambda: _run_cli(["--generate-config", "--include-events"], "GEN-CONFIG")).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="📊 Graph Summary", command=lambda: _run_cli(["--summary"], "SUMMARY")).pack(side=tk.LEFT, padx=3)
        ttk.Button(
            btns,
            text="📅 Economy Plan",
            command=lambda: _run_cli(["--plan", "--stamina", stamina_var.get().strip() or "120", "--deficit", deficit_var.get().strip()], "PLAN"),
        ).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="🧩 Recommend Team", command=lambda: _run_cli(["--recommend-team"], "TEAM")).pack(side=tk.LEFT, padx=3)

        def _on_close() -> None:
            _stop_proc()
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", _on_close)

    def _open_guide_modal(self) -> None:
        win = tk.Toplevel(self.root)
        win.title(f"Hướng Dẫn Sử Dụng — {APP_NAME}")
        win.geometry("760x560")
        win.configure(bg=COLORS["card"])

        wrap = tk.Frame(win, bg=COLORS["card"], padx=12, pady=10)
        wrap.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(
            wrap,
            bg="#050810",
            fg=COLORS["fg"],
            font=("Segoe UI", 10),
            wrap=tk.WORD,
            borderwidth=0,
            padx=12,
            pady=10,
        )
        scr = ttk.Scrollbar(wrap, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=scr.set)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scr.pack(side=tk.RIGHT, fill=tk.Y)

        guide_text = """CHÀO MỪNG ĐẾN VỚI GAME AUTO STUDIO

1. GIẢI THÍCH CÁC THÀNH PHẦN TRÊN GIAO DIỆN
• Game (Dropdown góc trên): Chọn tựa game bạn muốn chạy (mỗi game nằm trong thư mục games/<game_id>/).
• ▶ Start / ⏸ Pause / ⏹ Stop After Step: Bắt đầu, tạm dừng hoặc dừng sạch sau bước hiện tại.
• ⛔ EMERGENCY STOP (F8): Phím nóng dừng khẩn cấp ngay lập tức bất cứ lúc nào.
• TARGET badge: Cho biết đã tìm thấy cửa sổ game PC (WIN: WxH) hay thiết bị giả lập Android (ADB: serial).
• FLOW RULES (bảng bên trái): Danh sách các luật tự động đọc từ flow.json của game đang chọn.
• LIVE MINI-VIEW: Bật "Enable Preview" để xem trực tiếp khung hình tool đang nhìn thấy.
• RECENT INCIDENTS: Tự động lưu ảnh chụp màn hình mỗi khi có lỗi để bạn bấm "Open Folder" kiểm tra.
• DRY-RUN: ON/OFF (góc dưới phải): Khi ON, tool chỉ giả lập chạy thử & ghi log, KHÔNG bấm chuột thật.

2. QUY TRÌNH 4 BƯỚC ĐỂ AUTO MỘT GAME MỚI
Bước 1 — Tạo Game mới (➕ New Game):
  • Game ID: tên viết liền không dấu (ví dụ: my_rpg).
  • Backend: chọn 'pc_wgc' (game PC) hoặc 'adb' (giả lập LDPlayer / MuMu / BlueStacks).
  • Window Regex / ADB Serial: nhập tên cửa sổ game PC (vd: ^MyGame$) hoặc serial ADB (vd: emulator-5554).

Bước 2 — Cắt Ảnh Mẫu & Khoanh Vùng (✂️ Asset Cropper & 🎯 ROI Calibrator):
  • Mở game lên (không Minimize xuống taskbar).
  • Dùng Asset Cropper chụp màn hình game và cắt hình các nút bấm đặc trưng lưu vào assets/.
  • Dùng ROI Calibrator khoanh vùng chữ cần đọc (OCR), vùng tìm nút hoặc chấm đỏ, rồi bấm Test để kiểm tra.

Bước 3 — Viết Kịch Bản Không Cần Code (📜 Flow Editor):
  • Mỗi luật trong flow.json gồm 2 phần:
    - "when": điều kiện kích hoạt (vd: red_dot_in, template_present, ocr_contains, guard_no_gem).
    - "actions": hành động thực hiện (click_roi, click_xy, press_key, drag, wait_ms, stop_flow).

Bước 4 — Chạy Thử & Chạy Thật:
  • Bấm ▶ Start để test trước khi DRY-RUN đang ON.
  • Khi log nhận diện đúng hết, mở config/settings.json đổi "dry_run": false để tool bấm thật.
"""
        txt.insert("1.0", guide_text)
        txt.config(state=tk.DISABLED)
        ttk.Button(win, text="Đóng", command=win.destroy).pack(pady=(0, 10))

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
                    self.root.after(0, lambda: messagebox.showinfo("Up to Date", f"Latest version (v{info.current_version})."))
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

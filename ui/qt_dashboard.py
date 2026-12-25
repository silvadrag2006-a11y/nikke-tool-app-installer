"""Reverse: 1999 Companion Studio — PySide6 Art-Deco Dark-Gold Desktop UI."""

from __future__ import annotations

import atexit
import ctypes
import html
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal, QObject
from PySide6.QtGui import QColor, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    HAS_WEBENGINE = True
except Exception:
    QWebEnginePage = None  # type: ignore[assignment,misc]
    QWebEngineProfile = None  # type: ignore[assignment,misc]
    QWebEngineSettings = None  # type: ignore[assignment,misc]
    QWebEngineView = None  # type: ignore[assignment,misc]
    HAS_WEBENGINE = False

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous import KornblumeDB
from core.autonomous.auto_player import AutoPlayConfig, Reverse1999AutoPlayer
from core.autonomous.gemini_chat import (
    CHAT_MODEL_OPTIONS,
    ChatReply,
    GeminiChatStore,
    list_available_gemini_models,
    send_gemini_chat,
)
from core.autonomous.passive_observer import PassiveRosterObserver
from core.capture.recorder import GameRecorder
from core.capture.window_capture import WindowCapturer, find_window, get_window_geometry
from core.config_loader import ConfigManager
from core.game_manager import GameManager
from core.paths import ensure_user_data_seeded
from core.version import APP_NAME, APP_VERSION
from ui.bot_worker import BotWorker, TelemetryEvent
from ui.db_viewer import KORNBLUME_IMG_BASE, RARITY_COLORS, WEB_HUB_LINKS, open_web_app_window
from ui.qt_theme import REVERSE_1999_QSS
from ui.window_embedder import WindowEmbedder

DATA_ROOT = ensure_user_data_seeded()


class _Bridge(QObject):
    """Thread-safe signal bridge from background worker threads to Qt UI."""

    log_line = Signal(str)
    portrait_ready = Signal(int, object)  # req_id, QImage
    db_cli_done = Signal(str, bool)  # text, reload_names
    item_icon_ready = Signal(str, object)  # cache_key, QImage
    chat_reply_ready = Signal(str, object, str)  # session_id, ChatReply | None, err_msg
    roster_updated = Signal(str)  # summary
    autoplay_status = Signal(object)  # status dict


class GameViewportHost(QFrame):
    """16:9 Win32 HWND container for Reverse: 1999 with automatic focus restoration."""

    def __init__(self, embedder: WindowEmbedder, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.embedder = embedder
        self.setObjectName("ViewportHost")
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder = QLabel(
            "REVERSE: 1999 LIVE VIEWPORT\n\n"
            "Tự động phát hiện & nhúng cửa sổ 'Reverse: 1999' khi game mở\n"
            "Hoặc bấm '📌 Embed' trên thanh công cụ (tự scale chuẩn 16:9)"
        )
        self.placeholder.setObjectName("MutedText")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.placeholder)

    def _physical_size(self) -> tuple[int, int]:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        return (max(1, int(round(self.width() * dpr))), max(1, int(round(self.height() * dpr))))

    def sync_embedded_size(self) -> None:
        if self.embedder.is_embedded:
            pw, ph = self._physical_size()
            self.embedder.resize_to_fit(pw, ph, aspect=16.0 / 9.0)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.sync_embedded_size()

    def _focus_game_with_qt_clear(self) -> None:
        fw = QApplication.focusWidget()
        if fw is not None and fw is not self:
            fw.clearFocus()
        self.embedder.focus_embedded()

    def enterEvent(self, event: Any) -> None:
        super().enterEvent(event)
        if self.window().isActiveWindow():
            self._focus_game_with_qt_clear()

    def focusInEvent(self, event: Any) -> None:
        super().focusInEvent(event)
        self._focus_game_with_qt_clear()

    def mousePressEvent(self, event: Any) -> None:
        super().mousePressEvent(event)
        self._focus_game_with_qt_clear()


class Reverse1999StudioWindow(QMainWindow):
    """Modern St. Pavlov Dark-Gold Studio for Reverse: 1999."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1500, 860)
        self.setMinimumSize(1080, 680)

        self.cfg = ConfigManager(DATA_ROOT)
        self.settings = self.cfg.load_settings()
        self.game_id = "reverse_1999"

        self.cmd_queue: queue.Queue[str] = queue.Queue()
        self.telemetry_queue: queue.Queue[TelemetryEvent] = queue.Queue()
        self.worker: BotWorker | None = None
        self.embedder = WindowEmbedder()
        self.recorder = GameRecorder()
        self.observer = PassiveRosterObserver(
            game_dir=ROOT_DIR / "games" / "reverse_1999",
            hwnd_provider=lambda: self.embedder.embedded_hwnd,
            on_update=lambda summary: self._bridge.roster_updated.emit(summary),
        )
        self.auto_player = Reverse1999AutoPlayer(
            game_dir=ROOT_DIR / "games" / "reverse_1999",
            hwnd_provider=lambda: self.embedder.embedded_hwnd,
            on_log=lambda lvl, msg: self._append_log(lvl, msg),
            on_status=lambda st: self._bridge.autoplay_status.emit(st),
            on_thought=lambda txt: self.telemetry_queue.put(TelemetryEvent("THOUGHT", {"text": txt})),
        )
        self._explore_proc: subprocess.Popen[str] | None = None
        self._log_buffer: list[tuple[str, str, str]] = []
        self._portrait_req_id = 0
        self._item_icon_labels: dict[str, list[QLabel]] = {}
        self._bridge = _Bridge()

        self._build_ui()
        self._connect_signals()
        self._refresh_arcanists()

        # Global F8 emergency stop inside window
        QShortcut(QKeySequence("F8"), self, activated=self._emergency_stop_all)

        # Periodic timers: telemetry poll, target badge, auto-embed watcher
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.timeout.connect(self._poll_telemetry)
        self._telemetry_timer.start(180)

        self._badge_timer = QTimer(self)
        self._badge_timer.timeout.connect(self._check_target_badge)
        self._badge_timer.start(1800)

        QTimer.singleShot(600, self._auto_embed_tick)
        self._auto_embed_timer = QTimer(self)
        self._auto_embed_timer.timeout.connect(self._auto_embed_tick)
        self._auto_embed_timer.start(2200)

        self._focus_guard_timer = QTimer(self)
        self._focus_guard_timer.timeout.connect(self._sync_game_keyboard_focus)
        self._focus_guard_timer.start(1500)

        self._rec_timer = QTimer(self)
        self._rec_timer.timeout.connect(self._update_rec_ui)
        self._rec_timer.start(500)
        self.observer.start()
        atexit.register(self._detach_game_window)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(8, 8, 8, 8)
        root_lay.setSpacing(6)

        # 1. Top Command Ribbon
        ribbon = QFrame()
        ribbon.setObjectName("RibbonBar")
        rib_lay = QHBoxLayout(ribbon)
        rib_lay.setContentsMargins(10, 6, 10, 6)
        rib_lay.setSpacing(8)

        brand = QLabel(f"⚡ REVERSE: 1999 STUDIO  •  v{APP_VERSION}")
        brand.setObjectName("BrandTitle")
        rib_lay.addWidget(brand)

        self.badge_gem = QLabel("GEM GUARD")
        self.badge_gem.setObjectName("BadgeGreen")
        rib_lay.addWidget(self.badge_gem)

        self.badge_win = QLabel("TARGET: CHECKING")
        self.badge_win.setObjectName("BadgeAmber")
        rib_lay.addWidget(self.badge_win)

        self.badge_bot = QLabel("IDLE")
        self.badge_bot.setObjectName("BadgeNeutral")
        rib_lay.addWidget(self.badge_bot)

        rib_lay.addStretch(1)

        self.btn_embed = QPushButton("📌 Embed")
        self.btn_embed.setObjectName("GoldButton")
        self.btn_embed.clicked.connect(lambda: self._embed_game_window(silent=False))
        rib_lay.addWidget(self.btn_embed)

        self.btn_detach = QPushButton("↩ Detach")
        self.btn_detach.clicked.connect(self._detach_game_window)
        rib_lay.addWidget(self.btn_detach)

        self.btn_rec = QPushButton("⏺ Rec")
        self.btn_rec.clicked.connect(self._toggle_recording)
        rib_lay.addWidget(self.btn_rec)

        self.btn_clips = QPushButton("📁 Clips")
        self.btn_clips.setToolTip(f"Mở thư mục lưu video: {self._get_recordings_dir()}")
        self.btn_clips.clicked.connect(self._open_recordings_dir)
        rib_lay.addWidget(self.btn_clips)

        self.btn_rec_dir = QPushButton("📂 Path")
        self.btn_rec_dir.setToolTip("Chọn thư mục lưu file quay")
        self.btn_rec_dir.clicked.connect(self._choose_recordings_dir)
        rib_lay.addWidget(self.btn_rec_dir)

        self.btn_snap_git = QPushButton("📸 Snap→Git")
        self.btn_snap_git.setToolTip("Chụp cửa sổ game, phân tích đặt tên thông minh, push GitHub & dọn bản local")
        self.btn_snap_git.clicked.connect(self._capture_smart_snapshot)
        rib_lay.addWidget(self.btn_snap_git)

        self.btn_f8 = QPushButton("⛔ F8 STOP")
        self.btn_f8.setObjectName("DangerButton")
        self.btn_f8.clicked.connect(self._emergency_stop_all)
        rib_lay.addWidget(self.btn_f8)

        root_lay.addWidget(ribbon)

        # 2. Main Splitter: Left Stage (Game / Grimoire / Web Hub) + Right Control Dock
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(5)

        self.left_tabs = QTabWidget()
        self.viewport_host = GameViewportHost(self.embedder)
        self.left_tabs.addTab(self.viewport_host, "🎮 Live Game")
        self.left_tabs.addTab(self._build_grimoire_tab(), "📖 Arcanist Grimoire")
        self.left_tabs.addTab(self._build_web_hub_tab(), "🌐 Web Hub")
        self.left_tabs.addTab(self._build_gemini_tab(), "✨ Gemini AI")
        self.left_tabs.currentChanged.connect(self._on_left_tab_changed)
        splitter.addWidget(self.left_tabs)

        right_dock = QWidget()
        right_dock.setMinimumWidth(400)
        right_dock.setMaximumWidth(540)
        r_lay = QVBoxLayout(right_dock)
        r_lay.setContentsMargins(0, 0, 0, 0)
        r_lay.setSpacing(6)

        # Compact Telemetry Strip
        stat_card = QFrame()
        stat_card.setObjectName("CardFrame")
        s_lay = QVBoxLayout(stat_card)
        s_lay.setContentsMargins(10, 6, 10, 6)
        self.lbl_state = QLabel("State: IDLE  |  Elapsed: 0.0s  |  Rule: -")
        self.lbl_state.setObjectName("MutedText")
        s_lay.addWidget(self.lbl_state)
        r_lay.addWidget(stat_card)

        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_planner_tab(), "🎯 Build Plan")
        self.right_tabs.addTab(self._build_autoplay_tab(), "🤖 Auto Play")
        self.right_tabs.addTab(self._build_thought_tab(), "🧠 AI Thought")
        self.right_tabs.addTab(self._build_rules_tab(), "📜 Logs")
        r_lay.addWidget(self.right_tabs, 1)

        splitter.addWidget(right_dock)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root_lay.addWidget(splitter, 1)

        # 3. Footer Bar
        footer = QFrame()
        footer.setObjectName("FooterBar")
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(10, 4, 10, 4)
        hint = QLabel("HOTKEYS:  F6 Pause/Resume  •  F7 Stop Clean  •  F8 Emergency Stop (không tắt game)")
        hint.setObjectName("MutedText")
        f_lay.addWidget(hint)
        f_lay.addStretch(1)
        dry_on = bool(self.settings.get("safety", {}).get("dry_run", True))
        dry_lbl = QLabel("DRY-RUN: ON" if dry_on else "LIVE MODE")
        dry_lbl.setObjectName("BadgeGreen" if dry_on else "BadgeRed")
        f_lay.addWidget(dry_lbl)
        root_lay.addWidget(footer)

    def _build_grimoire_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # Filter Bar
        fbar = QFrame()
        fbar.setObjectName("CardFrame")
        fl = QHBoxLayout(fbar)
        fl.setContentsMargins(8, 6, 8, 6)

        self.arc_search = QLineEdit()
        self.arc_search.setPlaceholderText("Tìm Arcanist (vd: 6, Jiu Niangzi, Windsong...)")
        self.arc_search.textChanged.connect(self._refresh_arcanists)
        fl.addWidget(self.arc_search, 2)

        self.arc_aff = QComboBox()
        self.arc_aff.addItems(["ALL", "Star", "Mineral", "Beast", "Plant", "Spirit", "Intellect"])
        self.arc_aff.currentTextChanged.connect(self._refresh_arcanists)
        fl.addWidget(self.arc_aff)

        self.arc_rar = QComboBox()
        self.arc_rar.addItems(["ALL", "6", "5", "4", "3", "2"])
        self.arc_rar.currentTextChanged.connect(self._refresh_arcanists)
        fl.addWidget(self.arc_rar)

        self.arc_owned = QCheckBox("Owned")
        self.arc_owned.stateChanged.connect(self._refresh_arcanists)
        fl.addWidget(self.arc_owned)
        lay.addWidget(fbar)

        # Split Table + Visual Detail Card
        body = QSplitter(Qt.Orientation.Horizontal)
        self.arc_table = QTableWidget(0, 4)
        self.arc_table.setHorizontalHeaderLabels(["Arcanist", "★", "Afflatus", "Owned"])
        self.arc_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.arc_table.setColumnWidth(1, 36)
        self.arc_table.setColumnWidth(2, 85)
        self.arc_table.setColumnWidth(3, 70)
        self.arc_table.setAlternatingRowColors(True)
        self.arc_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.arc_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.arc_table.itemSelectionChanged.connect(self._on_arc_selected)
        body.addWidget(self.arc_table)

        detail = QFrame()
        detail.setObjectName("CardFrame")
        d_lay = QVBoxLayout(detail)
        d_lay.setContentsMargins(10, 10, 10, 10)
        self.arc_portrait = QLabel("Chọn 1 Arcanist\nđể xem chân dung")
        self.arc_portrait.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.arc_portrait.setMinimumHeight(210)
        self.arc_portrait.setObjectName("MutedText")
        d_lay.addWidget(self.arc_portrait)

        self.arc_detail_text = QTextEdit()
        self.arc_detail_text.setReadOnly(True)
        d_lay.addWidget(self.arc_detail_text, 1)
        body.addWidget(detail)
        body.setStretchFactor(0, 3)
        body.setStretchFactor(1, 2)
        lay.addWidget(body, 1)
        return tab

    def _build_web_hub_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        bar = QFrame()
        bar.setObjectName("CardFrame")
        bl = QVBoxLayout(bar)
        bl.setContentsMargins(8, 6, 8, 6)
        bl.setSpacing(6)

        quick_row = QHBoxLayout()
        for label, url in WEB_HUB_LINKS:
            short = label.replace("Prydwen ", "").replace(" (Build/Tier)", "")
            btn = QPushButton(short)
            btn.clicked.connect(lambda _c=False, u=url: self._open_web_url(u))
            quick_row.addWidget(btn)
        bl.addLayout(quick_row)

        url_row = QHBoxLayout()
        btn_back = QPushButton("◀")
        btn_back.setFixedWidth(30)
        btn_back.setToolTip("Quay lại")
        btn_back.clicked.connect(lambda: self.web_view.back() if self.web_view is not None else None)
        url_row.addWidget(btn_back)
        btn_fwd = QPushButton("▶")
        btn_fwd.setFixedWidth(30)
        btn_fwd.setToolTip("Đi tiếp")
        btn_fwd.clicked.connect(lambda: self.web_view.forward() if self.web_view is not None else None)
        url_row.addWidget(btn_fwd)
        btn_rel = QPushButton("⟳")
        btn_rel.setFixedWidth(30)
        btn_rel.setToolTip("Tải lại trang")
        btn_rel.clicked.connect(lambda: self.web_view.reload() if self.web_view is not None else None)
        url_row.addWidget(btn_rel)

        self.web_url_edit = QLineEdit("https://www.prydwen.gg/re1999/characters")
        url_row.addWidget(self.web_url_edit, 1)
        btn_go = QPushButton("Go")
        btn_go.setObjectName("GoldButton")
        btn_go.clicked.connect(lambda: self._open_web_url(self.web_url_edit.text()))
        url_row.addWidget(btn_go)
        btn_pop = QPushButton("↗ Pop-out")
        btn_pop.clicked.connect(lambda: open_web_app_window(self.web_url_edit.text()))
        url_row.addWidget(btn_pop)
        btn_sync_pw = QPushButton("📥 Sync Prydwen")
        btn_sync_pw.setObjectName("GoldButton")
        btn_sync_pw.setToolTip("Cào dữ liệu nhân vật & skill mới nhất từ Prydwen.gg đang mở vào DB cục bộ")
        btn_sync_pw.clicked.connect(self._sync_prydwen_from_webview)
        url_row.addWidget(btn_sync_pw)
        btn_sync_guides = QPushButton("📚 Sync Guides")
        btn_sync_guides.setToolTip("Cào toàn bộ bài hướng dẫn gameplay A-Z & hình ảnh từ Prydwen /re1999/guides")
        btn_sync_guides.clicked.connect(self._sync_prydwen_guides_from_webview)
        url_row.addWidget(btn_sync_guides)
        bl.addLayout(url_row)
        lay.addWidget(bar)

        if HAS_WEBENGINE and QWebEngineView is not None:
            self.web_view = QWebEngineView()
            self.web_view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            if QWebEngineSettings is not None:
                ws = self.web_view.settings()
                for attr_name in (
                    "JavascriptCanAccessClipboard",
                    "JavascriptCanPaste",
                    "LocalStorageEnabled",
                    "FocusOnNavigationEnabled",
                    "AllowRunningInsecureContent",
                ):
                    attr = getattr(QWebEngineSettings.WebAttribute, attr_name, None)
                    if attr is not None:
                        ws.setAttribute(attr, True)
            self.web_view.urlChanged.connect(lambda u: self.web_url_edit.setText(u.toString()))
            self.web_view.setUrl(QUrl("https://www.prydwen.gg/re1999/characters"))
            lay.addWidget(self.web_view, 1)
        else:
            self.web_view = None
            fallback = QFrame()
            fallback.setObjectName("CardFrame")
            fb_lay = QVBoxLayout(fallback)
            fb_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
            msg = QLabel(
                "PySide6 WebEngine chưa được cài đặt.\n"
                "Chạy: pip install PySide6-Addons để nhúng trình duyệt trực tiếp tại đây,\n"
                "hoặc bấm '↗ Pop-out' để mở bằng Edge/Chrome."
            )
            msg.setObjectName("MutedText")
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fb_lay.addWidget(msg)
            lay.addWidget(fallback, 1)
        return tab

    def _build_gemini_tab(self) -> QWidget:
        self._chat_store = GeminiChatStore(DATA_ROOT / "logs" / "gemini_chats.json")
        self._active_chat_id: str | None = None
        self._chat_sending = False
        self._pending_attachments: list[dict[str, str]] = []

        tab = QWidget()
        root_lay = QHBoxLayout(tab)
        root_lay.setContentsMargins(8, 8, 8, 8)
        root_lay.setSpacing(6)

        # Left Session Sidebar (CRUD)
        side = QFrame()
        side.setObjectName("CardFrame")
        side.setFixedWidth(220)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(8, 8, 8, 8)
        sl.setSpacing(6)

        s_hdr = QLabel("✦ LỊCH SỬ CHAT")
        s_hdr.setObjectName("SectionTitle")
        sl.addWidget(s_hdr)

        crud_row = QHBoxLayout()
        btn_new = QPushButton("+ Mới")
        btn_new.setObjectName("GoldButton")
        btn_new.clicked.connect(self._chat_new_session)
        crud_row.addWidget(btn_new)

        btn_ren = QPushButton("✏️")
        btn_ren.setToolTip("Đổi tên phiên chat")
        btn_ren.clicked.connect(self._chat_rename_session)
        crud_row.addWidget(btn_ren)

        btn_del = QPushButton("🗑")
        btn_del.setToolTip("Xóa phiên chat")
        btn_del.clicked.connect(self._chat_delete_session)
        crud_row.addWidget(btn_del)
        sl.addLayout(crud_row)

        self.chat_list = QListWidget()
        self.chat_list.setStyleSheet(
            "QListWidget { background: #0E1015; border: 1px solid #2E2B25; border-radius: 4px; }"
            "QListWidget::item { padding: 6px 8px; border-bottom: 1px solid #1E2129; }"
            "QListWidget::item:selected { background: #3D3320; color: #E5C158; font-weight: bold; }"
        )
        self.chat_list.currentItemChanged.connect(self._on_chat_session_selected)
        sl.addWidget(self.chat_list, 1)
        root_lay.addWidget(side)

        # Right Chat Workspace
        main_col = QVBoxLayout()
        main_col.setSpacing(6)

        top_bar = QFrame()
        top_bar.setObjectName("CardFrame")
        tl = QHBoxLayout(top_bar)
        tl.setContentsMargins(8, 6, 8, 6)
        tl.setSpacing(8)

        tl.addWidget(QLabel("Model:"))
        self.chat_model = QComboBox()
        self.chat_model.setEditable(True)
        self.chat_model.setMinimumWidth(210)
        self.chat_model.addItems(list(CHAT_MODEL_OPTIONS))
        self.chat_model.currentTextChanged.connect(self._on_chat_model_changed)
        tl.addWidget(self.chat_model)

        btn_refresh_models = QPushButton("🔄")
        btn_refresh_models.setFixedWidth(30)
        btn_refresh_models.setToolTip("Lấy danh sách model thực tế mà API key của bạn đang hỗ trợ")
        btn_refresh_models.clicked.connect(self._refresh_chat_models)
        tl.addWidget(btn_refresh_models)

        self.chat_web_cb = QCheckBox("🌐 Web Search")
        self.chat_web_cb.setChecked(True)
        self.chat_web_cb.setToolTip("Cho phép Gemini tự tìm thêm trên mạng (Prydwen, Wiki, Patch mới)")
        tl.addWidget(self.chat_web_cb)

        self.chat_db_cb = QCheckBox("📚 DB 1999")
        self.chat_db_cb.setChecked(True)
        self.chat_db_cb.setToolTip("Tự nạp số liệu Kornblume DB & Roster khi hỏi về nhân vật/vật phẩm")
        tl.addWidget(self.chat_db_cb)

        tl.addStretch(1)
        self.chat_usage_lbl = QLabel("Tokens: 0 in / 0 out  •  Total: 0")
        self.chat_usage_lbl.setObjectName("BadgeNeutral")
        tl.addWidget(self.chat_usage_lbl)
        main_col.addWidget(top_bar)

        self.chat_browser = QTextBrowser()
        self.chat_browser.setOpenExternalLinks(True)
        self.chat_browser.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.chat_browser.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self.chat_browser.setStyleSheet(
            "QTextBrowser { background-color: #0B0D11; border: 1px solid #3A362E; border-radius: 6px; padding: 10px; selection-background-color: #C5A059; selection-color: #0B0D11; }"
        )
        main_col.addWidget(self.chat_browser, 1)

        # Quick prompts + Attachment bar + Input composer
        chips_row = QHBoxLayout()
        for label, prompt_txt in (
            ("⚔ Gợi ý team Roster", "Dựa vào roster hiện có của tôi, gợi ý 2 đội hình mạnh nhất để đi Limbo / Reveries."),
            ("✦ Build nhân vật 6", "Phân tích cách build, Resonance và Psychube tối ưu cho nhân vật 6 trong Reverse: 1999."),
            ("💎 Cày Clear Drop", "Tổng hợp các nguồn kiếm Clear Drop hiệu quả nhất hàng tuần trong Reverse: 1999."),
        ):
            chip = QPushButton(label)
            chip.clicked.connect(lambda _c=False, t=prompt_txt: self._chat_send_text(t))
            chips_row.addWidget(chip)
        btn_copy_last = QPushButton("📋 Copy cuối")
        btn_copy_last.setToolTip("Copy câu trả lời mới nhất của Gemini")
        btn_copy_last.clicked.connect(self._chat_copy_last_reply)
        chips_row.addWidget(btn_copy_last)
        chips_row.addStretch(1)
        main_col.addLayout(chips_row)

        att_row = QHBoxLayout()
        btn_att_img = QPushButton("🖼 Ảnh")
        btn_att_img.setToolTip("Đính kèm ảnh (.png, .jpg, .webp) hoặc dán trực tiếp Ctrl+V")
        btn_att_img.clicked.connect(lambda: self._chat_pick_files("Images (*.png *.jpg *.jpeg *.webp *.gif)"))
        att_row.addWidget(btn_att_img)

        btn_att_clip = QPushButton("🎬 Clip")
        btn_att_clip.setToolTip("Đính kèm video clip (.mp4, .webm <= 18MB)")
        btn_att_clip.clicked.connect(lambda: self._chat_pick_files("Videos (*.mp4 *.webm *.mov)"))
        att_row.addWidget(btn_att_clip)

        btn_att_file = QPushButton("📎 Tệp")
        btn_att_file.setToolTip("Đính kèm tệp (.txt, .json, .csv, .pdf, .md...)")
        btn_att_file.clicked.connect(lambda: self._chat_pick_files("All Files (*.*)"))
        att_row.addWidget(btn_att_file)

        self.chat_attach_lbl = QLabel("")
        self.chat_attach_lbl.setStyleSheet("color: #E5C158;")
        att_row.addWidget(self.chat_attach_lbl, 1)

        self.btn_att_clear = QPushButton("✕")
        self.btn_att_clear.setFixedWidth(28)
        self.btn_att_clear.setToolTip("Xóa toàn bộ tệp đính kèm")
        self.btn_att_clear.setVisible(False)
        self.btn_att_clear.clicked.connect(self._chat_clear_attachments)
        att_row.addWidget(self.btn_att_clear)
        main_col.addLayout(att_row)

        comp = QFrame()
        comp.setObjectName("CardFrame")
        cl = QHBoxLayout(comp)
        cl.setContentsMargins(8, 6, 8, 6)
        cl.setSpacing(6)

        self.chat_input = QTextEdit()
        self.chat_input.setFixedHeight(68)
        self.chat_input.setPlaceholderText("Hỏi mọi thứ về Reverse: 1999 (Enter gửi, Shift+Enter xuống dòng, Ctrl+V dán ảnh)...")
        self.chat_input.installEventFilter(self)
        cl.addWidget(self.chat_input, 1)

        self.btn_chat_send = QPushButton("➤ Gửi")
        self.btn_chat_send.setObjectName("GoldButton")
        self.btn_chat_send.setFixedHeight(68)
        self.btn_chat_send.setFixedWidth(86)
        self.btn_chat_send.clicked.connect(self._chat_send_from_input)
        cl.addWidget(self.btn_chat_send)
        main_col.addWidget(comp)

        root_lay.addLayout(main_col, 1)
        self._refresh_chat_list(select_first=True)
        return tab

    def _build_planner_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        card = QFrame()
        card.setObjectName("CardFrame")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(6)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Arcanist:"))
        self.plan_char = QComboBox()
        self.plan_char.setEditable(True)
        self.plan_char.currentTextChanged.connect(self._autofill_plan_from_roster)
        r1.addWidget(self.plan_char, 1)
        self.obs_cb = QCheckBox("👁 Auto-Sync")
        self.obs_cb.setChecked(True)
        self.obs_cb.setToolTip("Tự động cập nhật roster.json khi bạn mở hồ sơ nhân vật trong game")
        self.obs_cb.stateChanged.connect(lambda _s: self.observer.set_enabled(self.obs_cb.isChecked()))
        r1.addWidget(self.obs_cb)
        cl.addLayout(r1)

        self.plan_owned_lbl = QLabel("")
        self.plan_owned_lbl.setObjectName("MutedText")
        cl.addWidget(self.plan_owned_lbl)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Insight:"))
        self.plan_fi = QLineEdit("0")
        self.plan_fi.setFixedWidth(34)
        self.plan_ti = QLineEdit("3")
        self.plan_ti.setFixedWidth(34)
        r2.addWidget(self.plan_fi)
        r2.addWidget(QLabel("→"))
        r2.addWidget(self.plan_ti)
        r2.addSpacing(8)
        r2.addWidget(QLabel("Res:"))
        self.plan_fr = QLineEdit("1")
        self.plan_fr.setFixedWidth(34)
        self.plan_tr = QLineEdit("10")
        self.plan_tr.setFixedWidth(34)
        r2.addWidget(self.plan_fr)
        r2.addWidget(QLabel("→"))
        r2.addWidget(self.plan_tr)
        self.plan_euph = QCheckBox("Euphoria")
        r2.addWidget(self.plan_euph)
        r2.addStretch(1)
        cl.addLayout(r2)

        r3 = QHBoxLayout()
        btn_plan = QPushButton("⚡ Plan Farm")
        btn_plan.setObjectName("GoldButton")
        btn_plan.clicked.connect(self._run_plan_char)
        r3.addWidget(btn_plan, 1)
        btn_ai_adv = QPushButton("🤖 AI Tư Vấn")
        btn_ai_adv.setToolTip("Hỏi Gemini AI cách build Psychube, Resonance & đội hình cho nhân vật đang chọn")
        btn_ai_adv.clicked.connect(self._ask_ai_build_for_selected_char)
        r3.addWidget(btn_ai_adv, 1)
        btn_sync = QPushButton("🔄 Sync DB")
        btn_sync.clicked.connect(lambda: self._run_db_cli(["--sync", "--reconcile-roster"], "SYNC KORNBLUME DB", True))
        r3.addWidget(btn_sync, 1)
        cl.addLayout(r3)
        lay.addWidget(card)

        self.plan_scroll = QScrollArea()
        self.plan_scroll.setWidgetResizable(True)
        self.plan_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.plan_cards_host = QWidget()
        self.plan_cards_lay = QVBoxLayout(self.plan_cards_host)
        self.plan_cards_lay.setContentsMargins(0, 0, 4, 0)
        self.plan_cards_lay.setSpacing(6)
        hint_lbl = QLabel("Chọn Arcanist rồi bấm '⚡ Plan Farm' để xem\ncard nguyên liệu & lộ trình farm tối ưu.")
        hint_lbl.setObjectName("MutedText")
        hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plan_cards_lay.addWidget(hint_lbl)
        self.plan_cards_lay.addStretch(1)
        self.plan_scroll.setWidget(self.plan_cards_host)
        lay.addWidget(self.plan_scroll, 1)

        self.plan_out = QTextEdit()
        self.plan_out.setReadOnly(True)
        self.plan_out.hide()
        lay.addWidget(self.plan_out, 1)
        self._load_planner_names()
        return tab

    def _build_explore_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        card = QFrame()
        card.setObjectName("CardFrame")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(6)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Provider:"))
        self.exp_prov = QComboBox()
        self.exp_prov.addItems(["gemini", "ollama", "none"])
        r1.addWidget(self.exp_prov)
        r1.addWidget(QLabel("Model:"))
        self.exp_model = QComboBox()
        self.exp_model.setEditable(True)
        self.exp_model.addItems(["3.5-flash-lite", "3.6-flash", "3.8-flash", "hydrogen", "neon", "argon", "carbon"])
        r1.addWidget(self.exp_model, 1)
        cl.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Steps:"))
        self.exp_steps = QLineEdit("60")
        self.exp_steps.setFixedWidth(44)
        r2.addWidget(self.exp_steps)
        r2.addWidget(QLabel("NoNew:"))
        self.exp_nonew = QLineEdit("10")
        self.exp_nonew.setFixedWidth(38)
        r2.addWidget(self.exp_nonew)
        r2.addWidget(QLabel("Settle:"))
        self.exp_settle = QLineEdit("1.0")
        self.exp_settle.setFixedWidth(38)
        r2.addWidget(self.exp_settle)
        r2.addStretch(1)
        cl.addLayout(r2)

        r3 = QHBoxLayout()
        self.exp_exec = QCheckBox("Click thật")
        self.exp_exec.setChecked(True)
        self.exp_swipe = QCheckBox("Swipe")
        self.exp_swipe.setChecked(True)
        self.exp_caution = QCheckBox("Caution")
        self.exp_caution.setChecked(True)
        self.exp_esc = QCheckBox("ESC thoát")
        self.exp_esc.setChecked(True)
        for cb in (self.exp_exec, self.exp_swipe, self.exp_caution, self.exp_esc):
            r3.addWidget(cb)
        cl.addLayout(r3)

        b1 = QHBoxLayout()
        btn_go = QPushButton("▶ Start Explore")
        btn_go.setObjectName("GreenButton")
        btn_go.clicked.connect(self._start_explore)
        b1.addWidget(btn_go)
        btn_stop = QPushButton("⏹ Stop")
        btn_stop.setObjectName("DangerButton")
        btn_stop.clicked.connect(self._stop_explore)
        b1.addWidget(btn_stop)
        btn_cfg = QPushButton("⚙ Gen Config")
        btn_cfg.clicked.connect(lambda: self._run_explore_cli(["--generate-config", "--include-events"], "GEN-CONFIG"))
        b1.addWidget(btn_cfg)
        cl.addLayout(b1)

        b2 = QHBoxLayout()
        btn_keys = QPushButton("⌨ Learn Keys")
        btn_keys.clicked.connect(self._run_key_learner)
        b2.addWidget(btn_keys)
        btn_cov = QPushButton("🧭 Coverage")
        btn_cov.clicked.connect(lambda: self._run_explore_cli(["--coverage"], "COVERAGE"))
        b2.addWidget(btn_cov)
        cl.addLayout(b2)
        lay.addWidget(card)

        self.exp_out = QTextEdit()
        self.exp_out.setReadOnly(True)
        lay.addWidget(self.exp_out, 1)
        return tab

    def _build_autoplay_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        card = QFrame()
        card.setObjectName("CardFrame")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(6)

        hdr = QLabel("✦ TỰ ĐỘNG CHƠI & FARM ẢI (AUTO PLAY)")
        hdr.setObjectName("SectionTitle")
        cl.addWidget(hdr)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Chế độ:"))
        self.ap_mode = QComboBox()
        self.ap_mode.addItems(["bloodtithe", "smart_battle"])
        self.ap_mode.setToolTip(
            "bloodtithe: tối ưu team Nautika-Sentinel-Semmelweis-Rubuska bằng CV/OCR + Solver (<0.1s)\n"
            "smart_battle: tự đánh thẻ + bật Auto + lặp ải"
        )
        r1.addWidget(self.ap_mode, 1)
        cl.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Số lượt tối đa:"))
        self.ap_max_runs = QSpinBox()
        self.ap_max_runs.setRange(1, 99)
        self.ap_max_runs.setValue(5)
        r2.addWidget(self.ap_max_runs)

        r2.addWidget(QLabel("Chu kỳ (ms):"))
        self.ap_interval = QSpinBox()
        self.ap_interval.setRange(500, 5000)
        self.ap_interval.setSingleStep(100)
        self.ap_interval.setValue(1200)
        r2.addWidget(self.ap_interval)
        r2.addStretch(1)
        cl.addLayout(r2)

        r3 = QHBoxLayout()
        self.ap_live_click = QCheckBox("Click thật (Live)")
        self.ap_live_click.setChecked(True)
        self.ap_live_click.setToolTip("Tắt để chạy thử Dry-Run (chỉ ghi log tọa độ, không click)")
        self.ap_replay_cb = QCheckBox("Tự lặp lại ải")
        self.ap_replay_cb.setChecked(True)
        self.ap_guard_cb = QCheckBox("Chặn Clear Drop")
        self.ap_guard_cb.setChecked(True)
        self.ap_vlm_cb = QCheckBox("AI Gỡ Kẹt (Gemini Vision)")
        self.ap_vlm_cb.setChecked(True)
        self.ap_vlm_cb.setToolTip("Tự hỏi Gemini Vision nếu kẹt ở màn hình lạ >= 2 nhịp")
        for cb in (self.ap_live_click, self.ap_replay_cb, self.ap_guard_cb, self.ap_vlm_cb):
            r3.addWidget(cb)
        cl.addLayout(r3)

        b_row = QHBoxLayout()
        self.btn_ap_start = QPushButton("▶ Start Auto Play")
        self.btn_ap_start.setObjectName("GreenButton")
        self.btn_ap_start.clicked.connect(self._start_autoplay)
        b_row.addWidget(self.btn_ap_start)

        self.btn_ap_pause = QPushButton("⏸ Pause")
        self.btn_ap_pause.clicked.connect(self._pause_autoplay)
        b_row.addWidget(self.btn_ap_pause)

        self.btn_ap_stop = QPushButton("⏹ Stop")
        self.btn_ap_stop.setObjectName("DangerButton")
        self.btn_ap_stop.clicked.connect(self._stop_autoplay)
        b_row.addWidget(self.btn_ap_stop)
        cl.addLayout(b_row)

        btn_learn_vid = QPushButton("🎬 Học Dataset từ Video / YouTube & Train Policy")
        btn_learn_vid.setToolTip("Phân tích clip .mp4 hoặc link YouTube Reverse: 1999 để tạo dataset & train ActionPolicyNN")
        btn_learn_vid.clicked.connect(self._learn_from_video_or_youtube)
        cl.addWidget(btn_learn_vid)

        self.ap_status_lbl = QLabel("Trạng thái: IDLE  |  Lượt: 0/5  |  Màn hình: -")
        self.ap_status_lbl.setObjectName("MutedText")
        cl.addWidget(self.ap_status_lbl)

        self.ap_target_lbl = QLabel("Mục tiêu: (map đang mở trong game)")
        self.ap_target_lbl.setStyleSheet("color: #E5C158;")
        cl.addWidget(self.ap_target_lbl)
        lay.addWidget(card)

        self.ap_log = QTextEdit()
        self.ap_log.setReadOnly(True)
        self.ap_log.setPlaceholderText("Nhật ký Auto Play sẽ hiển thị ở đây...")
        lay.addWidget(self.ap_log, 1)
        return tab

    def _send_stage_to_autoplay(self, stage_name: str, runs: int) -> None:
        safe_runs = max(1, min(99, int(runs or 1)))
        self.ap_max_runs.setValue(safe_runs)
        self.ap_target_lbl.setText(f"Mục tiêu: {stage_name}  •  x{safe_runs} lượt (từ Build Plan)")
        self.right_tabs.setCurrentIndex(1)
        self._append_log("INFO", f"Auto Play: đã nạp mục tiêu '{stage_name}' (x{safe_runs} lượt) từ Build Plan.")

    def _start_autoplay(self) -> None:
        if not self.embedder.is_embedded or not self.embedder.embedded_hwnd:
            self._append_log("WARN", "Chưa nhúng cửa sổ Reverse: 1999 (Auto Play cần cửa sổ game).")
        # Pause passive roster OCR while Auto Play is running to avoid CPU contention on laptops
        self.observer.set_enabled(False)
        cfg = AutoPlayConfig(
            mode=self.ap_mode.currentText(),
            max_runs=self.ap_max_runs.value(),
            interval_sec=self.ap_interval.value() / 1000.0,
            dry_run=not self.ap_live_click.isChecked(),
            auto_replay=self.ap_replay_cb.isChecked(),
            stop_on_currency_guard=self.ap_guard_cb.isChecked(),
            use_vlm_fallback=self.ap_vlm_cb.isChecked(),
            background_input=False,
            restore_cursor=False,
        )
        self.auto_player.start(cfg)

    def _sync_prydwen_from_webview(self) -> None:
        if self.web_view is None:
            self._append_log("WARN", "Cần PySide6 WebEngine để Sync Prydwen trực tiếp.")
            return
        if getattr(self, "_prydwen_sync_running", False):
            self._append_log("INFO", "Prydwen Sync đang chạy, vui lòng đợi hoàn tất...")
            return
        cur_url = self.web_view.url().toString()
        if "prydwen.gg" not in cur_url:
            self.web_view.setUrl(QUrl("https://www.prydwen.gg/re1999/characters"))
            self._append_log("INFO", "Đang mở Prydwen.gg... hãy bấm lại '📥 Sync Prydwen' sau khi trang tải xong.")
            return

        self._prydwen_sync_running = True
        self._append_log("INFO", "Prydwen Sync: đang lấy danh sách nhân vật A-Z...")

        js_list = """
        (() => {
            const out = {dom_characters: [], url: location.href};
            try {
                const links = Array.from(document.querySelectorAll('a[href*="/re1999/characters/"]'));
                const seen = new Set();
                for (const a of links) {
                    const href = a.getAttribute('href') || '';
                    const slug = (href.split('/re1999/characters/')[1] || '').replace(/\\/+$/, '').split('?')[0];
                    if (!slug || seen.has(slug)) continue;
                    seen.add(slug);
                    const img = a.querySelector('img');
                    const rawTxt = (a.innerText || a.textContent || (img ? img.alt : '') || slug).trim();
                    const name = rawTxt.split('\\n')[0].trim() || slug;
                    out.dom_characters.push({name, slug, url: a.href});
                }
            } catch (_) {}
            try {
                const xhr = new XMLHttpRequest();
                xhr.open('GET', '/page-data/re1999/characters/page-data.json', false);
                xhr.send(null);
                if (xhr.status === 200) {
                    const pd = JSON.parse(xhr.responseText);
                    pd.dom_characters = out.dom_characters;
                    return JSON.stringify(pd);
                }
            } catch (_) {}
            return JSON.stringify(out);
        })();
        """

        def _on_list_done(raw: Any) -> None:
            try:
                from core.autonomous.prydwen_sync import (
                    PrydwenKnowledgeStore,
                    download_prydwen_image,
                    parse_prydwen_character_detail,
                    parse_prydwen_characters_page_data,
                    parse_prydwen_dom_character,
                )

                data = json.loads(str(raw or "{}"))
                entries = parse_prydwen_characters_page_data(data)
                store = PrydwenKnowledgeStore(ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "prydwen_skills.json")
                if entries:
                    store.save_characters(entries)

                # Build ordered slug list (prefer parsed entries, fallback to existing store)
                slugs = [str(e.get("slug", "")).strip() for e in entries if e.get("slug")]
                if not slugs:
                    slugs = [
                        str(v.get("slug", "")).strip()
                        for v in (store._data.get("characters") or {}).values()
                        if isinstance(v, dict) and v.get("slug")
                    ]
                if not slugs:
                    self._prydwen_sync_running = False
                    self._append_log("WARN", "Prydwen Sync: chưa tìm thấy danh sách nhân vật. Hãy mở trang /re1999/characters rồi thử lại.")
                    return

                assets_root = ROOT_DIR / "datasets" / "cv_classifier" / "prydwen_assets"
                total = len(slugs)
                batch_size = 4
                state = {"idx": 0, "saved_chars": 0, "saved_imgs": 0, "polls": 0}
                self._append_log("INFO", f"Prydwen Sync: bắt đầu cào chi tiết & ảnh cho {total} nhân vật...")

                def _run_next_batch() -> None:
                    if not getattr(self, "_prydwen_sync_running", False):
                        return
                    start = state["idx"]
                    if start >= total:
                        self._prydwen_sync_running = False
                        self._append_log(
                            "INFO",
                            f"Prydwen Sync HOÀN TẤT: {state['saved_chars']}/{total} nhân vật, "
                            f"{state['saved_imgs']} ảnh -> datasets/cv_classifier/prydwen_assets/",
                        )
                        return

                    batch_slugs = slugs[start : start + batch_size]
                    state["idx"] = start + len(batch_slugs)
                    state["polls"] = 0
                    self._append_log(
                        "INFO",
                        f"Prydwen Sync: đang quét lô {start + 1}-{state['idx']}/{total} ({', '.join(batch_slugs)})...",
                    )
                    js_batch = f"""
                    (() => {{
                        window.__r1999Batch = {{done: false, items: []}};
                        const slugs = {json.dumps(batch_slugs)};
                        const fetchWithTimeout = (url, ms = 10000) => {{
                            const ctrl = new AbortController();
                            const t = setTimeout(() => ctrl.abort(), ms);
                            return fetch(url, {{credentials: 'include', signal: ctrl.signal}}).finally(() => clearTimeout(t));
                        }};
                        const pickImg = (el, disallowRe) => {{
                            if (!el) return '';
                            const imgs = Array.from(el.querySelectorAll('img'));
                            for (const im of imgs) {{
                                const s = im.currentSrc || im.getAttribute('src') || im.getAttribute('data-src') || '';
                                if (s && !s.startsWith('data:image/svg') && !/logo|discord|kofi|twitter|youtube/i.test(s)) {{
                                    if (disallowRe && disallowRe.test(s)) continue;
                                    return s;
                                }}
                            }}
                            return '';
                        }};
                        const parseHtmlChar = (html, slug) => {{
                            const doc = new DOMParser().parseFromString(html, 'text/html');
                            const h1 = doc.querySelector('h1');
                            const rawH1 = (h1 ? h1.textContent : slug).replace(/Build and Guide/ig, '').trim();
                            const name = rawH1 || slug;
                            const mainEl = doc.querySelector('main') || doc.body;
                            let portrait_url = pickImg(doc.querySelector('.character-header, .unit-header, .avatar, .portrait, .character-intro'), /psychube|Skill-|material|insight/i);
                            if (!portrait_url) {{
                                portrait_url = pickImg(mainEl, /psychube|Skill-|material|insight|afflatus/i);
                            }}
                            const bodyText = (mainEl ? mainEl.innerText || mainEl.textContent || '' : '');
                            const rarityM = bodyText.match(/([2-6])\\s*(?:★|Star)/i);
                            const affM = bodyText.match(/\\b(Mineral|Star|Beast|Plant|Spirit|Intellect)\\b/i);
                            const dmgM = bodyText.match(/\\b(Reality|Mental)\\b/i);
                            const skills = [];
                            const rawBoxes = Array.from(doc.querySelectorAll('.skill-box, .skill, [class*="skill-"], [class*="Skill"]'));
                            const boxes = rawBoxes.filter((b) => !rawBoxes.some((other) => other !== b && other.contains(b)));
                            const seenSk = new Set();
                            for (let i = 0; i < boxes.length; i++) {{
                                const b = boxes[i];
                                const txt = (b.innerText || b.textContent || '').replace(/\\s+/g, ' ').trim();
                                if (txt.length < 15 || txt.length > 2500) continue;
                                const titleEl = b.querySelector('h2, h3, h4, .skill-name, [class*="name"]');
                                const skName = (titleEl ? titleEl.textContent : ('Skill ' + (skills.length + 1))).trim();
                                const imgUrl = pickImg(b, /psychube|material/i);
                                if (!imgUrl && skills.length >= 3) continue;
                                const dedupKey = imgUrl || skName;
                                if (seenSk.has(dedupKey)) continue;
                                seenSk.add(dedupKey);
                                skills.push({{
                                    slot: 'skill' + (skills.length + 1),
                                    name: skName,
                                    type: '',
                                    desc: txt,
                                    image_url: imgUrl
                                }});
                                if (skills.length >= 6) break;
                            }}
                            const inhEl = doc.querySelector('.inheritance, [class*="inheritance"], [class*="passive"]');
                            const inheritance = inhEl ? (inhEl.innerText || inhEl.textContent || '').replace(/\\s+/g, ' ').trim() : '';
                            return {{
                                name,
                                slug,
                                rarity: rarityM ? parseInt(rarityM[1], 10) : null,
                                afflatus: affM ? affM[1] : '',
                                dmg_type: dmgM ? dmgM[1] : '',
                                portrait_url,
                                skills,
                                inheritance
                            }};
                        }};
                        Promise.all(slugs.map(async (slug) => {{
                            let pdStatus = 0;
                            try {{
                                const r = await fetchWithTimeout('/page-data/re1999/characters/' + slug + '/page-data.json');
                                pdStatus = r.status;
                                if (r.ok) {{
                                    const pd = await r.json();
                                    return {{slug, ok: true, mode: 'json', pd}};
                                }}
                            }} catch (e) {{}}
                            try {{
                                const r2 = await fetchWithTimeout('/re1999/characters/' + slug);
                                if (!r2.ok) return {{slug, ok: false, status: r2.status, pdStatus}};
                                const html = await r2.text();
                                const domObj = parseHtmlChar(html, slug);
                                return {{slug, ok: true, mode: 'dom', domObj, pdStatus}};
                            }} catch (e2) {{
                                return {{slug, ok: false, status: 0, pdStatus}};
                            }}
                        }})).then((items) => {{
                            window.__r1999Batch = {{done: true, items}};
                        }}).catch(() => {{
                            window.__r1999Batch = {{done: true, items: []}};
                        }});
                    }})();
                    """
                    self.web_view.page().runJavaScript(js_batch)
                    QTimer.singleShot(250, _poll_batch)

                def _poll_batch() -> None:
                    self.web_view.page().runJavaScript(
                        "JSON.stringify(window.__r1999Batch || {done: false})",
                        _on_batch_polled,
                    )

                def _on_batch_polled(raw_b: Any) -> None:
                    try:
                        res = json.loads(str(raw_b or "{}"))
                    except Exception:
                        res = {}
                    if not res.get("done"):
                        state["polls"] += 1
                        if state["polls"] >= 60:
                            self._append_log("WARN", f"Prydwen Sync: lô tới {state['idx']}/{total} quá thời gian (15s), bỏ qua chuyển tiếp...")
                            QTimer.singleShot(80, _run_next_batch)
                            return
                        QTimer.singleShot(250, _poll_batch)
                        return

                    parsed_batch: list[dict[str, Any]] = []
                    img_jobs: list[dict[str, str]] = []
                    for item in res.get("items") or []:
                        slug = str(item.get("slug", ""))
                        if not item.get("ok"):
                            self._append_log("WARN", f"Prydwen Sync lỗi ({slug}): json={item.get('pdStatus')} html={item.get('status')}")
                            continue
                        if item.get("mode") == "dom":
                            detail = parse_prydwen_dom_character(item.get("domObj") or {}, fallback_slug=slug)
                        else:
                            detail = parse_prydwen_character_detail(item.get("pd") or {}, fallback_slug=slug)
                        if detail is None:
                            continue
                        parsed_batch.append(detail)
                        char_dir = assets_root / slug
                        if detail.get("portrait_url") and not (char_dir / "portrait.png").exists():
                            img_jobs.append({"url": detail["portrait_url"], "dest": str(char_dir / "portrait.png")})
                        for sk in detail.get("skills") or []:
                            slot_safe = re.sub(r"[^a-z0-9_]+", "_", str(sk.get("slot", "skill")).lower()).strip("_") or "skill"
                            dest_f = char_dir / f"{slot_safe}.png"
                            if sk.get("image_url") and not dest_f.exists():
                                img_jobs.append({"url": sk["image_url"], "dest": str(dest_f)})

                    if parsed_batch:
                        state["saved_chars"] += store.save_characters(parsed_batch)

                    if not img_jobs:
                        self._append_log("INFO", f"Prydwen Sync: {state['idx']}/{total} nhân vật (0 ảnh mới | Tổng: {state['saved_imgs']} ảnh)...")
                        QTimer.singleShot(80, _run_next_batch)
                        return

                    self._append_log("INFO", f"Prydwen Sync: đã đọc lô tới {state['idx']}/{total}, đang tải {len(img_jobs)} ảnh...")
                    dl_state = {"done": False, "ok": 0}

                    def _bg_download() -> None:
                        from concurrent.futures import ThreadPoolExecutor

                        def _one(j: dict[str, str]) -> int:
                            return 1 if download_prydwen_image(j["url"], Path(j["dest"])) is not None else 0

                        with ThreadPoolExecutor(max_workers=4) as pool:
                            dl_state["ok"] = sum(pool.map(_one, img_jobs))
                        dl_state["done"] = True

                    threading.Thread(target=_bg_download, daemon=True).start()

                    def _wait_dl() -> None:
                        if not dl_state["done"]:
                            QTimer.singleShot(150, _wait_dl)
                            return
                        state["saved_imgs"] += dl_state["ok"]
                        self._append_log(
                            "INFO",
                            f"Prydwen Sync: {state['idx']}/{total} nhân vật (+{dl_state['ok']}/{len(img_jobs)} ảnh | Tổng: {state['saved_imgs']} ảnh)",
                        )
                        QTimer.singleShot(80, _run_next_batch)

                    QTimer.singleShot(150, _wait_dl)

                _run_next_batch()
            except Exception as exc:
                self._prydwen_sync_running = False
                self._append_log("WARN", f"Sync Prydwen lỗi: {exc}")

        self.web_view.page().runJavaScript(js_list, _on_list_done)

    def _sync_prydwen_guides_from_webview(self) -> None:
        if self.web_view is None:
            self._append_log("WARN", "Cần PySide6 WebEngine để Sync Guides trực tiếp.")
            return
        if getattr(self, "_prydwen_sync_running", False):
            self._append_log("INFO", "Đang có tiến trình Sync Prydwen chạy, vui lòng đợi hoàn tất...")
            return
        cur_url = self.web_view.url().toString()
        if "prydwen.gg/re1999/guides" not in cur_url:
            self.web_view.setUrl(QUrl("https://www.prydwen.gg/re1999/guides"))
            self._append_log("INFO", "Đang mở Prydwen Guides... hãy bấm lại '📚 Sync Guides' sau khi trang tải xong.")
            return

        self._prydwen_sync_running = True
        self._append_log("INFO", "Prydwen Guides: đang lấy danh sách toàn bộ bài hướng dẫn A-Z...")

        js_links = """
        (() => {
            const links = Array.from(document.querySelectorAll('a[href*="/re1999/guides/"]'));
            const seen = new Set();
            const out = [];
            for (const a of links) {
                const href = a.getAttribute('href') || '';
                const slug = (href.split('/re1999/guides/')[1] || '').replace(/\\/+$/, '').split('?')[0];
                if (!slug || seen.has(slug)) continue;
                seen.add(slug);
                out.push({slug, title: (a.innerText || slug).trim(), url: a.href});
            }
            return JSON.stringify(out);
        })();
        """

        def _on_links_done(raw: Any) -> None:
            try:
                from core.autonomous.prydwen_sync import (
                    PrydwenGuidesStore,
                    download_prydwen_image,
                    parse_prydwen_guide_dom,
                )

                items = json.loads(str(raw or "[]"))
                slugs = [str(x.get("slug", "")).strip() for x in items if x.get("slug")]
                if not slugs:
                    self._prydwen_sync_running = False
                    self._append_log("WARN", "Prydwen Guides: chưa thấy link guide nào trên trang.")
                    return

                store = PrydwenGuidesStore(ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "prydwen_guides.json")
                assets_root = ROOT_DIR / "datasets" / "cv_classifier" / "prydwen_guides"
                total = len(slugs)
                batch_size = 3
                state = {"idx": 0, "saved_guides": 0, "saved_imgs": 0}
                self._append_log("INFO", f"Prydwen Guides: bắt đầu cào {total} bài hướng dẫn & hình ảnh...")

                def _next_batch() -> None:
                    if not getattr(self, "_prydwen_sync_running", False):
                        return
                    start = state["idx"]
                    if start >= total:
                        self._prydwen_sync_running = False
                        self._append_log(
                            "INFO",
                            f"Prydwen Guides HOÀN TẤT: {state['saved_guides']}/{total} bài, "
                            f"{state['saved_imgs']} ảnh -> datasets/cv_classifier/prydwen_guides/",
                        )
                        return

                    batch_slugs = slugs[start : start + batch_size]
                    state["idx"] = start + len(batch_slugs)
                    js_fetch = f"""
                    (() => {{
                        window.__r1999Guides = {{done: false, items: []}};
                        const slugs = {json.dumps(batch_slugs)};
                        const parseGuide = (html, slug) => {{
                            const doc = new DOMParser().parseFromString(html, 'text/html');
                            const h1 = doc.querySelector('h1');
                            const title = (h1 ? h1.textContent : slug).replace(/\\s+/g, ' ').trim();
                            let mainEl = doc.querySelector('.single-guide, .guide-content, main, article') || doc.body;
                            if (mainEl && mainEl.querySelectorAll('p, li').length < 2) {{
                                mainEl = doc.body;
                            }}
                            const sections = [];
                            const blocks = Array.from(mainEl.querySelectorAll('h2, h3, h4, p, li, blockquote'));
                            let curHeading = 'Overview';
                            let buf = [];
                            for (const el of blocks) {{
                                if (el.closest('nav, header, footer, .sidebar, .menu')) continue;
                                const tag = el.tagName.toLowerCase();
                                const txt = (el.textContent || '').replace(/\\s+/g, ' ').trim();
                                if (!txt || txt.length < 3) continue;
                                if (tag === 'h2' || tag === 'h3' || tag === 'h4') {{
                                    if (buf.length) {{
                                        sections.push({{heading: curHeading, text: buf.join(' ')}});
                                        buf = [];
                                    }}
                                    curHeading = txt;
                                }} else {{
                                    buf.push(txt);
                                }}
                            }}
                            if (buf.length) sections.push({{heading: curHeading, text: buf.join(' ')}});
                            const image_urls = [];
                            const seenImgs = new Set();
                            const pushImg = (raw) => {{
                                if (!raw) return;
                                const s = raw.trim().split(/\\s+/)[0];
                                if (!s || s.startsWith('data:image/svg')) return;
                                if (/logo|discord|kofi|twitter|youtube|favicon|patreon/i.test(s)) return;
                                if (!seenImgs.has(s)) {{
                                    seenImgs.add(s);
                                    image_urls.push(s);
                                }}
                            }};
                            for (const im of Array.from(mainEl.querySelectorAll('img'))) {{
                                if (im.closest('nav, header, footer, .sidebar')) continue;
                                pushImg(im.getAttribute('src') || '');
                                pushImg(im.getAttribute('data-src') || '');
                                pushImg(im.getAttribute('data-lazy-src') || '');
                                pushImg(im.getAttribute('srcset') || '');
                            }}
                            for (const srcEl of Array.from(mainEl.querySelectorAll('picture source'))) {{
                                if (srcEl.closest('nav, header, footer, .sidebar')) continue;
                                pushImg(srcEl.getAttribute('srcset') || '');
                                pushImg(srcEl.getAttribute('data-srcset') || '');
                            }}
                            return {{slug, title, sections, image_urls}};
                        }};
                        Promise.all(slugs.map(async (slug) => {{
                            const ctrl = new AbortController();
                            const t = setTimeout(() => ctrl.abort(), 10000);
                            try {{
                                const r = await fetch('/re1999/guides/' + slug, {{credentials: 'include', signal: ctrl.signal}});
                                if (!r.ok) return {{slug, ok: false}};
                                const html = await r.text();
                                return {{slug, ok: true, domObj: parseGuide(html, slug)}};
                            }} catch (e) {{
                                return {{slug, ok: false}};
                            }} finally {{
                                clearTimeout(t);
                            }}
                        }})).then((items) => {{
                            window.__r1999Guides = {{done: true, items}};
                        }}).catch(() => {{
                            window.__r1999Guides = {{done: true, items: []}};
                        }});
                    }})();
                    """
                    self.web_view.page().runJavaScript(js_fetch)
                    QTimer.singleShot(250, _poll_batch)

                def _poll_batch() -> None:
                    self.web_view.page().runJavaScript(
                        "JSON.stringify(window.__r1999Guides || {done: false})",
                        _on_polled,
                    )

                def _on_polled(raw_b: Any) -> None:
                    try:
                        res = json.loads(str(raw_b or "{}"))
                    except Exception:
                        res = {}
                    if not res.get("done"):
                        state["polls"] = state.get("polls", 0) + 1
                        if state["polls"] >= 60:
                            self._append_log("WARN", f"Prydwen Guides: lô tới {state['idx']}/{total} quá thời gian (15s), bỏ qua chuyển tiếp...")
                            state["polls"] = 0
                            QTimer.singleShot(80, _next_batch)
                            return
                        QTimer.singleShot(250, _poll_batch)
                        return
                    state["polls"] = 0

                    parsed_list: list[dict[str, Any]] = []
                    img_jobs: list[tuple[str, Path]] = []
                    for item in res.get("items") or []:
                        if not item.get("ok"):
                            continue
                        g = parse_prydwen_guide_dom(item.get("domObj") or {}, fallback_slug=str(item.get("slug", "")))
                        if g is None:
                            continue
                        g_dir = assets_root / g["slug"]
                        local_imgs: list[str] = []
                        for i_idx, img_u in enumerate(g.get("image_urls") or [], start=1):
                            dest = g_dir / f"img_{i_idx:02d}.png"
                            local_imgs.append(str(dest))
                            if not dest.exists():
                                img_jobs.append((img_u, dest))
                        g["local_images"] = local_imgs
                        parsed_list.append(g)

                    if parsed_list:
                        state["saved_guides"] += store.save_guides(parsed_list)

                    if not img_jobs:
                        self._append_log("INFO", f"Prydwen Guides: {state['idx']}/{total} bài (Tổng: {state['saved_imgs']} ảnh)...")
                        QTimer.singleShot(80, _next_batch)
                        return

                    self._append_log("INFO", f"Prydwen Guides: đã đọc lô tới {state['idx']}/{total}, đang tải {len(img_jobs)} ảnh...")
                    dl_state = {"done": False, "ok": 0}

                    def _bg_dl() -> None:
                        from concurrent.futures import ThreadPoolExecutor

                        def _one(pair: tuple[str, Path]) -> int:
                            return 1 if download_prydwen_image(pair[0], pair[1]) is not None else 0

                        with ThreadPoolExecutor(max_workers=4) as pool:
                            dl_state["ok"] = sum(pool.map(_one, img_jobs))
                        dl_state["done"] = True

                    threading.Thread(target=_bg_dl, daemon=True).start()

                    def _wait_dl() -> None:
                        if not dl_state["done"]:
                            QTimer.singleShot(150, _wait_dl)
                            return
                        state["saved_imgs"] += dl_state["ok"]
                        self._append_log(
                            "INFO",
                            f"Prydwen Guides: {state['idx']}/{total} bài (+{dl_state['ok']}/{len(img_jobs)} ảnh | Tổng: {state['saved_imgs']} ảnh)",
                        )
                        QTimer.singleShot(80, _next_batch)

                    QTimer.singleShot(150, _wait_dl)

                _next_batch()
            except Exception as exc:
                self._prydwen_sync_running = False
                self._append_log("WARN", f"Sync Guides lỗi: {exc}")

        self.web_view.page().runJavaScript(js_links, _on_links_done)

    def _learn_from_video_or_youtube(self) -> None:
        choice, ok = QInputDialog.getItem(
            self,
            "Học Dataset Gameplay",
            "Chọn nguồn video để phân tích & train ActionPolicyNN:",
            ["YouTube URL (Gemini phân tích)", "File Video (.mp4 / .webm) trên máy"],
            0,
            False,
        )
        if not ok:
            return
        ds_path = ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "combat_dataset.jsonl"
        nn_path = ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "action_policy_nn.json"

        if choice.startswith("YouTube"):
            url, ok_u = QInputDialog.getText(self, "YouTube URL", "Dán link YouTube gameplay Reverse: 1999:")
            if not ok_u or not url.strip():
                return

            def _yt_worker() -> None:
                try:
                    from core.autonomous.video_dataset import analyze_youtube_url_with_gemini, train_policy_from_dataset

                    self._append_log("INFO", f"Đang phân tích video YouTube qua Gemini: {url.strip()} ...")
                    added = analyze_youtube_url_with_gemini(url.strip(), ds_path)
                    trained, _ = train_policy_from_dataset(ds_path, nn_path)
                    self._append_log("INFO", f"Hoàn tất YouTube! Thêm {added} mẫu, đã train {trained} bước vào action_policy_nn.json.")
                except Exception as exc:
                    self._append_log("ERROR", f"Lỗi phân tích YouTube: {exc}")

            threading.Thread(target=_yt_worker, daemon=True).start()
        else:
            f_path, _ = QFileDialog.getOpenFileName(
                self, "Chọn video gameplay Reverse: 1999", str(self._get_recordings_dir()), "Videos (*.mp4 *.webm *.mkv)"
            )
            if not f_path:
                return

            def _vid_worker() -> None:
                try:
                    from core.autonomous.video_dataset import analyze_local_video, train_policy_from_dataset

                    self._append_log("INFO", f"Đang trích xuất frame & OCR từ {Path(f_path).name} ...")
                    added = analyze_local_video(Path(f_path), ds_path)
                    trained, _ = train_policy_from_dataset(ds_path, nn_path)
                    self._append_log("INFO", f"Hoàn tất Video! Thêm {added} mẫu, đã train {trained} bước vào action_policy_nn.json.")
                except Exception as exc:
                    self._append_log("ERROR", f"Lỗi phân tích Video: {exc}")

            threading.Thread(target=_vid_worker, daemon=True).start()

    def _pause_autoplay(self) -> None:
        self.auto_player.toggle_pause()

    def _stop_autoplay(self) -> None:
        self.auto_player.stop(emergency=False)
        if hasattr(self, "obs_cb"):
            self.observer.set_enabled(self.obs_cb.isChecked())

    def _on_autoplay_status(self, st: dict[str, Any]) -> None:
        status = str(st.get("status", "IDLE"))
        runs_done = int(st.get("runs_done", 0))
        max_runs = int(st.get("max_runs", 5))
        screen = str(st.get("screen", "-"))
        self.badge_bot.setText(status)
        self.ap_status_lbl.setText(f"Trạng thái: {status}  |  Lượt: {runs_done}/{max_runs}  |  Màn hình: {screen}")
        self.lbl_state.setText(f"Auto Play: {status}  |  Lượt: {runs_done}/{max_runs}  |  Screen: {screen}")

    def _build_thought_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        lbl = QLabel("SUY NGHĨ PRE-ACTION & KHUYẾN NGHỊ")
        lbl.setObjectName("SectionTitle")
        hdr.addWidget(lbl)
        hdr.addStretch(1)
        btn_clr = QPushButton("🧹 Xóa")
        btn_clr.clicked.connect(lambda: self.thought_out.clear())
        hdr.addWidget(btn_clr)
        lay.addLayout(hdr)

        self.thought_out = QTextEdit()
        self.thought_out.setReadOnly(True)
        self.thought_out.setPlaceholderText(
            "Luồng suy nghĩ Pre-Action của AI sẽ hiển thị tại đây khi Auto Play chạy:\n"
            "👁️ NHÌN THẤY (pha, bài, Bloodtithe, HP, Buff/Debuff)\n"
            "🧠 PHÂN TÍCH (ràng buộc, rủi ro, dự đoán)\n"
            "🎯 KHUYẾN NGHỊ (hành động được chọn & áp dụng)"
        )
        lay.addWidget(self.thought_out, 1)
        return tab

    def _build_rules_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        log_hdr = QHBoxLayout()
        lbl = QLabel("LIVE LOG STREAM")
        lbl.setObjectName("SectionTitle")
        log_hdr.addWidget(lbl)
        log_hdr.addStretch(1)
        self.log_filter = QComboBox()
        self.log_filter.addItems(["ALL", "INFO", "WARN", "ERROR"])
        self.log_filter.currentTextChanged.connect(self._render_logs)
        log_hdr.addWidget(self.log_filter)
        lay.addLayout(log_hdr)

        self.log_out = QTextEdit()
        self.log_out.setReadOnly(True)
        lay.addWidget(self.log_out, 1)
        return tab

    def _connect_signals(self) -> None:
        self._bridge.log_line.connect(self._on_explore_line)
        self._bridge.portrait_ready.connect(self._on_portrait_ready)
        self._bridge.db_cli_done.connect(self._on_db_cli_done)
        self._bridge.item_icon_ready.connect(self._on_item_icon_ready)
        self._bridge.chat_reply_ready.connect(self._on_chat_reply_ready)
        self._bridge.roster_updated.connect(self._on_roster_updated)
        self._bridge.autoplay_status.connect(self._on_autoplay_status)

    # ------------------------------------------------------------------
    # Window Embedding & Auto-Embed
    # ------------------------------------------------------------------
    def _on_left_tab_changed(self, idx: int) -> None:
        if idx == 0:
            QTimer.singleShot(40, self.viewport_host._focus_game_with_qt_clear)
        elif idx == 2 and self.web_view is not None:
            QTimer.singleShot(40, self.web_view.setFocus)

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowActivate and self.left_tabs.currentIndex() == 0:
            QTimer.singleShot(40, self.viewport_host._focus_game_with_qt_clear)

    def _sync_game_keyboard_focus(self) -> None:
        """Keep Win32 keyboard focus on the embedded game whenever Live Game is active and user isn't typing in a sidebar field."""
        if sys.platform != "win32" or not self.embedder.is_embedded:
            return
        if not self.isActiveWindow() or self.left_tabs.currentIndex() != 0:
            return
        fw = QApplication.focusWidget()
        if not self.viewport_host.underMouse() and isinstance(fw, (QLineEdit, QTextEdit, QComboBox)):
            return
        hwnd = self.embedder.embedded_hwnd
        if hwnd and int(ctypes.windll.user32.GetFocus() or 0) != hwnd:
            self.viewport_host._focus_game_with_qt_clear()

    def _auto_embed_tick(self) -> None:
        if sys.platform == "win32" and not self.embedder.is_embedded:
            self._embed_game_window(silent=True)

    def _embed_game_window(self, silent: bool = False) -> bool:
        if sys.platform != "win32":
            return False
        try:
            gm = GameManager(DATA_ROOT)
            game = gm.load_game(self.game_id)
            found = find_window(game.window_title_pattern) if game.window_title_pattern else None
        except Exception as exc:
            if not silent:
                self._append_log("ERROR", f"Embed error: {exc}")
            return False
        if found is None:
            if not silent:
                self._append_log("WARN", "Chưa tìm thấy cửa sổ 'Reverse: 1999' để nhúng.")
            return False
        hwnd, title = found
        cw, ch = self.viewport_host._physical_size()
        ok = self.embedder.embed(hwnd, int(self.viewport_host.winId()), cw, ch)
        if ok:
            self.viewport_host.placeholder.hide()
            QTimer.singleShot(80, self.viewport_host.sync_embedded_size)
            self._append_log("INFO", f"Đã nhúng '{title}' vào Live Game ({cw}x{ch}, 16:9).")
            return True
        if not silent:
            self._append_log("WARN", f"Windows từ chối SetParent cho '{title}' (kiểm tra quyền Admin).")
        return False

    def _detach_game_window(self) -> None:
        if self.embedder.is_embedded:
            self.embedder.detach()
            self.viewport_host.placeholder.show()
            self._append_log("INFO", "Đã tách cửa sổ game khỏi Viewport.")

    # ------------------------------------------------------------------
    # Arcanist Grimoire & Web Hub
    # ------------------------------------------------------------------
    def _load_db(self) -> tuple[KornblumeDB, dict[str, dict[str, Any]]]:
        game_dir = ROOT_DIR / "games" / "reverse_1999"
        db = KornblumeDB(game_dir / "knowledge" / "kornblume")
        owned: dict[str, dict[str, Any]] = {}
        rpath = game_dir / "knowledge" / "roster.json"
        if rpath.exists():
            try:
                raw = json.loads(rpath.read_text(encoding="utf-8-sig"))
                for c in raw.get("characters", []):
                    if c.get("name"):
                        owned[str(c["name"]).strip().lower()] = c
            except Exception:
                pass
        return db, owned

    def _refresh_arcanists(self) -> None:
        db, owned = self._load_db()
        q = self.arc_search.text().strip().lower()
        af = self.arc_aff.currentText()
        rr = self.arc_rar.currentText()
        oo = self.arc_owned.isChecked()

        rows: list[tuple[str, str, str, str]] = []
        for a in sorted(db.arcanists, key=lambda x: (-int(x.get("Rarity", 0) or 0), str(x.get("Name", "")))):
            name = str(a.get("Name", ""))
            aff = str(a.get("Afflatus", ""))
            rar = str(a.get("Rarity", ""))
            own = owned.get(name.lower())
            if q and q not in name.lower():
                continue
            if af != "ALL" and aff.lower() != af.lower():
                continue
            if rr != "ALL" and rar != rr:
                continue
            if oo and own is None:
                continue
            rows.append((name, rar, aff, f"I{own.get('insight', 0)} Lv.{own.get('level', 1)}" if own else "-"))

        self.arc_table.setRowCount(len(rows))
        for i, (name, rar, aff, own_s) in enumerate(rows):
            color = QColor(RARITY_COLORS.get(rar, "#E2DDD5"))
            for col, val in enumerate((name, rar, aff, own_s)):
                item = QTableWidgetItem(val)
                if col in (0, 1):
                    item.setForeground(color)
                self.arc_table.setItem(i, col, item)

    def _on_arc_selected(self) -> None:
        row = self.arc_table.currentRow()
        if row < 0:
            return
        name_item = self.arc_table.item(row, 0)
        if not name_item:
            return
        name = name_item.text()
        db, owned = self._load_db()
        arc = db.get_arcanist(name)
        if not arc:
            return
        self._load_portrait_async(arc.get("Id"), name)
        own = owned.get(name.lower())
        lines = [
            f"{arc['Name']}  ({arc.get('Rarity')}★ {arc.get('Afflatus')})",
            f"Owned: {'YES' if own else 'NO'}",
        ]
        if own:
            lines.append(
                f"Progress: I{own.get('insight', 0)} Lv.{own.get('level', 1)} | "
                f"Res Lv.{own.get('resonance_lv', 0)} | Psychube Lv.{own.get('psychube_lv', 0)}"
            )
        lines.append("\n-- Insight Materials --")
        for ins in arc.get("Insight", []) or []:
            lvl = ins.get("Id", "?")
            mats = ", ".join(f"{db.material_name(m['MaterialId'])} x{m['Amount']}" for m in ins.get("Materials", []))
            lines.append(f"  Insight {lvl}: {mats}")
        self.arc_detail_text.setPlainText("\n".join(lines))

    def _load_portrait_async(self, arc_id: Any, name: str) -> None:
        self._portrait_req_id += 1
        cur_req = self._portrait_req_id
        if not arc_id:
            self.arc_portrait.setPixmap(QPixmap())
            self.arc_portrait.setText(name)
            return
        cache_dir = ROOT_DIR / "logs" / "image_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"arc_{arc_id}.webp"

        def _worker() -> None:
            try:
                if not cache_file.exists():
                    for folder in ("i2", "icon"):
                        url = f"{KORNBLUME_IMG_BASE}/arcanists/{folder}/{arc_id}.webp"
                        try:
                            req = urllib.request.Request(url, headers={"User-Agent": "r1999-studio"})
                            cache_file.write_bytes(urllib.request.urlopen(req, timeout=10).read())
                            break
                        except Exception:
                            continue
                if not cache_file.exists():
                    return
                im = Image.open(cache_file).convert("RGBA")
                im.thumbnail((180, 220), Image.Resampling.LANCZOS)
                data = im.tobytes("raw", "RGBA")
                qimg = QImage(data, im.width, im.height, im.width * 4, QImage.Format.Format_RGBA8888).copy()
                self._bridge.portrait_ready.emit(cur_req, qimg)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_portrait_ready(self, req_id: int, qimg: Any) -> None:
        if req_id != self._portrait_req_id:
            return
        self.arc_portrait.setPixmap(QPixmap.fromImage(qimg))

    def _open_web_url(self, url: str) -> None:
        url = url.strip()
        if not url:
            return
        self.web_url_edit.setText(url)
        if self.web_view is not None:
            self.web_view.setUrl(QUrl(url))
        else:
            open_web_app_window(url)

    # ------------------------------------------------------------------
    # Planner, Explorer, BotWorker, Telemetry
    # ------------------------------------------------------------------
    def _load_planner_names(self) -> None:
        try:
            db = KornblumeDB(ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "kornblume")
            names = db.list_arcanist_names()
            if names:
                cur = self.plan_char.currentText() or "6"
                self.plan_char.clear()
                self.plan_char.addItems(names)
                self.plan_char.setCurrentText(cur)
                self._autofill_plan_from_roster(cur)
        except Exception:
            pass

    def _autofill_plan_from_roster(self, char_name: str) -> None:
        name = (char_name or "").strip().lower()
        if not name or not hasattr(self, "plan_owned_lbl"):
            return
        _, owned = self._load_db()
        own = owned.get(name)
        if own:
            ins = int(own.get("insight", 0) or 0)
            lv = int(own.get("level", 1) or 1)
            res = max(1, int(own.get("resonance_lv", 1) or 1))
            self.plan_fi.setText(str(ins))
            self.plan_fr.setText(str(res))
            self.plan_owned_lbl.setText(f"✓ Đang sở hữu: I{ins} Lv.{lv} • Res.{res} (tự điền mốc hiện tại)")
            self.plan_owned_lbl.setStyleSheet("color: #4ADE80; font-size: 11px;")
        else:
            self.plan_fi.setText("0")
            self.plan_fr.setText("1")
            self.plan_owned_lbl.setText("Chưa có trong roster.json (tính từ I0 • Res.1)")
            self.plan_owned_lbl.setStyleSheet("color: #9E9585; font-size: 11px;")

    def _on_roster_updated(self, summary: str) -> None:
        self._append_log("INFO", f"👁 Passive Sync: đã cập nhật {summary}")
        self._refresh_arcanists()
        self._autofill_plan_from_roster(self.plan_char.currentText())

    def _ask_ai_build_for_selected_char(self) -> None:
        name = self.plan_char.currentText().strip() or "6"
        fi = self.plan_fi.text().strip() or "0"
        ti = self.plan_ti.text().strip() or "3"
        fr = self.plan_fr.text().strip() or "1"
        tr = self.plan_tr.text().strip() or "10"
        euph = " (có Euphoria)" if self.plan_euph.isChecked() else ""
        prompt = (
            f"Tư vấn build tối ưu cho {name} từ Insight {fi}->{ti}, Resonance {fr}->{tr}{euph}: "
            "nên dùng Psychube nào, ưu tiên nâng gì và ghép với đội hình nào mạnh nhất?"
        )
        self.left_tabs.setCurrentIndex(3)
        self._chat_send_text(prompt)

    def _run_plan_char(self) -> None:
        args = [
            "--char", self.plan_char.currentText().strip() or "6",
            "--from-insight", self.plan_fi.text().strip() or "0",
            "--to-insight", self.plan_ti.text().strip() or "3",
            "--from-res", self.plan_fr.text().strip() or "1",
            "--to-res", self.plan_tr.text().strip() or "10",
        ]
        if self.plan_euph.isChecked():
            args.append("--euphoria")
        self._run_db_cli(args, f"FARM PLAN: {self.plan_char.currentText().strip()}", False)

    def _run_db_cli(self, extra: list[str], label: str, reload_names: bool) -> None:
        script = ROOT_DIR / "tools" / "r1999_db_planner.py"
        cmd = [sys.executable, "-u", str(script), "--game-id", self.game_id, *extra]
        if "--sync" in extra:
            self.plan_scroll.hide()
            self.plan_out.show()
            self.plan_out.setPlainText(f"=== {label} ===\n")

        def _worker() -> None:
            try:
                env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
                txt = (res.stdout or "") + (res.stderr or "")
                self._bridge.db_cli_done.emit(txt, reload_names)
            except Exception as exc:
                self._bridge.db_cli_done.emit(f"[ERROR] {exc}\n", False)

        threading.Thread(target=_worker, daemon=True).start()

    def _clear_plan_cards(self) -> None:
        self._item_icon_labels.clear()
        while self.plan_cards_lay.count():
            item = self.plan_cards_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _load_item_icon_async(self, item_id: Any, lbl: QLabel) -> None:
        if not item_id:
            return
        key = str(item_id)
        cache_dir = ROOT_DIR / "logs" / "image_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"item_{key}.webp"
        if cache_file.exists():
            try:
                im = Image.open(cache_file).convert("RGBA")
                im.thumbnail((36, 36), Image.Resampling.LANCZOS)
                qimg = QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4, QImage.Format.Format_RGBA8888).copy()
                lbl.setPixmap(QPixmap.fromImage(qimg))
                return
            except Exception:
                pass
        first_req = key not in self._item_icon_labels
        self._item_icon_labels.setdefault(key, []).append(lbl)
        if not first_req:
            return

        def _worker() -> None:
            try:
                url = f"{KORNBLUME_IMG_BASE}/items/{key}.webp"
                req = urllib.request.Request(url, headers={"User-Agent": "r1999-studio"})
                cache_file.write_bytes(urllib.request.urlopen(req, timeout=10).read())
                im = Image.open(cache_file).convert("RGBA")
                im.thumbnail((36, 36), Image.Resampling.LANCZOS)
                qimg = QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4, QImage.Format.Format_RGBA8888).copy()
                self._bridge.item_icon_ready.emit(key, qimg)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_item_icon_ready(self, key: str, qimg: Any) -> None:
        pix = QPixmap.fromImage(qimg)
        for lbl in self._item_icon_labels.get(key, []):
            try:
                lbl.setPixmap(pix)
            except RuntimeError:
                pass

    def _render_plan_cards(self, plan: dict[str, Any]) -> None:
        self._clear_plan_cards()
        self.plan_out.hide()
        self.plan_scroll.show()

        # 1. Summary Header Card
        hdr = QFrame()
        hdr.setObjectName("CardFrame")
        hl = QVBoxLayout(hdr)
        hl.setContentsMargins(10, 8, 10, 8)
        hl.setSpacing(3)
        title = QLabel(f"✦ {plan.get('character', '?')}  ({plan.get('rarity', '?')}★ {plan.get('afflatus', '')})")
        title.setObjectName("SectionTitle")
        hl.addWidget(title)
        meta = QLabel(f"{plan.get('goal_label', '')}  •  ⚡ {int(plan.get('total_stamina_needed', 0)):,} Activity")
        meta.setStyleSheet("color: #E5C158; font-weight: bold;")
        hl.addWidget(meta)
        self.plan_cards_lay.addWidget(hdr)

        # 2. Optimal Farm Stages
        stages = plan.get("stage_plan") or []
        if stages:
            st_lbl = QLabel("🗺 LỘ TRÌNH FARM TỐI ƯU")
            st_lbl.setObjectName("SectionTitle")
            self.plan_cards_lay.addWidget(st_lbl)
            for s in stages:
                sc = QFrame()
                sc.setObjectName("CardFrame")
                sl = QVBoxLayout(sc)
                sl.setContentsMargins(8, 6, 8, 6)
                sl.setSpacing(2)
                s_row = QHBoxLayout()
                s_name = str(s.get("stage", "?"))
                s_runs = int(s.get("runs", 0) or 0)
                top_s = QLabel(f"{s_name} ({s.get('category', 'Story')})  —  x{s_runs} runs  •  ⚡ {s.get('total_stamina', 0)}")
                top_s.setStyleSheet("color: #4ADE80; font-weight: bold;")
                s_row.addWidget(top_s, 1)
                btn_farm = QPushButton("▶ Farm")
                btn_farm.setObjectName("GoldButton")
                btn_farm.setFixedWidth(68)
                btn_farm.setToolTip("Nạp số lượt của ải này sang tab Auto Play")
                btn_farm.clicked.connect(lambda _c=False, st=s_name, rn=s_runs: self._send_stage_to_autoplay(st, rn))
                s_row.addWidget(btn_farm)
                sl.addLayout(s_row)
                drops = s.get("expected_drops") or {}
                if drops:
                    drop_str = ", ".join(f"{k} ~{v:.1f}" for k, v in list(drops.items())[:4])
                    dl = QLabel(drop_str)
                    dl.setObjectName("MutedText")
                    dl.setWordWrap(True)
                    sl.addWidget(dl)
                self.plan_cards_lay.addWidget(sc)

        # 3. Materials Grid with Icons
        mats = plan.get("materials_required") or {}
        non_stage = plan.get("non_stage_items") or {}
        if mats:
            m_lbl = QLabel(f"📦 NGUYÊN LIỆU CẦN ({len(mats)})")
            m_lbl.setObjectName("SectionTitle")
            self.plan_cards_lay.addWidget(m_lbl)

            grid_host = QWidget()
            grid = QGridLayout(grid_host)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(6)
            db = KornblumeDB(ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "kornblume")

            for idx, (m_name, qty) in enumerate(mats.items()):
                mc = QFrame()
                mc.setObjectName("CardFrame")
                ml = QHBoxLayout(mc)
                ml.setContentsMargins(6, 6, 6, 6)
                ml.setSpacing(6)

                icon_lbl = QLabel("◆")
                icon_lbl.setFixedSize(36, 36)
                icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                icon_lbl.setObjectName("MutedText")
                it = db.get_item(str(m_name))
                if it and it.get("Id"):
                    self._load_item_icon_async(it["Id"], icon_lbl)
                ml.addWidget(icon_lbl)

                txt_col = QVBoxLayout()
                txt_col.setSpacing(1)
                nl = QLabel(str(m_name))
                nl.setWordWrap(True)
                nl.setStyleSheet("font-weight: 600;")
                txt_col.addWidget(nl)
                ql = QLabel(f"x{int(qty):,}")
                ql.setStyleSheet("color: #E5C158; font-weight: bold;")
                txt_col.addWidget(ql)
                if m_name in non_stage:
                    src = non_stage[m_name].get("source", "")
                    if src:
                        slbl = QLabel(str(src))
                        slbl.setObjectName("MutedText")
                        slbl.setWordWrap(True)
                        txt_col.addWidget(slbl)
                ml.addLayout(txt_col, 1)
                grid.addWidget(mc, idx // 2, idx % 2)
            self.plan_cards_lay.addWidget(grid_host)

        self.plan_cards_lay.addStretch(1)

    def _on_db_cli_done(self, text: str, reload_names: bool) -> None:
        if not reload_names:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict) and "materials_required" in parsed:
                    self._render_plan_cards(parsed)
                    return
            except Exception:
                pass
        self.plan_scroll.hide()
        self.plan_out.show()
        self.plan_out.append(text)
        if reload_names:
            self._load_planner_names()
            self._refresh_arcanists()

    def _on_explore_line(self, line: str) -> None:
        self.exp_out.append(line)

    def _run_explore_cli(self, extra_args: list[str], label: str) -> None:
        if self._explore_proc is not None and self._explore_proc.poll() is None:
            QMessageBox.warning(self, "Busy", "Đang có tiến trình chạy. Bấm Stop hoặc F8 trước.")
            return
        cmd = [sys.executable, "-u", str(ROOT_DIR / "tools" / "r1999_explorer_cli.py"), "--game-id", self.game_id, *extra_args]
        self.exp_out.append(f"=== {label} ===")
        self._spawn_explore_proc(cmd, label)

    def _run_key_learner(self) -> None:
        if self._explore_proc is not None and self._explore_proc.poll() is None:
            QMessageBox.warning(self, "Busy", "Đang có tiến trình chạy. Bấm Stop hoặc F8 trước.")
            return
        cmd = [
            sys.executable, "-u", str(ROOT_DIR / "tools" / "r1999_keysettings_learner.py"),
            "--game-id", self.game_id, "--model", self.exp_model.currentText().strip() or "3.5-flash-lite",
        ]
        if self.embedder.is_embedded and self.embedder.embedded_hwnd:
            cmd.extend(["--hwnd", str(self.embedder.embedded_hwnd)])
        self.exp_out.append("=== LEARN KEY SETTINGS ===")
        self._spawn_explore_proc(cmd, "LEARN KEYS")

    def _spawn_explore_proc(self, cmd: list[str], label: str) -> None:
        def _worker() -> None:
            try:
                env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
                p = subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
                self._explore_proc = p
                assert p.stdout is not None
                for line in p.stdout:
                    self._bridge.log_line.emit(line.rstrip("\r\n"))
                rc = p.wait()
                self._bridge.log_line.emit(f"=== {label} exited (code={rc}) ===")
            except Exception as exc:
                self._bridge.log_line.emit(f"[ERROR] {exc}")
            finally:
                self._explore_proc = None

        threading.Thread(target=_worker, daemon=True).start()

    def _start_explore(self) -> None:
        args = [
            "--live", "--provider", self.exp_prov.currentText(),
            "--model", self.exp_model.currentText().strip(),
            "--max-steps", self.exp_steps.text().strip() or "60",
            "--max-no-new", self.exp_nonew.text().strip() or "10",
            "--settle-sec", self.exp_settle.text().strip() or "1.0",
            "--save",
        ]
        if self.exp_exec.isChecked():
            args.append("--execute")
        if self.exp_swipe.isChecked():
            args.append("--probe-scroll")
        if self.exp_caution.isChecked():
            args.append("--allow-caution")
        if self.exp_esc.isChecked():
            args.append("--backtrack-esc")
        if self.embedder.is_embedded and self.embedder.embedded_hwnd:
            args.extend(["--hwnd", str(self.embedder.embedded_hwnd)])
        self._run_explore_cli(args, "AUTO-EXPLORE")

    def _stop_explore(self) -> None:
        if self._explore_proc is not None and self._explore_proc.poll() is None:
            self._explore_proc.terminate()
            self.exp_out.append("=== STOPPED BY USER ===")

    def _load_flow_rules(self) -> None:
        try:
            gm = GameManager(DATA_ROOT)
            rules = gm.load_flow(self.game_id).get("rules", [])
            self.rules_table.setRowCount(len(rules))
            for i, r in enumerate(rules):
                vals = (str(r.get("priority", 0)), str(r.get("rule_id", "")), str(r.get("name", "")), "Yes" if r.get("enabled", True) else "No")
                for col, v in enumerate(vals):
                    self.rules_table.setItem(i, col, QTableWidgetItem(v))
        except Exception:
            pass

    def _start_worker(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.worker = BotWorker(self.cmd_queue, self.telemetry_queue, self.game_id)
        self.worker.start()

    def _toggle_pause(self) -> None:
        if self.worker and self.worker.is_alive():
            self.cmd_queue.put("RESUME" if self.worker._paused else "PAUSE")

    def _emergency_stop_all(self) -> None:
        self.cmd_queue.put("EMERGENCY_STOP")
        if self.auto_player.is_running:
            self.auto_player.stop(emergency=True)
        if self._explore_proc is not None and self._explore_proc.poll() is None:
            self._explore_proc.terminate()
            self._append_log("ERROR", "F8 EMERGENCY STOP: đã dừng Auto-Explore (không tắt game).")

    def _append_log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.telemetry_queue.put(TelemetryEvent("LOG", {"time": ts, "level": level, "message": message}))

    def _render_logs(self) -> None:
        flt = self.log_filter.currentText()
        lines = [f"[{t}] [{lvl}] {msg}" for t, lvl, msg in self._log_buffer if flt == "ALL" or lvl == flt]
        self.log_out.setPlainText("\n".join(lines[-200:]))
        sb = self.log_out.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _poll_telemetry(self) -> None:
        updated = False
        while True:
            try:
                ev = self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
            if ev.kind == "STATE":
                p = ev.payload
                status = str(p.get("bot_status", "IDLE"))
                self.badge_bot.setText(status)
                self.lbl_state.setText(
                    f"State: {status}  |  Elapsed: {p.get('elapsed', 0.0):.1f}s  |  Rule: {p.get('last_action', '-')}"
                )
            elif ev.kind == "THOUGHT":
                txt = str(ev.payload.get("text", "")).strip()
                if txt and hasattr(self, "thought_out"):
                    self.thought_out.append(txt)
                    sb = self.thought_out.verticalScrollBar()
                    sb.setValue(sb.maximum())
            elif ev.kind == "LOG":
                p = ev.payload
                line_txt = f"[{p.get('time', '')}] [{p.get('level', 'INFO')}] {p.get('message', '')}"
                self._log_buffer.append((str(p.get("time", "")), str(p.get("level", "INFO")), str(p.get("message", ""))))
                self._log_buffer = self._log_buffer[-400:]
                if hasattr(self, "ap_log") and ("Auto Play" in line_txt or "[DRY-RUN]" in line_txt or "[LIVE]" in line_txt):
                    self.ap_log.append(line_txt)
                updated = True
        if updated:
            self._render_logs()

    def _check_target_badge(self) -> None:
        try:
            gm = GameManager(DATA_ROOT)
            game = gm.load_game(self.game_id)
            if self.embedder.is_embedded and self.embedder.embedded_hwnd:
                geom = get_window_geometry(self.embedder.embedded_hwnd)
                self.badge_win.setText(f"EMBED: {geom.client_width}x{geom.client_height}")
                self.badge_win.setObjectName("BadgeGreen")
            else:
                cap = WindowCapturer(game.window_title_pattern, game.target_width, game.target_height)
                geom = cap.refresh_window()
                self.badge_win.setText(f"WIN: {geom.client_width}x{geom.client_height}")
                self.badge_win.setObjectName("BadgeGreen")
        except Exception:
            self.badge_win.setText("TARGET: NOT FOUND")
            self.badge_win.setObjectName("BadgeAmber")
        self.badge_win.style().unpolish(self.badge_win)
        self.badge_win.style().polish(self.badge_win)

    # ------------------------------------------------------------------
    # Native Gemini AI Chat Studio (CRUD, Usage, DB + Web Grounding)
    # ------------------------------------------------------------------
    def eventFilter(self, obj: Any, event: Any) -> bool:
        if hasattr(self, "chat_input") and obj is self.chat_input and event.type() == QEvent.Type.KeyPress:
            if event.matches(QKeySequence.StandardKey.Paste):
                if self._chat_try_paste_clipboard():
                    return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            ):
                self._chat_send_from_input()
                return True
        return super().eventFilter(obj, event)

    def _chat_try_paste_clipboard(self) -> bool:
        cb = QApplication.clipboard()
        md = cb.mimeData()
        if md is None:
            return False
        if md.hasImage():
            img = cb.image()
            if not img.isNull():
                up_dir = DATA_ROOT / "logs" / "chat_uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                out = up_dir / f"paste_{int(time.time() * 1000)}.png"
                img.save(str(out), "PNG")
                self._chat_add_attachment(out)
                return True
        if md.hasUrls():
            added = False
            for u in md.urls():
                if u.isLocalFile():
                    p = Path(u.toLocalFile())
                    if p.exists() and p.is_file():
                        self._chat_add_attachment(p)
                        added = True
            if added:
                return True
        return False

    def _chat_add_attachment(self, path: Path) -> None:
        import mimetypes

        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self._pending_attachments.append({"path": str(path), "name": path.name, "mime": mime})
        self._refresh_attachment_bar()

    def _chat_pick_files(self, file_filter: str) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Chọn tệp đính kèm cho Gemini AI", str(ROOT_DIR), file_filter)
        for f in files:
            self._chat_add_attachment(Path(f))

    def _chat_clear_attachments(self) -> None:
        self._pending_attachments.clear()
        self._refresh_attachment_bar()

    def _refresh_attachment_bar(self) -> None:
        n = len(self._pending_attachments)
        if n == 0:
            self.chat_attach_lbl.setText("")
            self.btn_att_clear.setVisible(False)
        else:
            names = ", ".join(a["name"] for a in self._pending_attachments[:3])
            extra = f" (+{n - 3})" if n > 3 else ""
            self.chat_attach_lbl.setText(f"📎 Đính kèm ({n}): {names}{extra}")
            self.btn_att_clear.setVisible(True)

    def _chat_copy_last_reply(self) -> None:
        if not self._active_chat_id:
            return
        sess = self._chat_store.get_session(self._active_chat_id)
        if not sess:
            return
        for m in reversed(sess.get("messages") or []):
            if m.get("role") == "model" and m.get("text"):
                QApplication.clipboard().setText(str(m["text"]))
                self._append_log("INFO", "Gemini AI: đã copy câu trả lời mới nhất vào clipboard.")
                return

    def _refresh_chat_list(self, select_first: bool = False, target_id: str | None = None) -> None:
        sessions = self._chat_store.list_sessions()
        if not sessions:
            sess = self._chat_store.create_session(model=self.chat_model.currentText().strip() or "3.5-flash-lite")
            sessions = [sess]
        self.chat_list.blockSignals(True)
        self.chat_list.clear()
        chosen_row = 0
        want_id = target_id or self._active_chat_id
        for i, s in enumerate(sessions):
            item = QListWidgetItem(str(s.get("title", "Chat")))
            item.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.chat_list.addItem(item)
            if want_id and s["id"] == want_id:
                chosen_row = i
        self.chat_list.blockSignals(False)
        if select_first or want_id:
            self.chat_list.setCurrentRow(chosen_row)
            self._on_chat_session_selected(self.chat_list.item(chosen_row))

    def _on_chat_session_selected(self, item: Any, _prev: Any = None) -> None:
        if item is None:
            return
        sid = str(item.data(Qt.ItemDataRole.UserRole))
        self._active_chat_id = sid
        sess = self._chat_store.get_session(sid)
        if sess:
            self.chat_model.blockSignals(True)
            self.chat_model.setCurrentText(str(sess.get("model", "3.5-flash-lite")))
            self.chat_model.blockSignals(False)
        self._render_chat_session()

    def _on_chat_model_changed(self, model_name: str) -> None:
        if self._active_chat_id:
            self._chat_store.set_model(self._active_chat_id, model_name.strip())

    def _chat_new_session(self) -> None:
        sess = self._chat_store.create_session(model=self.chat_model.currentText().strip() or "3.5-flash-lite")
        self._active_chat_id = sess["id"]
        self._refresh_chat_list(target_id=sess["id"])

    def _chat_rename_session(self) -> None:
        if not self._active_chat_id:
            return
        sess = self._chat_store.get_session(self._active_chat_id)
        cur = str(sess.get("title", "")) if sess else ""
        new_name, ok = QInputDialog.getText(self, "Đổi tên phiên chat", "Tên mới:", text=cur)
        if ok and new_name.strip():
            self._chat_store.rename_session(self._active_chat_id, new_name)
            self._refresh_chat_list(target_id=self._active_chat_id)

    def _chat_delete_session(self) -> None:
        if not self._active_chat_id:
            return
        self._chat_store.delete_session(self._active_chat_id)
        self._active_chat_id = None
        self._refresh_chat_list(select_first=True)

    @staticmethod
    def _inline_md(text: str) -> str:
        esc = html.escape(text)
        esc = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
            r"<a href='\2' style='color:#60A5FA;text-decoration:underline;'>\1</a>",
            esc,
        )
        esc = re.sub(
            r"`([^`]+)`",
            r"<code style='background:#1E2129;color:#E5C158;padding:1px 5px;border-radius:3px;font-family:Consolas,monospace;'>\1</code>",
            esc,
        )
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b style='color:#F3EAD8;'>\1</b>", esc)
        esc = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", esc)
        return esc

    @classmethod
    def _md_to_html(cls, text: str) -> str:
        lines = (text or "").replace("\r\n", "\n").split("\n")
        out: list[str] = []
        in_code = False
        code_buf: list[str] = []
        list_mode: str | None = None
        table_rows: list[list[str]] = []

        def _flush_list() -> None:
            nonlocal list_mode
            if list_mode:
                out.append(f"</{list_mode}>")
                list_mode = None

        def _flush_table() -> None:
            nonlocal table_rows
            if not table_rows:
                return
            out.append(
                "<table style='border-collapse:collapse;margin:6px 0;width:100%;font-size:12px;'>"
            )
            for r_idx, row in enumerate(table_rows):
                if r_idx == 1 and all(re.fullmatch(r":?-{2,}:?", c) for c in row):
                    continue
                tag = "th" if r_idx == 0 else "td"
                bg = "#26231B" if r_idx == 0 else ("#14171E" if r_idx % 2 == 1 else "#101319")
                fg = "#E5C158" if r_idx == 0 else "#E2DDD5"
                cells = "".join(
                    f"<{tag} style='border:1px solid #3A362E;padding:4px 8px;background:{bg};color:{fg};text-align:left;'>"
                    f"{cls._inline_md(c)}</{tag}>"
                    for c in row
                )
                out.append(f"<tr>{cells}</tr>")
            out.append("</table>")
            table_rows = []

        for raw in lines:
            stripped = raw.strip()
            if stripped.startswith("```"):
                _flush_list()
                _flush_table()
                if not in_code:
                    in_code = True
                    code_buf = []
                else:
                    code_html = html.escape("\n".join(code_buf))
                    out.append(
                        "<pre style='background:#0E1117;border:1px solid #3A362E;border-radius:5px;"
                        "padding:8px;color:#E5C158;font-family:Consolas,monospace;font-size:12px;"
                        f"white-space:pre-wrap;margin:6px 0;'>{code_html}</pre>"
                    )
                    in_code = False
                continue

            if in_code:
                code_buf.append(raw)
                continue

            if stripped.startswith("|") and "|" in stripped[1:]:
                _flush_list()
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                table_rows.append(cells)
                continue
            _flush_table()

            if not stripped:
                _flush_list()
                out.append("<div style='height:5px;'></div>")
                continue

            if re.fullmatch(r"[-*_]{3,}", stripped):
                _flush_list()
                out.append("<hr style='border:0;border-top:1px solid #3A362E;margin:6px 0;'>")
                continue

            hm = re.match(r"^(#{1,3})\s+(.+)$", stripped)
            if hm:
                _flush_list()
                lvl = len(hm.group(1))
                sz = {1: "16px", 2: "14px", 3: "13px"}[lvl]
                out.append(
                    f"<div style='color:#E5C158;font-weight:bold;font-size:{sz};margin:6px 0 3px 0;'>"
                    f"{cls._inline_md(hm.group(2))}</div>"
                )
                continue

            if stripped.startswith(">"):
                _flush_list()
                qtxt = stripped.lstrip(">").strip()
                out.append(
                    "<div style='border-left:3px solid #C5A059;padding-left:8px;color:#B8B0A0;"
                    f"margin:4px 0;'>{cls._inline_md(qtxt)}</div>"
                )
                continue

            bm = re.match(r"^[-*•]\s+(.+)$", stripped)
            if bm:
                if list_mode != "ul":
                    _flush_list()
                    list_mode = "ul"
                    out.append("<ul style='margin:3px 0 3px 18px;padding:0;'>")
                out.append(f"<li style='margin:2px 0;'>{cls._inline_md(bm.group(1))}</li>")
                continue

            nm = re.match(r"^\d+[.)]\s+(.+)$", stripped)
            if nm:
                if list_mode != "ol":
                    _flush_list()
                    list_mode = "ol"
                    out.append("<ol style='margin:3px 0 3px 18px;padding:0;'>")
                out.append(f"<li style='margin:2px 0;'>{cls._inline_md(nm.group(1))}</li>")
                continue

            _flush_list()
            out.append(f"<div style='margin:2px 0;'>{cls._inline_md(stripped)}</div>")

        _flush_list()
        _flush_table()
        if in_code and code_buf:
            out.append(
                "<pre style='background:#0E1117;border:1px solid #3A362E;padding:8px;color:#E5C158;'>"
                f"{html.escape(chr(10).join(code_buf))}</pre>"
            )
        return "".join(out)

    def _refresh_chat_models(self) -> None:
        try:
            live = list_available_gemini_models()
            if not live:
                self._append_log("WARN", "Gemini API không trả về model nào.")
                return
            cur = self.chat_model.currentText().strip()
            merged = list(CHAT_MODEL_OPTIONS) + [m for m in live if m not in CHAT_MODEL_OPTIONS]
            self.chat_model.blockSignals(True)
            self.chat_model.clear()
            self.chat_model.addItems(merged)
            if cur:
                self.chat_model.setCurrentText(cur)
            self.chat_model.blockSignals(False)
            self._append_log("INFO", f"Gemini API: đã quét {len(live)} model khả dụng trên key của bạn.")
        except Exception as exc:
            self._append_log("WARN", f"Không quét được model từ API: {exc}")

    def _render_chat_session(self) -> None:
        if not self._active_chat_id:
            return
        sess = self._chat_store.get_session(self._active_chat_id)
        if not sess:
            return
        u = sess.get("usage") or {}
        self.chat_usage_lbl.setText(
            f"Tokens: {int(u.get('prompt_tokens', 0)):,} in / {int(u.get('output_tokens', 0)):,} out  •  Total: {int(u.get('total_tokens', 0)):,}"
        )
        msgs = sess.get("messages") or []
        if not msgs:
            self.chat_browser.setHtml(
                "<div style='color:#9E9585;padding:18px;text-align:center;'>"
                "<b style='color:#E5C158;font-size:14px;'>✦ St. Pavlov Gemini Assistant (Reverse: 1999)</b><br><br>"
                "Đã kết nối trực tiếp tới <b>Kornblume DB + Roster</b> cục bộ và <b>Google Web Search</b>.<br>"
                "Hãy hỏi về build nhân vật, đội hình Limbo/Reveries, cốt truyện hoặc mẹo cày ải!"
                "</div>"
            )
            return

        blocks: list[str] = []
        for m in msgs:
            is_user = m.get("role") == "user"
            bg = "#232018" if is_user else "#171A21"
            border = "#C5A059" if is_user else "#3A362E"
            who = "Timekeeper" if is_user else "Gemini AI"
            who_color = "#E5C158" if is_user else "#4ADE80"
            body = self._md_to_html(str(m.get("text", "")))
            att_html = ""
            if m.get("attachments"):
                att_badges = " ".join(
                    f"<span style='background:#1E2129;color:#E5C158;padding:1px 6px;border-radius:4px;font-size:10px;'>"
                    f"📎 {html.escape(str(a.get('name', 'file')))}</span>"
                    for a in m["attachments"]
                )
                att_html = f"<div style='margin-bottom:4px;'>{att_badges}</div>"
            meta_html = ""
            if m.get("usage"):
                mu = m["usage"]
                meta_html += (
                    f"<div style='color:#9E9585;font-size:10px;margin-top:6px;'>"
                    f"Usage: {mu.get('prompt_tokens', 0)} in / {mu.get('output_tokens', 0)} out "
                    f"(Total {mu.get('total_tokens', 0)})</div>"
                )
            if m.get("sources"):
                links = " • ".join(
                    f"<a href='{html.escape(u_url)}' style='color:#60A5FA;'>{html.escape(u_title)}</a>"
                    for u_title, u_url in m["sources"]
                )
                meta_html += f"<div style='color:#9E9585;font-size:10px;margin-top:4px;'>🌐 Nguồn: {links}</div>"
            blocks.append(
                f"<div style='background:{bg};border:1px solid {border};border-radius:6px;"
                f"padding:8px 10px;margin-bottom:8px;'>"
                f"<div style='color:{who_color};font-weight:bold;font-size:11px;margin-bottom:4px;'>"
                f"{who} <span style='color:#9E9585;font-weight:normal;'>({m.get('time', '')})</span></div>"
                f"{att_html}<div style='color:#E2DDD5;line-height:1.45;'>{body}</div>{meta_html}</div>"
            )
        if self._chat_sending:
            blocks.append("<div style='color:#E5C158;padding:6px;'>⏳ Đang tra DB & hỏi Gemini...</div>")
        self.chat_browser.setHtml("".join(blocks))
        sb = self.chat_browser.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _chat_send_from_input(self) -> None:
        txt = self.chat_input.toPlainText().strip()
        if not txt and not self._pending_attachments:
            return
        if not txt:
            txt = "Phân tích nội dung đính kèm này."
        self.chat_input.clear()
        self._chat_send_text(txt)

    def _chat_send_text(self, text: str) -> None:
        if self._chat_sending:
            return
        if not self._active_chat_id:
            self._chat_new_session()
        sid = self._active_chat_id
        assert sid is not None
        atts = list(self._pending_attachments)
        self._pending_attachments.clear()
        self._refresh_attachment_bar()
        self._chat_store.append_message(sid, "user", text, attachments=atts)
        self._chat_sending = True
        self.btn_chat_send.setEnabled(False)
        self._refresh_chat_list(target_id=sid)
        self._render_chat_session()

        sess = self._chat_store.get_session(sid)
        history = list(sess.get("messages", [])) if sess else [{"role": "user", "text": text, "attachments": atts}]
        model = self.chat_model.currentText().strip() or "gemini-2.5-flash"
        use_db = self.chat_db_cb.isChecked()
        use_web = self.chat_web_cb.isChecked()
        game_dir = ROOT_DIR / "games" / "reverse_1999"

        def _worker() -> None:
            try:
                reply = send_gemini_chat(
                    history,
                    model=model,
                    game_dir=game_dir,
                    use_db_context=use_db,
                    use_web_search=use_web,
                )
                self._bridge.chat_reply_ready.emit(sid, reply, "")
            except Exception as exc:
                self._bridge.chat_reply_ready.emit(sid, None, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_chat_reply_ready(self, sid: str, reply: Any, err_msg: str) -> None:
        self._chat_sending = False
        self.btn_chat_send.setEnabled(True)
        if err_msg or reply is None:
            self._chat_store.append_message(sid, "model", f"[Lỗi Gemini API] {err_msg}")
        else:
            assert isinstance(reply, ChatReply)
            self._chat_store.append_message(
                sid,
                "model",
                reply.text,
                usage={
                    "prompt_tokens": reply.prompt_tokens,
                    "output_tokens": reply.output_tokens,
                    "total_tokens": reply.total_tokens,
                },
                sources=reply.sources,
            )
        if self._active_chat_id == sid:
            self._render_chat_session()

    def _toggle_recording(self) -> None:
        if self.recorder.is_recording:
            out = self.recorder.stop()
            self._update_rec_ui()
            if out is not None:
                self._append_log("INFO", f"Đã lưu video: {out}")
            return

        hwnd = self.embedder.embedded_hwnd
        if not hwnd:
            found = find_window(r"^Reverse:\s+1999$")
            hwnd = found[0] if found else None
        if not hwnd:
            QMessageBox.warning(self, "Record", "Chưa tìm thấy cửa sổ 'Reverse: 1999' để quay.")
            return
        try:
            geom = get_window_geometry(hwnd)
            rect = (geom.client_left, geom.client_top, geom.client_width, geom.client_height)
            out_dir = self._get_recordings_dir()
            out_path, backend = self.recorder.start(rect, out_dir, fps=30, hwnd=hwnd)
            self._update_rec_ui()
            self._append_log("INFO", f"Bắt đầu quay [{backend}] -> {out_path.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Record Error", str(exc))

    def _update_rec_ui(self) -> None:
        if self.recorder.is_recording:
            sec = int(self.recorder.elapsed_sec)
            mm, ss = divmod(sec, 60)
            self.btn_rec.setText(f"⏹ Rec {mm:02d}:{ss:02d}")
            if self.btn_rec.objectName() != "DangerButton":
                self.btn_rec.setObjectName("DangerButton")
                self.btn_rec.style().unpolish(self.btn_rec)
                self.btn_rec.style().polish(self.btn_rec)
        else:
            if self.btn_rec.text() != "⏺ Rec":
                self.btn_rec.setText("⏺ Rec")
            if self.btn_rec.objectName():
                self.btn_rec.setObjectName("")
                self.btn_rec.style().unpolish(self.btn_rec)
                self.btn_rec.style().polish(self.btn_rec)

    def _recorder_prefs_path(self) -> Path:
        return DATA_ROOT / "config" / "recorder_prefs.json"

    def _get_recordings_dir(self) -> Path:
        prefs = self._recorder_prefs_path()
        if prefs.exists():
            try:
                raw = json.loads(prefs.read_text(encoding="utf-8-sig"))
                custom = str(raw.get("output_dir", "")).strip()
                if custom:
                    return Path(custom)
            except Exception:
                pass
        return DATA_ROOT / "logs" / "recordings"

    def _choose_recordings_dir(self) -> None:
        cur = str(self._get_recordings_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu video quay", cur)
        if not chosen:
            return
        prefs = self._recorder_prefs_path()
        prefs.parent.mkdir(parents=True, exist_ok=True)
        prefs.write_text(json.dumps({"output_dir": chosen}, ensure_ascii=False, indent=2), encoding="utf-8")
        self.btn_clips.setToolTip(f"Mở thư mục lưu video: {chosen}")
        self._append_log("INFO", f"Đã đổi thư mục lưu video -> {chosen}")

    def _capture_smart_snapshot(self) -> None:
        hwnd = self.embedder.embedded_hwnd
        if not hwnd:
            self._append_log("WARN", "Chưa nhúng cửa sổ game để chụp Snapshot.")
            return
        from core.capture.recorder import _capture_hwnd_bgra

        bgra = _capture_hwnd_bgra(hwnd)
        if bgra is None:
            self._append_log("WARN", "Không chụp được khung hình cửa sổ game.")
            return
        frame_bgr = bgra[:, :, :3].copy()
        self._append_log("INFO", "📸 Đang phân tích ngữ cảnh & đẩy Snapshot lên GitHub...")

        def _worker() -> None:
            from core.autonomous.smart_snapshot import capture_and_archive_snapshot

            res = capture_and_archive_snapshot(frame_bgr, ROOT_DIR, push_git=True, cleanup_local=True)
            self._append_log("INFO" if res.ok else "ERROR", f"📸 Snapshot [{res.phase}]: {res.message}")

        threading.Thread(target=_worker, daemon=True).start()

    def _open_recordings_dir(self) -> None:
        rec_dir = self._get_recordings_dir()
        rec_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(rec_dir))  # type: ignore[attr-defined]

    def closeEvent(self, event: Any) -> None:
        for t in (
            self._telemetry_timer,
            self._badge_timer,
            self._auto_embed_timer,
            self._focus_guard_timer,
            self._rec_timer,
        ):
            t.stop()
        self.observer.stop()
        if self.auto_player.is_running:
            self.auto_player.stop(emergency=False)
        if self.recorder.is_recording:
            self.recorder.stop()
        if self._explore_proc is not None and self._explore_proc.poll() is None:
            self._explore_proc.terminate()
        self._detach_game_window()
        QApplication.processEvents()
        time.sleep(0.05)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(REVERSE_1999_QSS)
    win = Reverse1999StudioWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

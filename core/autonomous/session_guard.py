"""Stability & anti-loop guardrails for autonomous Reverse: 1999 sessions."""

from __future__ import annotations

import ctypes
import json
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class SessionGuardConfig:
    max_runtime_sec: float = 600.0  # 10 min default wall-clock cap (0 = disabled)
    max_vlm_calls: int = 40  # API budget cap per session (0 = disabled)
    max_static_frames: int = 4  # consecutive near-zero diff frames before halt
    static_diff_threshold: float = 0.002
    ping_pong_window: int = 10
    ping_pong_repeat_limit: int = 3


@dataclass
class SessionGuard:
    """Enforces runtime cap, VLM budget, ping-pong detection, freeze detection & session log."""

    config: SessionGuardConfig = field(default_factory=SessionGuardConfig)
    log_path: Path | None = None
    start_ts: float = field(default_factory=time.monotonic)
    vlm_calls: int = 0
    static_streak: int = 0
    recent_actions: deque[tuple[str, str]] = field(default_factory=lambda: deque(maxlen=10))
    blacklisted_actions: set[tuple[str, str]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.recent_actions = deque(maxlen=max(4, self.config.ping_pong_window))

    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self.start_ts)

    def check_limits(self) -> str | None:
        """Return a stop reason string if runtime or VLM budget is exceeded, else None."""
        if self.config.max_runtime_sec > 0 and self.elapsed_sec() >= self.config.max_runtime_sec:
            return f"max_runtime_sec exceeded ({self.elapsed_sec():.1f}s >= {self.config.max_runtime_sec:.0f}s)"
        if self.config.max_vlm_calls > 0 and self.vlm_calls >= self.config.max_vlm_calls:
            return f"max_vlm_calls exceeded ({self.vlm_calls} >= {self.config.max_vlm_calls})"
        return None

    def record_vlm_call(self, used_vlm: bool) -> None:
        if used_vlm:
            self.vlm_calls += 1

    def record_action(self, screen_id: str, hotspot_id: str) -> bool:
        """Record an action and return True if it triggers a ping-pong loop blacklist."""
        if not screen_id or not hotspot_id:
            return False
        key = (screen_id, hotspot_id)
        self.recent_actions.append(key)
        repeats = sum(1 for item in self.recent_actions if item == key)
        if repeats >= self.config.ping_pong_repeat_limit:
            self.blacklisted_actions.add(key)
            return True
        return False

    def is_blacklisted(self, screen_id: str, hotspot_id: str) -> bool:
        return (screen_id, hotspot_id) in self.blacklisted_actions

    def record_frame_diff(self, diff_ratio: float) -> bool:
        """Return True if the game appears frozen/static for too many consecutive actions."""
        if diff_ratio <= self.config.static_diff_threshold:
            self.static_streak += 1
        else:
            self.static_streak = 0
        return self.static_streak >= self.config.max_static_frames

    @staticmethod
    def is_window_healthy(hwnd: int | None, min_width: int = 200, min_height: int = 120) -> tuple[bool, str]:
        """Verify target Win32 window still exists and has a valid visible size."""
        if sys.platform != "win32" or not hwnd:
            return (True, "ok")
        user32 = ctypes.windll.user32
        if not user32.IsWindow(int(hwnd)):
            return (False, "target window closed")
        if user32.IsIconic(int(hwnd)):
            return (False, "target window minimized")
        from ctypes import wintypes

        rect = wintypes.RECT()
        user32.GetClientRect(int(hwnd), ctypes.byref(rect))
        cw = rect.right - rect.left
        ch = rect.bottom - rect.top
        if cw < min_width or ch < min_height:
            return (False, f"target window too small ({cw}x{ch})")
        return (True, "ok")

    def log_event(self, payload: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now().isoformat(timespec="seconds"), **payload}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


class SafeHotkeyRegistry:
    """Loads keybindings.json and blocks any key in `never_press_keys` or marked forbidden."""

    def __init__(self, bindings: dict[str, dict[str, Any]], never_press: set[str]) -> None:
        self.bindings = bindings
        self.never_press = {k.strip().lower() for k in never_press if k.strip()}

    @classmethod
    def from_file(cls, path: Path) -> SafeHotkeyRegistry:
        path = Path(path)
        if not path.exists():
            return cls({}, set())
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return cls(
            bindings=dict(raw.get("bindings", {})),
            never_press=set(raw.get("never_press_keys", [])),
        )

    def get_safe_key(self, tab: str, action: str) -> str | None:
        """Return the hotkey string only if it is NOT forbidden or in never_press_keys."""
        entry = self.bindings.get(tab, {}).get(action)
        if not isinstance(entry, dict):
            return None
        if str(entry.get("risk_level", "")).lower() == "forbidden":
            return None
        key = str(entry.get("key", "")).strip()
        if not key or key.lower() in self.never_press:
            return None
        return key

"""Safe input simulation controller (Foreground SendInput & Background PostMessage) + Global Hotkeys."""

from __future__ import annotations

import ctypes
import logging
import random
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
MK_LBUTTON = 0x0001

VK_MAP: dict[str, int] = {
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "enter": 0x0D,
    "t": ord("T"),
    "]": 0xDD,  # VK_OEM_6
    "1": ord("1"),
    "2": ord("2"),
    "3": ord("3"),
    "4": ord("4"),
    "5": ord("5"),
}


def _pack_lparam(x: int, y: int) -> int:
    """Pack (x, y) client coordinates into a 32-bit LPARAM."""
    return ((y & 0xFFFF) << 16) | (x & 0xFFFF)


def is_running_as_admin() -> bool:
    """Return True if the current process has Administrator privileges."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def ensure_foreground(hwnd: int | None) -> None:
    """Bring target window to foreground before sending SendInput events."""
    if not hwnd:
        return
    user32 = ctypes.windll.user32
    if user32.GetForegroundWindow() != hwnd:
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.08)


_PUL = ctypes.POINTER(ctypes.c_ulong)


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", _PUL),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", _PUL),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


def _send_input_click(sx: int, sy: int) -> None:
    user32 = ctypes.windll.user32
    sw = user32.GetSystemMetrics(0)
    sh = user32.GetSystemMetrics(1)
    nx = int(sx * 65535 / max(1, sw - 1))
    ny = int(sy * 65535 / max(1, sh - 1))
    extra = ctypes.c_ulong(0)
    move = _INPUT(type=0, union=_INPUT_UNION(mi=_MOUSEINPUT(nx, ny, 0, 0x8001, 0, ctypes.pointer(extra))))
    down = _INPUT(type=0, union=_INPUT_UNION(mi=_MOUSEINPUT(nx, ny, 0, 0x8002, 0, ctypes.pointer(extra))))
    up = _INPUT(type=0, union=_INPUT_UNION(mi=_MOUSEINPUT(nx, ny, 0, 0x8004, 0, ctypes.pointer(extra))))
    user32.SendInput(1, ctypes.byref(move), ctypes.sizeof(move))
    time.sleep(0.04)
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(down))
    time.sleep(random.uniform(0.05, 0.08))
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(up))


def _send_input_key(key: str) -> None:
    user32 = ctypes.windll.user32
    vk = VK_MAP.get(key.lower())
    if vk is None:
        vk = ord(key.upper()) if len(key) == 1 else 0
    scan = user32.MapVirtualKeyW(vk, 0)
    extra = ctypes.c_ulong(0)
    down = _INPUT(type=1, union=_INPUT_UNION(ki=_KEYBDINPUT(vk, scan, 0x0000, 0, ctypes.pointer(extra))))
    up = _INPUT(type=1, union=_INPUT_UNION(ki=_KEYBDINPUT(vk, scan, 0x0002, 0, ctypes.pointer(extra))))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(down))
    time.sleep(random.uniform(0.05, 0.07))
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(up))


@dataclass
class InputActionRecord:
    """Record of an executed or dry-run input action."""

    action_type: str
    target: str
    coords: tuple[int, int] | None
    key: str | None
    dry_run: bool
    timestamp: float


class InputController:
    """Sends mouse/keyboard actions with human-like delays and Dry-Run protection."""

    def __init__(
        self,
        target_width: int = 1280,
        target_height: int = 720,
        click_delay_range_ms: tuple[int, int] = (80, 180),
        allow_background_input: bool = False,
        restore_cursor: bool = False,
        dry_run: bool = True,
    ) -> None:
        self.target_width = target_width
        self.target_height = target_height
        self.click_delay_range_ms = click_delay_range_ms
        self.allow_background_input = allow_background_input
        self.restore_cursor = restore_cursor
        self.dry_run = dry_run
        self.history: list[InputActionRecord] = []

    def _random_delay(self) -> None:
        low, high = self.click_delay_range_ms
        time.sleep(random.uniform(low, high) / 1000.0)

    def _scale_to_client(
        self, x: int, y: int, client_size: tuple[int, int]
    ) -> tuple[int, int]:
        cw, ch = client_size
        return round(x * cw / self.target_width), round(y * ch / self.target_height)

    def click(
        self,
        x: int,
        y: int,
        target: str = "",
        hwnd: int | None = None,
        client_origin: tuple[int, int] = (0, 0),
        client_size: tuple[int, int] | None = None,
        jitter_px: int = 2,
    ) -> InputActionRecord:
        """Click at target-resolution (x, y), scaled to the actual client area."""
        jx = x + random.randint(-jitter_px, jitter_px) if jitter_px > 0 else x
        jy = y + random.randint(-jitter_px, jitter_px) if jitter_px > 0 else y
        jx = max(0, min(self.target_width - 1, jx))
        jy = max(0, min(self.target_height - 1, jy))

        size = client_size or (self.target_width, self.target_height)
        cx, cy = self._scale_to_client(jx, jy, size)

        record = InputActionRecord(
            action_type="click",
            target=target,
            coords=(jx, jy),
            key=None,
            dry_run=self.dry_run,
            timestamp=time.time(),
        )
        self.history.append(record)

        if self.dry_run:
            logger.info("[DRY-RUN] click target=%s target_xy=(%d,%d) client_xy=(%d,%d)", target, jx, jy, cx, cy)
            return record

        if self.allow_background_input and hwnd:
            lparam = _pack_lparam(cx, cy)
            user32 = ctypes.windll.user32
            user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lparam)
            time.sleep(random.uniform(0.03, 0.07))
            user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lparam)
        else:
            prev_pt = None
            if self.restore_cursor:
                pt = wintypes.POINT()
                if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                    prev_pt = (pt.x, pt.y)
            ensure_foreground(hwnd)
            sx = client_origin[0] + cx
            sy = client_origin[1] + cy
            _send_input_click(sx, sy)
            if prev_pt is not None:
                ctypes.windll.user32.SetCursorPos(prev_pt[0], prev_pt[1])

        self._random_delay()
        return record

    def press_key(
        self,
        key: str,
        target: str = "",
        hwnd: int | None = None,
    ) -> InputActionRecord:
        """Press a keyboard shortcut (either via PostMessage or pydirectinput)."""
        record = InputActionRecord(
            action_type="key",
            target=target,
            coords=None,
            key=key,
            dry_run=self.dry_run,
            timestamp=time.time(),
        )
        self.history.append(record)

        if self.dry_run:
            logger.info("[DRY-RUN] key=%s target=%s", key, target)
            return record

        if self.allow_background_input and hwnd:
            vk = VK_MAP.get(key.lower())
            if vk is None:
                raise ValueError(f"Unsupported background key mapping for '{key}'")
            user32 = ctypes.windll.user32
            user32.PostMessageW(hwnd, WM_KEYDOWN, vk, 0)
            time.sleep(random.uniform(0.03, 0.06))
            user32.PostMessageW(hwnd, WM_KEYUP, vk, 0)
        else:
            ensure_foreground(hwnd)
            _send_input_key(key)

        self._random_delay()
        return record

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        steps: int = 12,
        target: str = "camera_drag",
        hwnd: int | None = None,
        client_origin: tuple[int, int] = (0, 0),
        client_size: tuple[int, int] | None = None,
    ) -> InputActionRecord:
        """Smoothly drag from (x1, y1) to (x2, y2) in target resolution space."""
        record = InputActionRecord(
            action_type="drag",
            target=target,
            coords=(x2, y2),
            key=None,
            dry_run=self.dry_run,
            timestamp=time.time(),
        )
        self.history.append(record)

        if self.dry_run:
            logger.info("[DRY-RUN] drag (%d,%d) -> (%d,%d) target=%s", x1, y1, x2, y2, target)
            return record

        user32 = ctypes.windll.user32
        size = client_size or (self.target_width, self.target_height)
        cx1, cy1 = self._scale_to_client(x1, y1, size)
        cx2, cy2 = self._scale_to_client(x2, y2, size)

        if self.allow_background_input and hwnd:
            user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, _pack_lparam(cx1, cy1))
            time.sleep(0.03)
            for step in range(1, max(1, steps) + 1):
                t = step / max(1, steps)
                ix = round(cx1 + (cx2 - cx1) * t)
                iy = round(cy1 + (cy2 - cy1) * t)
                user32.PostMessageW(hwnd, WM_MOUSEMOVE, MK_LBUTTON, _pack_lparam(ix, iy))
                time.sleep(0.015)
            user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, _pack_lparam(cx2, cy2))
            self._random_delay()
            return record

        sx1, sy1 = client_origin[0] + cx1, client_origin[1] + cy1
        sx2, sy2 = client_origin[0] + cx2, client_origin[1] + cy2
        prev_pt = None
        if self.restore_cursor:
            pt = wintypes.POINT()
            if user32.GetCursorPos(ctypes.byref(pt)):
                prev_pt = (pt.x, pt.y)

        user32.SetCursorPos(sx1, sy1)
        time.sleep(0.03)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        for step in range(1, max(1, steps) + 1):
            t = step / max(1, steps)
            ix = round(sx1 + (sx2 - sx1) * t)
            iy = round(sy1 + (sy2 - sy1) * t)
            user32.SetCursorPos(ix, iy)
            time.sleep(0.015)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        if prev_pt is not None:
            user32.SetCursorPos(prev_pt[0], prev_pt[1])
        self._random_delay()
        return record


class GlobalHotkeyManager:
    """Registers system-wide emergency/pause hotkeys (F6/F7/F8)."""

    def __init__(self) -> None:
        self._registered: list[str] = []

    def register(
        self,
        hotkeys: dict[str, str],
        on_pause_resume: Callable[[], None] | None = None,
        on_stop_after_step: Callable[[], None] | None = None,
        on_emergency_halt: Callable[[], None] | None = None,
    ) -> bool:
        """Bind global hotkeys; returns False if keyboard hook cannot be installed."""
        try:
            import keyboard
        except ImportError:
            return False

        callbacks = {
            "PAUSE_RESUME": on_pause_resume,
            "STOP_AFTER_STEP": on_stop_after_step,
            "EMERGENCY_HALT": on_emergency_halt,
        }
        try:
            for action_name, cb in callbacks.items():
                key = hotkeys.get(action_name)
                if key and cb is not None:
                    keyboard.add_hotkey(key, cb)
                    self._registered.append(key)
            return True
        except Exception as exc:  # pragma: no cover - OS hook permission dependent
            logger.warning("Failed to register global hotkeys: %s", exc)
            return False

    def unregister_all(self) -> None:
        try:
            import keyboard

            for key in self._registered:
                keyboard.remove_hotkey(key)
        except Exception:
            pass
        self._registered.clear()

"""Diagnostic tool to test Windows mouse/keyboard input on the live NIKKE PC window."""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.window_capture import enable_dpi_awareness, find_window, get_window_geometry
from core.config_loader import ConfigManager
from core.input.controller import ensure_foreground, is_running_as_admin

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


def main() -> int:
    dpi = enable_dpi_awareness()
    admin = is_running_as_admin()
    print(f"DPI={dpi} | IsAdmin={admin}")

    cfg = ConfigManager(ROOT_DIR)
    settings = cfg.load_settings()
    found = find_window(settings["window"]["title_pattern"])
    if not found:
        print("NIKKE window not found!")
        return 1
    hwnd, title = found
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)
        time.sleep(0.4)

    geom = get_window_geometry(hwnd, title)
    print(f"Window '{title}' hwnd={hwnd} | Client=({geom.client_left}, {geom.client_top}, {geom.client_width}x{geom.client_height})")

    ensure_foreground(hwnd)
    fg = user32.GetForegroundWindow()
    print(f"Foreground hwnd={fg} (matches NIKKE: {fg == hwnd})")

    # Test moving cursor to safe spot (Outpost / Ark center or safe Lobby center)
    sx = geom.client_left + geom.client_width // 2
    sy = geom.client_top + geom.client_height // 2
    user32.SetCursorPos(sx, sy)
    time.sleep(0.08)

    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    print(f"Target ScreenXY=({sx}, {sy}) | Actual CursorXY=({pt.x}, {pt.y})")

    # Test harmless click at center
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(0.06)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    print("Sent SetCursorPos + mouse_event click at center!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

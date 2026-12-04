"""Window capture module using Windows Graphics Capture (WGC) with Client Area cropping."""

from __future__ import annotations

import ctypes
import re
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

import cv2
import numpy as np


def enable_dpi_awareness() -> str:
    """Enable Per-Monitor V2 DPI awareness on Windows."""
    if sys.platform != "win32":
        return "non-windows"
    user32 = ctypes.windll.user32
    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "per_monitor_v2"
    if hasattr(user32, "SetProcessDPIAware") and user32.SetProcessDPIAware():
        return "system_dpi_aware"
    return "unchanged"


@dataclass(frozen=True)
class WindowGeometry:
    """Screen and client-area geometry for the target game window."""

    hwnd: int
    title: str
    window_left: int
    window_top: int
    window_width: int
    window_height: int
    client_left: int
    client_top: int
    client_width: int
    client_height: int

    @property
    def client_offset_in_window(self) -> tuple[int, int]:
        """Offset (dx, dy) of the client area inside the full window capture."""
        return (
            max(0, self.client_left - self.window_left),
            max(0, self.client_top - self.window_top),
        )


def find_window(title_pattern: str) -> tuple[int, str] | None:
    """Find the first visible top-level window matching title_pattern (regex)."""
    user32 = ctypes.windll.user32
    matches: list[tuple[int, str]] = []
    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    regex = re.compile(title_pattern, re.IGNORECASE)

    def _cb(hwnd: int, _: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if title and regex.search(title):
            matches.append((int(hwnd), title))
        return True

    user32.EnumWindows(enum_proc(_cb), 0)
    return matches[0] if matches else None


def get_window_geometry(hwnd: int, title: str = "") -> WindowGeometry:
    """Query full window rect and client area rect in screen coordinates."""
    user32 = ctypes.windll.user32
    win_rect = wintypes.RECT()
    cli_rect = wintypes.RECT()
    pt = wintypes.POINT(0, 0)

    user32.GetWindowRect(hwnd, ctypes.byref(win_rect))
    user32.GetClientRect(hwnd, ctypes.byref(cli_rect))
    user32.ClientToScreen(hwnd, ctypes.byref(pt))

    return WindowGeometry(
        hwnd=hwnd,
        title=title,
        window_left=win_rect.left,
        window_top=win_rect.top,
        window_width=win_rect.right - win_rect.left,
        window_height=win_rect.bottom - win_rect.top,
        client_left=pt.x,
        client_top=pt.y,
        client_width=cli_rect.right - cli_rect.left,
        client_height=cli_rect.bottom - cli_rect.top,
    )


def crop_client_area(frame_bgr: np.ndarray, geom: WindowGeometry) -> np.ndarray:
    """Crop Windows titlebar and borders from a full-window WGC frame."""
    h, w = frame_bgr.shape[:2]
    # If frame already matches client dimensions, return as-is.
    if w == geom.client_width and h == geom.client_height:
        return frame_bgr

    dx, dy = geom.client_offset_in_window
    x1 = min(dx, max(0, w - 1))
    y1 = min(dy, max(0, h - 1))
    x2 = min(x1 + geom.client_width, w)
    y2 = min(y1 + geom.client_height, h)
    if x2 <= x1 or y2 <= y1:
        return frame_bgr
    return frame_bgr[y1:y2, x1:x2]


def normalize_resolution(
    frame_bgr: np.ndarray, target_width: int, target_height: int
) -> np.ndarray:
    """Resize client-area frame to target resolution (e.g. 1280x720) if needed."""
    h, w = frame_bgr.shape[:2]
    if w == target_width and h == target_height:
        return frame_bgr
    interp = cv2.INTER_AREA if (w > target_width or h > target_height) else cv2.INTER_CUBIC
    return cv2.resize(frame_bgr, (target_width, target_height), interpolation=interp)


def slice_roi(frame_bgr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> np.ndarray:
    """Slice [x1, y1, x2, y2] ROI from a frame safely (Single Capture, Multi-ROI Slice)."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    x1_c = max(0, min(int(x1), w))
    y1_c = max(0, min(int(y1), h))
    x2_c = max(x1_c, min(int(x2), w))
    y2_c = max(y1_c, min(int(y2), h))
    return frame_bgr[y1_c:y2_c, x1_c:x2_c]


class WindowCapturer:
    """Captures the target NIKKE window via WGC and normalizes to target resolution."""

    def __init__(
        self,
        title_pattern: str,
        target_width: int = 1280,
        target_height: int = 720,
    ) -> None:
        self.title_pattern = title_pattern
        self.target_width = target_width
        self.target_height = target_height
        self._last_geom: WindowGeometry | None = None
        enable_dpi_awareness()

    @property
    def last_geometry(self) -> WindowGeometry | None:
        return self._last_geom

    def refresh_window(self) -> WindowGeometry:
        """Locate the game window and verify it is not minimized."""
        found = find_window(self.title_pattern)
        if not found:
            raise RuntimeError(f"Game window matching '{self.title_pattern}' not found.")
        hwnd, title = found
        user32 = ctypes.windll.user32
        if user32.IsIconic(hwnd):
            # Auto-restore minimized window (SW_RESTORE = 9) so WGC can capture frames
            user32.ShowWindow(hwnd, 9)
            time.sleep(0.35)
        if user32.IsIconic(hwnd):
            raise RuntimeError(f"Game window '{title}' (hwnd={hwnd}) is minimized.")
        geom = get_window_geometry(hwnd, title)
        if geom.client_width <= 0 or geom.client_height <= 0:
            raise RuntimeError(f"Game window '{title}' has invalid client area.")
        self._last_geom = geom
        return geom

    def grab_frame(self, timeout_sec: float = 3.0) -> np.ndarray:
        """Capture one normalized BGR frame (target_width x target_height) via WGC."""
        from windows_capture import CaptureControl, Frame, InternalCaptureControl, WindowsCapture

        geom = self.refresh_window()
        done = threading.Event()
        holder: dict[str, object] = {}

        capture = WindowsCapture(
            cursor_capture=False,
            draw_border=None,  # Required on Windows 10 (toggling border throws error)
            window_hwnd=geom.hwnd,
        )

        @capture.event
        def on_frame_arrived(frame: Frame, capture_control: CaptureControl) -> None:
            if not done.is_set():
                holder["frame"] = frame.convert_to_bgr().frame_buffer.copy()
                done.set()
            capture_control.stop()

        @capture.event
        def on_closed() -> None:
            done.set()

        ctrl: InternalCaptureControl = capture.start_free_threaded()
        if not done.wait(timeout=timeout_sec):
            ctrl.stop()
            raise TimeoutError("Timed out waiting for WGC frame.")
        ctrl.wait()

        if "frame" not in holder:
            raise RuntimeError("WGC capture session closed without delivering a frame.")

        raw_bgr = holder["frame"]
        assert isinstance(raw_bgr, np.ndarray)
        client_bgr = crop_client_area(raw_bgr, geom)
        return normalize_resolution(client_bgr, self.target_width, self.target_height)

    def target_to_client_coords(self, x: int, y: int) -> tuple[int, int]:
        """Convert (x, y) in target_resolution space to real window Client Area coordinates."""
        geom = self._last_geom or self.refresh_window()
        cx = round(x * geom.client_width / self.target_width)
        cy = round(y * geom.client_height / self.target_height)
        return cx, cy

    def target_to_screen_coords(self, x: int, y: int) -> tuple[int, int]:
        """Convert (x, y) in target_resolution space to absolute Windows screen coordinates."""
        geom = self._last_geom or self.refresh_window()
        cx, cy = self.target_to_client_coords(x, y)
        return geom.client_left + cx, geom.client_top + cy

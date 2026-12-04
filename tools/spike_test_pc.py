"""Phase 0 Spike Test: DPI awareness, NIKKE PC window detection, capture, and input check."""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager


def enable_dpi_awareness() -> str:
    """Enable Per-Monitor V2 DPI awareness so client coordinates match captured pixels."""
    if sys.platform != "win32":
        return "non-windows"
    user32 = ctypes.windll.user32
    # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "per_monitor_v2"
    if hasattr(user32, "SetProcessDPIAware") and user32.SetProcessDPIAware():
        return "system_dpi_aware"
    return "unchanged"


def find_window_by_pattern(title_pattern: str) -> tuple[int, str] | None:
    """Find the first visible top-level window whose title matches title_pattern (regex)."""
    user32 = ctypes.windll.user32
    matches: list[tuple[int, str]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    regex = re.compile(title_pattern, re.IGNORECASE)

    def _enum_cb(hwnd: int, _: int) -> bool:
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

    user32.EnumWindows(EnumWindowsProc(_enum_cb), 0)
    return matches[0] if matches else None


def get_client_area_screen_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Return (left, top, width, height) of the window's client area in screen coordinates."""
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    point = wintypes.POINT(0, 0)
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    user32.ClientToScreen(hwnd, ctypes.byref(point))
    return point.x, point.y, rect.right - rect.left, rect.bottom - rect.top


def capture_with_wgc(hwnd: int, out_path: Path) -> tuple[float, int, int]:
    """Capture window buffer directly via Windows Graphics Capture and return (latency_ms, w, h)."""
    import threading
    import cv2
    from windows_capture import CaptureControl, Frame, InternalCaptureControl, WindowsCapture

    done = threading.Event()
    result: dict[str, object] = {}
    t0 = time.perf_counter()

    capture = WindowsCapture(
        cursor_capture=False,
        draw_border=None,
        window_hwnd=hwnd,
    )

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: CaptureControl) -> None:
        if not done.is_set():
            bgr = frame.convert_to_bgr().frame_buffer.copy()
            result["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            result["frame"] = bgr
            done.set()
        capture_control.stop()

    @capture.event
    def on_closed() -> None:
        done.set()

    ctrl: InternalCaptureControl = capture.start_free_threaded()
    if not done.wait(timeout=5.0):
        ctrl.stop()
        raise TimeoutError("Timed out waiting for WGC frame from NIKKE window")
    ctrl.wait()

    if "frame" not in result:
        raise RuntimeError("WGC capture closed without delivering a frame")

    img = result["frame"]
    h, w = img.shape[:2]
    cv2.imwrite(str(out_path), img)
    return float(result["latency_ms"]), w, h


def capture_with_mss(rect: tuple[int, int, int, int], out_path: Path) -> float:
    """Capture client area using mss and return latency in milliseconds."""
    import mss
    import mss.tools

    left, top, width, height = rect
    monitor = {"left": left, "top": top, "width": width, "height": height}
    t0 = time.perf_counter()
    with mss.MSS() as sct:
        shot = sct.grab(monitor)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        mss.tools.to_png(shot.rgb, shot.size, output=str(out_path))
    return latency_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 Spike Test for NIKKE PC")
    parser.add_argument("--title", default=None, help="Override window title pattern")
    parser.add_argument(
        "--list-windows",
        action="store_true",
        help="List all visible window titles and exit",
    )
    parser.add_argument(
        "--use-mss",
        action="store_true",
        help="Use mss screen-region capture instead of Windows Graphics Capture",
    )
    parser.add_argument(
        "--skip-capture",
        action="store_true",
        help="Only validate configs and DPI awareness without requiring the game window",
    )
    args = parser.parse_args()

    dpi_mode = enable_dpi_awareness()
    print(f"[1/4] DPI Awareness: {dpi_mode}")

    cfg = ConfigManager(ROOT_DIR)
    settings = cfg.load_settings()
    cfg.load_selectors_roi()
    cfg.load_hotkeys()
    cfg.load_profile("default_daily")
    print("[2/4] Config & JSON Schema validation: OK")

    if args.list_windows:
        user32 = ctypes.windll.user32
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _print_cb(h: int, _: int) -> bool:
            if user32.IsWindowVisible(h):
                length = user32.GetWindowTextLengthW(h)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(h, buf, length + 1)
                    print(f"hwnd={h}: {buf.value}")
            return True

        user32.EnumWindows(EnumWindowsProc(_print_cb), 0)
        return 0

    if args.skip_capture:
        print("[3/4] Window & capture check skipped (--skip-capture).")
        return 0

    pattern = args.title or settings["window"]["title_pattern"]
    found = find_window_by_pattern(pattern)
    if not found:
        print(f"[3/4] Window matching '{pattern}' not found. Open NIKKE PC and re-run.")
        return 2

    hwnd, title = found
    if ctypes.windll.user32.IsIconic(hwnd):
        print(f"[3/4] Window '{title}' (hwnd={hwnd}) is minimized. Restore it first.")
        return 3

    left, top, width, height = get_client_area_screen_rect(hwnd)
    target_w = settings["window"]["target_resolution"]["width"]
    target_h = settings["window"]["target_resolution"]["height"]
    print(f"[3/4] Found window '{title}' (hwnd={hwnd}) | Client Area: {width}x{height} at ({left}, {top})")
    if (width, height) != (target_w, target_h):
        print(f"      [WARN] Client resolution {width}x{height} != target {target_w}x{target_h}")

    out_path = ROOT_DIR / "logs" / "spike_test_capture.png"
    try:
        if args.use_mss:
            latency_ms = capture_with_mss((left, top, width, height), out_path)
            print(f"[4/4] MSS Capture OK in {latency_ms:.2f} ms -> {out_path}")
        else:
            latency_ms, cap_w, cap_h = capture_with_wgc(hwnd, out_path)
            print(f"[4/4] WGC Capture OK ({cap_w}x{cap_h}) in {latency_ms:.2f} ms -> {out_path}")
    except Exception as exc:
        print(f"[ERROR] Capture failed: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

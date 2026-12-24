"""Background watcher that auto-launches Reverse: 1999 Companion Studio
whenever the Reverse: 1999 game client window appears (e.g. from Bluepoch launcher).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.window_capture import find_window

GAME_TITLE_PATTERN = r"^Reverse:\s+1999$"
STUDIO_TITLE_PATTERN = r"^Reverse:\s+1999 Companion Studio"


def _resolve_pythonw() -> str:
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    return str(pyw if pyw.exists() else exe)


def _launch_studio(dashboard_path: Path) -> subprocess.Popen[bytes] | None:
    if not dashboard_path.exists():
        return None
    py = _resolve_pythonw()
    flags = 0
    if sys.platform == "win32":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen(
        [py, str(dashboard_path)],
        cwd=str(ROOT_DIR),
        creationflags=flags,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def watch_loop(interval: float = 2.5, cooldown: float = 15.0, once: bool = False) -> int:
    dashboard_path = ROOT_DIR / "ui" / "qt_dashboard.py"
    last_launch = 0.0
    was_game_open = False

    while True:
        game_win = find_window(GAME_TITLE_PATTERN)
        studio_win = find_window(STUDIO_TITLE_PATTERN)
        now = time.monotonic()

        if game_win is not None:
            if not was_game_open and studio_win is None and (now - last_launch) >= cooldown:
                _launch_studio(dashboard_path)
                last_launch = now
            was_game_open = True
        else:
            was_game_open = False

        if once:
            return 0
        time.sleep(max(0.5, interval))


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-launch Reverse: 1999 Companion Studio when game opens.")
    parser.add_argument("--interval", type=float, default=2.5, help="Polling interval in seconds")
    parser.add_argument("--cooldown", type=float, default=15.0, help="Cooldown after launch in seconds")
    parser.add_argument("--once", action="store_true", help="Run one check and exit")
    args = parser.parse_args()
    return watch_loop(interval=args.interval, cooldown=args.cooldown, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())

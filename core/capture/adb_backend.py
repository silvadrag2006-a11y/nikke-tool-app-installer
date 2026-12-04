"""Android Emulator / Device backend via ADB (screencap + input tap/swipe/keyevent)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from core.capture.window_capture import normalize_resolution

logger = logging.getLogger(__name__)

ADB_KEYCODE_MAP: dict[str, str] = {
    "esc": "KEYCODE_BACK",
    "escape": "KEYCODE_BACK",
    "back": "KEYCODE_BACK",
    "home": "KEYCODE_HOME",
    "enter": "KEYCODE_ENTER",
    "space": "KEYCODE_SPACE",
}


def find_adb_executable(explicit_path: str | None = None) -> str | None:
    """Locate adb.exe in PATH or common Android emulator install directories."""
    if explicit_path and Path(explicit_path).exists():
        return explicit_path

    in_path = shutil.which("adb")
    if in_path:
        return in_path

    candidates = [
        r"C:\LDPlayer\LDPlayer9\adb.exe",
        r"D:\LDPlayer\LDPlayer9\adb.exe",
        r"E:\LDPlayer\LDPlayer9\adb.exe",
        r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
        r"D:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
        r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


class AdbBackend:
    """Captures frames and sends touch/key events to an Android device or emulator via ADB."""

    def __init__(
        self,
        serial: str = "",
        adb_path: str | None = None,
        target_width: int = 1280,
        target_height: int = 720,
        dry_run: bool = True,
    ) -> None:
        self.serial = serial.strip()
        self.adb_path = adb_path or find_adb_executable() or "adb"
        self.target_width = target_width
        self.target_height = target_height
        self.dry_run = dry_run
        self._device_size: tuple[int, int] | None = None

    def _base_cmd(self) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def list_devices(self) -> list[str]:
        """Return list of connected ADB serials in 'device' state."""
        res = subprocess.run([self.adb_path, "devices"], capture_output=True, text=True, timeout=5)
        devices: list[str] = []
        for line in res.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices

    def grab_frame(self, timeout_sec: float = 5.0) -> np.ndarray:
        """Capture screen via `adb exec-out screencap -p` and normalize to target resolution."""
        res = subprocess.run(
            [*self._base_cmd(), "exec-out", "screencap", "-p"],
            capture_output=True,
            timeout=timeout_sec,
        )
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"ADB screencap failed: {res.stderr.decode(errors='ignore')}")
        arr = np.frombuffer(res.stdout, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Failed to decode PNG bytes from ADB screencap.")
        h, w = img.shape[:2]
        self._device_size = (w, h)
        return normalize_resolution(img, self.target_width, self.target_height)

    def _scale_xy(self, x: int, y: int) -> tuple[int, int]:
        dw, dh = self._device_size or (self.target_width, self.target_height)
        return round(x * dw / self.target_width), round(y * dh / self.target_height)

    def click(self, x: int, y: int, target: str = "") -> None:
        dx, dy = self._scale_xy(x, y)
        if self.dry_run:
            logger.info("[DRY-RUN ADB] tap target=%s xy=(%d,%d)", target, dx, dy)
            return
        subprocess.run([*self._base_cmd(), "shell", "input", "tap", str(dx), str(dy)], check=False, timeout=5)
        time.sleep(0.1)

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300, target: str = "") -> None:
        dx1, dy1 = self._scale_xy(x1, y1)
        dx2, dy2 = self._scale_xy(x2, y2)
        if self.dry_run:
            logger.info("[DRY-RUN ADB] swipe (%d,%d)->(%d,%d) target=%s", dx1, dy1, dx2, dy2, target)
            return
        subprocess.run(
            [*self._base_cmd(), "shell", "input", "swipe", str(dx1), str(dy1), str(dx2), str(dy2), str(duration_ms)],
            check=False,
            timeout=5,
        )
        time.sleep(0.15)

    def press_key(self, key: str, target: str = "") -> None:
        keycode = ADB_KEYCODE_MAP.get(key.lower(), key)
        if self.dry_run:
            logger.info("[DRY-RUN ADB] keyevent=%s target=%s", keycode, target)
            return
        subprocess.run([*self._base_cmd(), "shell", "input", "keyevent", keycode], check=False, timeout=5)
        time.sleep(0.1)

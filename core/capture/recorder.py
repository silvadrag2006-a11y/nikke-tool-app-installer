"""Ultra-lightweight window-targeted game recorder for Reverse: 1999 Companion Studio.

Key guarantees:
1. Window-locked capture (`PrintWindow` with `PW_RENDERFULLCONTENT` on the game HWND):
   - Never captures other windows sitting on top.
   - Automatically pauses frame capture while the user switches away from the Live Game tab
     (`IsWindowVisible(hwnd) == False`), so other tabs never leak into the recording.
2. Compact H.264 encoding via FFmpeg (`h264_nvenc` / `h264_amf` / `h264_qsv` / `libx264 -crf 26`)
   using `ffmpeg` or `imageio-ffmpeg` -> ~10x smaller `.mp4` files than raw `mp4v`.
3. Pure-Python `cv2.VideoWriter` fallback when FFmpeg is not yet installed.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg.exe across PATH, WinGet, Scoop, Chocolatey, common folders, and imageio-ffmpeg."""
    for env_key in ("FFMPEG_EXE", "IMAGEIO_FFMPEG_EXE"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).is_file():
            return val

    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        prog_data = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
        repo_root = Path(__file__).resolve().parent.parent.parent

        candidates: list[Path] = [
            local_app / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            prog_files / "ffmpeg" / "bin" / "ffmpeg.exe",
            prog_data / "chocolatey" / "bin" / "ffmpeg.exe",
            Path.home() / "scoop" / "shims" / "ffmpeg.exe",
            repo_root / "tools" / "ffmpeg.exe",
            repo_root / "ffmpeg" / "bin" / "ffmpeg.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)

        winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for match in winget_pkgs.glob("*FFmpeg*/*/bin/ffmpeg.exe"):
                if match.is_file():
                    return str(match)
            for match in winget_pkgs.glob("*FFmpeg*/**/ffmpeg.exe"):
                if match.is_file():
                    return str(match)

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _detect_hw_encoder(ffmpeg_exe: str) -> str:
    """Verify which hardware H.264 encoder actually initializes on this GPU; fallback to libx264."""
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=3.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = res.stdout or ""
        for enc in ("h264_nvenc", "h264_amf", "h264_qsv"):
            if enc not in out:
                continue
            probe = subprocess.run(
                [
                    ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel", "error",
                    "-f", "lavfi",
                    "-i", "color=black:s=128x128:r=1",
                    "-frames:v", "1",
                    "-c:v", enc,
                    "-f", "null",
                    "-",
                ],
                capture_output=True,
                timeout=4.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if probe.returncode == 0:
                return enc
    except Exception:
        pass
    return "libx264"


def _even(v: int) -> int:
    v = max(2, int(v))
    return v - (v % 2)


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def _capture_hwnd_bgra(hwnd: int) -> np.ndarray | None:
    """Capture a specific Win32 window client area without capturing overlapping windows."""
    if sys.platform != "win32" or not hwnd:
        return None
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
        return None

    rc = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    w = int(rc.right - rc.left)
    h = int(rc.bottom - rc.top)
    if w < 16 or h < 16:
        return None

    hwnd_dc = user32.GetDC(hwnd)
    if not hwnd_dc:
        return None
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_bmp = gdi32.SelectObject(mem_dc, bmp)
    try:
        # PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2) = 3
        ok = user32.PrintWindow(hwnd, mem_dc, 3)
        if not ok:
            gdi32.BitBlt(mem_dc, 0, 0, w, h, hwnd_dc, 0, 0, 0x00CC0020)

        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # top-down
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB

        buf = ctypes.create_string_buffer(w * h * 4)
        lines = gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
        if lines == 0:
            return None
        return np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
    finally:
        gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


class GameRecorder:
    """Window-locked, H.264-compressed recorder with automatic tab-switch pause."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._output_path: Path | None = None
        self._started_at: float = 0.0
        self._backend_label: str = "idle"

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self._started_at) if self.is_recording else 0.0

    @property
    def backend_label(self) -> str:
        return self._backend_label

    @property
    def output_path(self) -> Path | None:
        return self._output_path

    def start(
        self,
        rect: tuple[int, int, int, int],
        output_dir: Path,
        fps: int = 30,
        hwnd: int | None = None,
    ) -> tuple[Path, str]:
        """Start recording `hwnd` (or fallback screen `rect`) into `output_dir`."""
        if self.is_recording:
            assert self._output_path is not None
            return self._output_path, self._backend_label

        x, y, w, h = rect
        # Cap capture output to <=1280x720 (even dims) so files stay compact & fast
        max_w = 1280
        if w > max_w:
            scale = max_w / float(w)
            out_w = _even(max_w)
            out_h = _even(int(round(h * scale)))
        else:
            out_w = _even(w)
            out_h = _even(h)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"r1999_{ts}.mp4"
        self._output_path = out_path
        self._started_at = time.monotonic()
        self._stop_ev.clear()

        ffmpeg_exe = _find_ffmpeg()
        if ffmpeg_exe:
            enc = _detect_hw_encoder(ffmpeg_exe)
            self._start_ffmpeg_pipe(ffmpeg_exe, out_path, hwnd, (x, y, w, h), out_w, out_h, fps, enc)
        else:
            self._start_cv2_fallback(out_path, hwnd, (x, y, w, h), out_w, out_h, fps)
        return out_path, self._backend_label

    def _grab_frame_bgr(
        self,
        hwnd: int | None,
        rect: tuple[int, int, int, int],
        out_w: int,
        out_h: int,
        sct: object | None,
    ) -> np.ndarray | None:
        if hwnd and sys.platform == "win32":
            bgra = _capture_hwnd_bgra(hwnd)
            if bgra is None:
                return None  # Window hidden (e.g. switched to another tab) -> skip cleanly
            bgr = bgra[:, :, :3]
        elif sct is not None:
            x, y, w, h = rect
            raw = sct.grab({"left": int(x), "top": int(y), "width": max(2, int(w)), "height": max(2, int(h))})  # type: ignore[attr-defined]
            bgr = np.asarray(raw)[:, :, :3]
        else:
            return None

        if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(bgr)

    def _start_ffmpeg_pipe(
        self,
        ffmpeg_exe: str,
        out_path: Path,
        hwnd: int | None,
        rect: tuple[int, int, int, int],
        out_w: int,
        out_h: int,
        fps: int,
        enc: str,
    ) -> None:
        if enc == "h264_nvenc":
            enc_args = ["-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr", "-cq", "26"]
        elif enc == "h264_amf":
            enc_args = ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "26", "-qp_p", "26"]
        elif enc == "h264_qsv":
            enc_args = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "26"]
        else:
            enc_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]

        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-pix_fmt", "yuv420p",
            *enc_args,
            "-movflags", "+faststart",
            str(out_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        time.sleep(0.15)
        if self._proc.poll() is not None:
            err_msg = ""
            try:
                err_msg = (self._proc.stderr.read() if self._proc.stderr else b"").decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            if enc != "libx264":
                # Hardware encoder failed at runtime -> retry cleanly with libx264
                self._start_ffmpeg_pipe(ffmpeg_exe, out_path, hwnd, rect, out_w, out_h, fps, "libx264")
                return
            raise RuntimeError(f"FFmpeg exited immediately: {err_msg or 'unknown error'}")
        src_name = "hwnd-PrintWindow" if hwnd else "mss"
        self._backend_label = f"{src_name} + {enc} ({out_w}x{out_h}@{fps}fps)"

        def _worker() -> None:
            import mss

            interval = 1.0 / max(1, fps)
            sct_ctx = None if hwnd else mss.mss()
            try:
                next_t = time.perf_counter()
                while not self._stop_ev.is_set() and self._proc is not None and self._proc.poll() is None:
                    frame = self._grab_frame_bgr(hwnd, rect, out_w, out_h, sct_ctx)
                    if frame is not None and self._proc.stdin is not None:
                        try:
                            self._proc.stdin.write(frame.tobytes())
                        except Exception:
                            break
                    next_t += interval
                    sleep_for = next_t - time.perf_counter()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    elif sleep_for < -interval * 2:
                        next_t = time.perf_counter()
            finally:
                if sct_ctx is not None:
                    sct_ctx.close()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def _start_cv2_fallback(
        self,
        out_path: Path,
        hwnd: int | None,
        rect: tuple[int, int, int, int],
        out_w: int,
        out_h: int,
        fps: int,
    ) -> None:
        src_name = "hwnd-PrintWindow" if hwnd else "mss"
        self._backend_label = f"{src_name} + mp4v ({out_w}x{out_h}@{fps}fps — cài imageio-ffmpeg để nhẹ x10)"

        def _worker() -> None:
            import mss

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (out_w, out_h))
            interval = 1.0 / max(1, fps)
            sct_ctx = None if hwnd else mss.mss()
            try:
                next_t = time.perf_counter()
                while not self._stop_ev.is_set():
                    frame = self._grab_frame_bgr(hwnd, rect, out_w, out_h, sct_ctx)
                    if frame is not None:
                        writer.write(frame)
                    next_t += interval
                    sleep_for = next_t - time.perf_counter()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    elif sleep_for < -interval * 2:
                        next_t = time.perf_counter()
            finally:
                writer.release()
                if sct_ctx is not None:
                    sct_ctx.close()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> Path | None:
        """Stop recording cleanly and finalize the MP4 container."""
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        self._backend_label = "idle"
        return self._output_path

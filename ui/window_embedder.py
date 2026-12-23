"""Safe Win32 window embedding helper for docking a game inside a Tkinter viewport frame."""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass

GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_CHILD = 0x40000000
WS_VISIBLE = 0x10000000
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
WS_SYSMENU = 0x00080000
WS_POPUP = 0x80000000
SWP_FRAMECHANGED = 0x0020
SWP_NOZORDER = 0x0004
SWP_SHOWWINDOW = 0x0040
SW_RESTORE = 9
WS_CLIPCHILDREN = 0x02000000


@dataclass
class _SavedWindowState:
    hwnd: int
    parent: int
    style: int
    exstyle: int
    rect: tuple[int, int, int, int]  # x, y, w, h
    child_tid: int = 0
    parent_tid: int = 0


def compute_fit_rect(
    container_w: int,
    container_h: int,
    aspect: float = 16.0 / 9.0,
) -> tuple[int, int, int, int]:
    """Compute centered (x, y, w, h) fitting aspect ratio inside a container."""
    cw = max(1, int(container_w))
    ch = max(1, int(container_h))
    if cw / ch > aspect:
        h = ch
        w = int(round(h * aspect))
    else:
        w = cw
        h = int(round(w / aspect))
    x = max(0, (cw - w) // 2)
    y = max(0, (ch - h) // 2)
    return (x, y, max(1, w), max(1, h))


class WindowEmbedder:
    """Embeds a Win32 window into a container HWND and safely restores it on detach."""

    def __init__(self) -> None:
        self._saved: _SavedWindowState | None = None
        self._container_hwnd: int | None = None

    @property
    def is_embedded(self) -> bool:
        return self._saved is not None

    @property
    def embedded_hwnd(self) -> int | None:
        return self._saved.hwnd if self._saved else None

    def embed(self, hwnd: int, container_hwnd: int, container_w: int, container_h: int) -> bool:
        """Reparent `hwnd` into `container_hwnd` and scale it to fit."""
        if sys.platform != "win32":
            return False
        if self._saved is not None:
            self.detach()

        user32 = ctypes.windll.user32
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)

        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        orig_parent = int(user32.GetParent(hwnd) or 0)
        orig_style = int(user32.GetWindowLongW(hwnd, GWL_STYLE))
        orig_exstyle = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))

        # Clip children on container so parent never overpaints/steals child area
        cont_style = int(user32.GetWindowLongW(container_hwnd, GWL_STYLE))
        if not (cont_style & WS_CLIPCHILDREN):
            user32.SetWindowLongW(container_hwnd, GWL_STYLE, cont_style | WS_CLIPCHILDREN)

        # Remove top-level chrome & convert to child window
        new_style = (orig_style & ~(WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU | WS_POPUP)) | WS_CHILD | WS_VISIBLE
        ctypes.windll.kernel32.SetLastError(0)
        prev = user32.SetParent(hwnd, container_hwnd)
        if prev == 0 and ctypes.windll.kernel32.GetLastError() != 0:
            return False

        user32.SetWindowLongW(hwnd, GWL_STYLE, new_style)

        # Attach input queues across processes so clicking out & back in keeps mouse/keyboard working
        child_tid = int(user32.GetWindowThreadProcessId(hwnd, None))
        parent_tid = int(user32.GetWindowThreadProcessId(container_hwnd, None))
        if child_tid and parent_tid and child_tid != parent_tid:
            user32.AttachThreadInput(child_tid, parent_tid, True)

        self._saved = _SavedWindowState(
            hwnd=hwnd,
            parent=orig_parent,
            style=orig_style,
            exstyle=orig_exstyle,
            rect=(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top),
            child_tid=child_tid,
            parent_tid=parent_tid,
        )
        self._container_hwnd = container_hwnd
        self.resize_to_fit(container_w, container_h)
        user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOZORDER | SWP_FRAMECHANGED | SWP_SHOWWINDOW | 0x0001 | 0x0002)
        self.focus_embedded()
        return True

    def focus_embedded(self) -> None:
        """Restore Win32/Unity focus & activation state to the embedded child window."""
        if sys.platform != "win32" or self._saved is None:
            return
        user32 = ctypes.windll.user32
        hwnd = self._saved.hwnd
        if not user32.IsWindow(hwnd):
            return
        if self._saved.child_tid and self._saved.parent_tid and self._saved.child_tid != self._saved.parent_tid:
            user32.AttachThreadInput(self._saved.child_tid, self._saved.parent_tid, True)
        # Unity/DirectX child windows need WM_ACTIVATEAPP + WM_ACTIVATE (WA_CLICKACTIVE)
        # because WS_CHILD windows do not receive top-level activation messages automatically.
        user32.PostMessageW(hwnd, 0x001C, 1, 0)  # WM_ACTIVATEAPP, TRUE
        user32.PostMessageW(hwnd, 0x0006, 2, 0)  # WM_ACTIVATE, WA_CLICKACTIVE
        user32.BringWindowToTop(hwnd)
        if user32.GetFocus() != hwnd:
            user32.SetFocus(hwnd)
        user32.PostMessageW(hwnd, 0x0007, 0, 0)  # WM_SETFOCUS

    def resize_to_fit(self, container_w: int, container_h: int, aspect: float = 16.0 / 9.0) -> None:
        """Auto-scale and center the embedded window inside the viewport container."""
        if sys.platform != "win32" or self._saved is None:
            return
        x, y, w, h = compute_fit_rect(container_w, container_h, aspect=aspect)
        ctypes.windll.user32.MoveWindow(self._saved.hwnd, x, y, w, h, True)

    def detach(self) -> None:
        """Restore the embedded window back to its original parent, style, and position."""
        if sys.platform != "win32" or self._saved is None:
            self._saved = None
            self._container_hwnd = None
            return
        st = self._saved
        user32 = ctypes.windll.user32
        try:
            if st.child_tid and st.parent_tid and st.child_tid != st.parent_tid:
                user32.AttachThreadInput(st.child_tid, st.parent_tid, False)
            if user32.IsWindow(st.hwnd):
                user32.SetParent(st.hwnd, st.parent)
                if self._container_hwnd and int(user32.GetParent(st.hwnd) or 0) == self._container_hwnd:
                    time.sleep(0.03)
                    user32.SetParent(st.hwnd, st.parent)
                user32.SetWindowLongW(st.hwnd, GWL_STYLE, (st.style & ~WS_CHILD) | WS_VISIBLE)
                user32.SetWindowLongW(st.hwnd, GWL_EXSTYLE, st.exstyle)
                x, y, w, h = st.rect
                user32.SetWindowPos(
                    st.hwnd,
                    0,
                    x,
                    y,
                    max(200, w),
                    max(150, h),
                    SWP_NOZORDER | SWP_FRAMECHANGED | SWP_SHOWWINDOW | 0x0010,
                )
                user32.PostMessageW(st.hwnd, 0x001C, 1, 0)  # WM_ACTIVATEAPP
        finally:
            self._saved = None
            self._container_hwnd = None

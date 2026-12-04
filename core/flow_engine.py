"""No-Code JSON Flow Engine: executes declarative game rules on PC (WGC) or Android (ADB)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.capture.adb_backend import AdbBackend
from core.capture.window_capture import WindowCapturer, slice_roi
from core.game_manager import GameConfig
from core.input.controller import InputController
from core.ocr.ocr_engine import OcrEngine
from core.state_machine.popup_interceptor import is_gem_cost_present
from core.vision.matcher import check_red_dot, match_template
from core.vision.screen_detector import ScreenDetector

logger = logging.getLogger(__name__)


class BackendAdapter:
    """Unified capture + input interface over either `pc_wgc` or `adb`."""

    def __init__(
        self,
        game: GameConfig,
        dry_run: bool = True,
        click_delay_range_ms: tuple[int, int] = (80, 180),
    ) -> None:
        self.game = game
        self.dry_run = dry_run
        self._pc_capturer: WindowCapturer | None = None
        self._pc_input: InputController | None = None
        self._adb: AdbBackend | None = None

        if game.backend == "adb":
            self._adb = AdbBackend(
                serial=game.adb_serial,
                target_width=game.target_width,
                target_height=game.target_height,
                dry_run=dry_run,
            )
        else:
            self._pc_capturer = WindowCapturer(
                title_pattern=game.window_title_pattern,
                target_width=game.target_width,
                target_height=game.target_height,
            )
            self._pc_input = InputController(
                target_width=game.target_width,
                target_height=game.target_height,
                click_delay_range_ms=click_delay_range_ms,
                dry_run=dry_run,
            )

    def grab_frame(self) -> np.ndarray:
        if self._adb is not None:
            return self._adb.grab_frame()
        assert self._pc_capturer is not None
        return self._pc_capturer.grab_frame()

    def _pc_window_info(self) -> tuple[int | None, tuple[int, int], tuple[int, int]]:
        assert self._pc_capturer is not None
        if self._pc_capturer.last_geometry is not None:
            g = self._pc_capturer.last_geometry
            return g.hwnd, (g.client_left, g.client_top), (g.client_width, g.client_height)
        try:
            g = self._pc_capturer.refresh_window()
            return g.hwnd, (g.client_left, g.client_top), (g.client_width, g.client_height)
        except Exception:
            if not self.dry_run:
                raise
            return None, (0, 0), (self.game.target_width, self.game.target_height)

    def click(self, x: int, y: int, target: str = "") -> None:
        if self._adb is not None:
            self._adb.click(x, y, target=target)
            return
        assert self._pc_input is not None
        hwnd, origin, size = self._pc_window_info()
        self._pc_input.click(x, y, target=target, hwnd=hwnd, client_origin=origin, client_size=size)

    def drag(self, x1: int, y1: int, x2: int, y2: int, target: str = "") -> None:
        if self._adb is not None:
            self._adb.drag(x1, y1, x2, y2, target=target)
            return
        assert self._pc_input is not None
        _hwnd, origin, size = self._pc_window_info()
        self._pc_input.drag(x1, y1, x2, y2, target=target, client_origin=origin, client_size=size)

    def press_key(self, key: str, target: str = "") -> None:
        if self._adb is not None:
            self._adb.press_key(key, target=target)
            return
        assert self._pc_input is not None
        hwnd, _origin, _size = self._pc_window_info()
        self._pc_input.press_key(key, target=target, hwnd=hwnd)


@dataclass(frozen=True)
class FlowStepOutcome:
    matched_rule_id: str | None
    matched_rule_name: str | None
    stopped: bool = False
    actions_executed: int = 0


class FlowEngine:
    """Evaluates declarative JSON flow rules against captured frames."""

    def __init__(
        self,
        game: GameConfig,
        selectors: dict[str, Any],
        flow_data: dict[str, Any],
        backend: BackendAdapter | None = None,
        ocr: OcrEngine | None = None,
    ) -> None:
        self.game = game
        self.selectors = selectors
        self.flow_data = flow_data
        self.assets_root = game.game_dir / "assets" / f"resolution_{game.target_width}x{game.target_height}"
        self.detector = ScreenDetector(selectors, self.assets_root, threshold=0.85)
        self.backend = backend or BackendAdapter(game, dry_run=True)
        self.ocr = ocr or OcrEngine()
        self._last_fired: dict[str, float] = {}

    def _matches_when(self, when: dict[str, Any], frame_bgr: np.ndarray) -> bool:
        screen_name = when.get("screen")
        if screen_name and screen_name != "any":
            scr_anchors = self.selectors.get("screens", {}).get(screen_name, {}).get("anchors", [])
            if scr_anchors and self.detector.detect_screen(frame_bgr) != screen_name:
                return False

        # Guard: block rule if Gem cost is detected in specified ROI
        gem_roi_name = when.get("guard_no_gem")
        if gem_roi_name and screen_name:
            box = self.detector.roi_box(screen_name, gem_roi_name, [0, 0, 10, 10])
            roi_img = slice_roi(frame_bgr, box)
            txt = self.ocr.read_roi(roi_img, cache_key=f"gem_{screen_name}_{gem_roi_name}").text
            if is_gem_cost_present(roi_img, ocr_text=txt):
                return False

        # Template check
        tmpl_cond = when.get("template_present")
        if tmpl_cond and screen_name:
            box = self.detector.roi_box(screen_name, tmpl_cond["roi"], [0, 0, 1280, 720])
            t_path = self.assets_root / tmpl_cond["asset_key"]
            if not t_path.exists():
                return False
            tmpl = cv2.imread(str(t_path))
            if tmpl is None:
                return False
            th = float(tmpl_cond.get("threshold", 0.85))
            if not match_template(slice_roi(frame_bgr, box), tmpl, threshold=th).found:
                return False

        # Red-dot check
        rd_roi = when.get("red_dot_in")
        if rd_roi and screen_name:
            box = self.detector.roi_box(screen_name, rd_roi, [0, 0, 20, 20])
            has_dot, _ = check_red_dot(slice_roi(frame_bgr, box))
            if not has_dot:
                return False

        # OCR contains
        ocr_inc = when.get("ocr_contains")
        if ocr_inc and screen_name:
            box = self.detector.roi_box(screen_name, ocr_inc["roi"], [0, 0, 100, 40])
            txt = self.ocr.read_roi(slice_roi(frame_bgr, box), cache_key=f"ocr_{screen_name}_{ocr_inc['roi']}").text.lower()
            if not any(kw.lower() in txt for kw in ocr_inc.get("keywords", [])):
                return False

        # OCR not contains
        ocr_exc = when.get("ocr_not_contains")
        if ocr_exc and screen_name:
            box = self.detector.roi_box(screen_name, ocr_exc["roi"], [0, 0, 100, 40])
            txt = self.ocr.read_roi(slice_roi(frame_bgr, box), cache_key=f"ocr_{screen_name}_{ocr_exc['roi']}").text.lower()
            if any(kw.lower() in txt for kw in ocr_exc.get("keywords", [])):
                return False

        return True

    def step(self, frame_bgr: np.ndarray, now: float | None = None) -> FlowStepOutcome:
        """Evaluate rules by priority and execute the first matching rule's actions."""
        ts = now if now is not None else time.monotonic()
        rules = [r for r in self.flow_data.get("rules", []) if r.get("enabled", True)]
        rules.sort(key=lambda r: int(r.get("priority", 0)), reverse=True)

        for rule in rules:
            rid = str(rule.get("rule_id", rule.get("name", "rule")))
            cooldown = float(rule.get("cooldown_sec", 0.0))
            if cooldown > 0 and (ts - self._last_fired.get(rid, -1e9)) < cooldown:
                continue

            if not self._matches_when(rule.get("when", {}), frame_bgr):
                continue

            self._last_fired[rid] = ts
            count = 0
            stopped = False
            for act in rule.get("actions", []):
                atype = act.get("type")
                if atype == "click_roi":
                    scr = act.get("screen") or rule.get("when", {}).get("screen", "")
                    cx, cy = self.detector.roi_center(scr, act["roi"], (640, 360))
                    self.backend.click(cx, cy, target=f"{rid}:{act['roi']}")
                    count += 1
                elif atype == "click_xy":
                    self.backend.click(int(act["x"]), int(act["y"]), target=rid)
                    count += 1
                elif atype == "press_key":
                    self.backend.press_key(str(act["key"]), target=rid)
                    count += 1
                elif atype == "drag":
                    self.backend.drag(int(act["x1"]), int(act["y1"]), int(act["x2"]), int(act["y2"]), target=rid)
                    count += 1
                elif atype == "wait_ms":
                    time.sleep(float(act.get("ms", 300)) / 1000.0)
                    count += 1
                elif atype == "log":
                    logger.info("[FLOW %s] %s", rid, act.get("message", ""))
                    count += 1
                elif atype == "stop_flow":
                    stopped = True
                    count += 1
                    break

            return FlowStepOutcome(
                matched_rule_id=rid,
                matched_rule_name=str(rule.get("name", rid)),
                stopped=stopped,
                actions_executed=count,
            )

        return FlowStepOutcome(matched_rule_id=None, matched_rule_name=None)

    def run_loop(
        self,
        poll_interval_sec: float = 0.5,
        max_ticks: int | None = None,
        pause_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
        on_tick: Callable[[FlowStepOutcome], None] | None = None,
    ) -> None:
        """Continuously grab frames and execute matching flow rules."""
        ticks = 0
        while True:
            if stop_event and stop_event.is_set():
                break
            while pause_event and pause_event.is_set():
                if stop_event and stop_event.is_set():
                    return
                time.sleep(0.2)

            frame = self.backend.grab_frame()
            outcome = self.step(frame)
            if on_tick:
                on_tick(outcome)
            if outcome.stopped:
                break

            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                break
            time.sleep(poll_interval_sec)

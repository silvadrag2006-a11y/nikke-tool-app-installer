"""Live Runner: connects ScreenDetector, Navigation, Mode FSMs, Capture & Input."""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.capture.window_capture import WindowCapturer, slice_roi
from core.input.controller import InputController
from core.input.hotkeys import HotkeyEngine
from core.modes.advise import AdviseFSM, AdviseMatcher, AdviseScreenSnapshot
from core.modes.arena import ArenaFSM, ArenaSnapshot
from core.modes.campaign import CampaignFSM, CampaignSnapshot
from core.modes.interception import InterceptionFSM, InterceptionSnapshot
from core.modes.outpost import OutpostFSM
from core.modes.shop_claims import ClaimsFSM
from core.modes.simulation_room import BuffScorer, SimRoomSnapshot, SimulationRoomFSM
from core.modes.tribe_tower import TowerSnapshot, TribeTowerFSM
from core.ocr.ocr_engine import OcrEngine
from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus
from core.state_machine.popup_interceptor import PopupInterceptor
from core.vision.matcher import check_red_dot, match_template
from core.watchdog.incident_logger import IncidentLogger
from core.watchdog.watchdog import Watchdog

logger = logging.getLogger(__name__)


class ScreenDetector:
    """Identifies the current game screen by matching anchor templates from selectors_roi.json."""

    def __init__(
        self,
        selectors: dict[str, Any],
        assets_root: Path,
        threshold: float = 0.85,
    ) -> None:
        self.selectors = selectors
        self.assets_root = assets_root
        self.threshold = threshold
        self._templates: dict[str, np.ndarray] = {}

    def _get_template(self, asset_key: str) -> np.ndarray | None:
        if asset_key not in self._templates:
            path = self.assets_root / asset_key
            if not path.exists():
                return None
            img = cv2.imread(str(path))
            if img is None:
                return None
            self._templates[asset_key] = img
        return self._templates[asset_key]

    def detect_screen(self, frame_bgr: np.ndarray) -> str:
        """Return matching screen_name from selectors_roi.json, or 'unknown'."""
        best_screen = "unknown"
        best_score = 0.0
        for scr_name, scr_cfg in self.selectors.get("screens", {}).items():
            for anc in scr_cfg.get("anchors", []):
                tmpl = self._get_template(anc["asset_key"])
                if tmpl is None:
                    continue
                res = match_template(slice_roi(frame_bgr, anc["box"]), tmpl, threshold=self.threshold)
                if res.found and res.score > best_score:
                    best_score = res.score
                    best_screen = scr_name
        return best_screen

    def roi_center(self, screen: str, roi_name: str, default: tuple[int, int]) -> tuple[int, int]:
        box = self.selectors.get("screens", {}).get(screen, {}).get("rois", {}).get(roi_name, {}).get("box")
        if not box or len(box) != 4:
            return default
        return (int(box[0]) + int(box[2])) // 2, (int(box[1]) + int(box[3])) // 2

    def roi_box(self, screen: str, roi_name: str, default: list[int]) -> list[int]:
        return self.selectors.get("screens", {}).get(screen, {}).get("rois", {}).get(roi_name, {}).get("box", default)


def _parse_int_pair(text: str, default: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    nums = re.findall(r"\d+", text)
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    if len(nums) == 1:
        return int(nums[0]), 0
    return default


class LiveRunner:
    """Executes scheduled NIKKE modes on the live PC window using calibrated ROIs & FSMs."""

    def __init__(
        self,
        data_root: Path,
        settings: dict[str, Any],
        selectors: dict[str, Any],
        hotkeys_cfg: dict[str, Any],
        dry_run: bool | None = None,
    ) -> None:
        self.data_root = data_root
        self.settings = settings
        self.selectors = selectors
        self.target_w = int(settings["window"]["target_resolution"]["width"])
        self.target_h = int(settings["window"]["target_resolution"]["height"])
        self.assets_root = data_root / "assets" / f"resolution_{self.target_w}x{self.target_h}"

        self.capturer = WindowCapturer(
            title_pattern=settings["window"]["title_pattern"],
            target_width=self.target_w,
            target_height=self.target_h,
        )
        self.ocr = OcrEngine()
        self.detector = ScreenDetector(
            selectors=selectors,
            assets_root=self.assets_root,
            threshold=float(settings["vision"]["template_threshold"]),
        )
        use_dry = bool(settings["safety"].get("dry_run", True)) if dry_run is None else dry_run
        self.input_ctrl = InputController(
            target_width=self.target_w,
            target_height=self.target_h,
            click_delay_range_ms=tuple(settings["safety"].get("click_delay_range_ms", [80, 180])),
            allow_background_input=bool(settings["window"].get("allow_background_input", False)),
            dry_run=use_dry,
        )
        self.hotkeys = HotkeyEngine(hotkeys_cfg, self.input_ctrl)
        self.interceptor = PopupInterceptor(
            block_gem_spending=bool(settings["safety"]["block_gem_spending"]),
            ocr_reader=lambda roi: self.ocr.read_roi(roi).text,
        )
        self.watchdog = Watchdog(default_state_timeout_sec=float(settings["safety"]["state_timeout_sec"]))
        self.incident_logger = IncidentLogger(
            data_root / "logs" / "incidents",
            keep_days=int(settings["runtime"].get("keep_incident_days", 14)),
            enabled=bool(settings["runtime"].get("save_incident_screenshots", True)),
        )

    def _make_context(self) -> BotContext:
        hwnd = None
        origin = (0, 0)
        size = (self.target_w, self.target_h)
        try:
            geom = self.capturer.refresh_window()
            hwnd = geom.hwnd
            origin = (geom.client_left, geom.client_top)
            size = (geom.client_width, geom.client_height)
        except Exception:
            pass
        return BotContext(
            settings=self.settings,
            selectors=self.selectors,
            input_ctrl=self.input_ctrl,
            hotkeys=self.hotkeys,
            interceptor=self.interceptor,
            watchdog=self.watchdog,
            incident_logger=self.incident_logger,
            hwnd=hwnd,
            client_origin=origin,
            client_size=size,
        )

    def navigate_to_mode(self, mode: str, frame: np.ndarray, ctx: BotContext) -> bool:
        """Click navigation path from detected screen toward the target mode's entry screen."""
        screen = self.detector.detect_screen(frame)
        target_map = {
            "outpost": "outpost",
            "advise": "advise_list",
            "simulation_room": "simulation_room_hub",
            "interception": "interception_hub",
            "campaign": "campaign_field",
            "rookie_arena": "ark",
            "special_arena": "ark",
            "tribe_tower": "ark",
        }
        desired = target_map.get(mode, "lobby")
        if screen == desired:
            return True

        # Route step-by-step from Lobby / Outpost / Ark
        if screen == "lobby":
            if desired in ("outpost", "advise_list"):
                xy = self.detector.roi_center("lobby", "outpost_btn", (375, 558))
                self.input_ctrl.click(*xy, target="nav_lobby_outpost", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return False
            if desired in ("ark", "simulation_room_hub", "interception_hub"):
                xy = self.detector.roi_center("lobby", "ark_btn", (905, 485))
                self.input_ctrl.click(*xy, target="nav_lobby_ark", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return False
            if desired == "campaign_field":
                xy = self.detector.roi_center("lobby", "campaign_btn", (900, 570))
                self.input_ctrl.click(*xy, target="nav_lobby_campaign", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return False

        if screen == "outpost" and desired == "advise_list":
            xy = self.detector.roi_center("outpost", "command_center_btn", (638, 619))
            self.input_ctrl.click(*xy, target="nav_outpost_cc", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
            return False

        if screen == "outpost_command_center_modal" and desired == "advise_list":
            xy = self.detector.roi_center("outpost_command_center_modal", "enter_btn", (720, 685))
            self.input_ctrl.click(*xy, target="nav_cc_enter", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
            return False

        if screen == "command_center" and desired == "advise_list":
            xy = self.detector.roi_center("command_center", "advise_btn", (544, 457))
            self.input_ctrl.click(*xy, target="nav_cc_advise", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
            return False

        if screen == "ark":
            if mode == "simulation_room":
                xy = self.detector.roi_center("ark", "simulation_room_btn", (527, 342))
                self.input_ctrl.click(*xy, target="nav_ark_sim", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return False
            if mode == "interception":
                xy = self.detector.roi_center("ark", "interception_btn", (555, 540))
                self.input_ctrl.click(*xy, target="nav_ark_interception", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return False
            if mode in ("rookie_arena", "special_arena"):
                xy = self.detector.roi_center("ark", "arena_btn", (750, 417))
                self.input_ctrl.click(*xy, target="nav_ark_arena", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return True
            if mode == "tribe_tower":
                xy = self.detector.roi_center("ark", "tribe_tower_btn", (737, 240))
                self.input_ctrl.click(*xy, target="nav_ark_tower", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
                return True

        # Fallback: go Home/Lobby if on an unrelated screen
        if screen != "unknown":
            self.input_ctrl.click(111, 684, target="nav_home_fallback", hwnd=ctx.hwnd, client_origin=ctx.client_origin, client_size=ctx.client_size)
        return False

    def build_fsm(self, mode: str, ctx: BotContext) -> BaseStateMachine:
        """Instantiate the requested mode FSM wired to live OCR & ROI readers."""
        if mode == "outpost":
            return OutpostFSM(
                ctx,
                ocr_reader=lambda roi: self.ocr.read_roi(roi).text,
            )

        if mode == "advise":
            matcher = AdviseMatcher.from_file(
                self.data_root / "data" / "advise_answers.json",
                fuzzy_min=float(self.settings["vision"]["fuzzy_match_min"]),
            )

            def _read_advise(f: np.ndarray) -> AdviseScreenSnapshot:
                box = self.detector.roi_box("advise_list", "attempts_remaining", [710, 165, 830, 195])
                txt = self.ocr.read_roi(slice_roi(f, box), cache_key="advise_att", is_number=True).text
                cur, _tot = _parse_int_pair(txt, (0, 8))
                return AdviseScreenSnapshot(attempts_remaining=cur, options_visible=False)

            return AdviseFSM(ctx, matcher, screen_reader=_read_advise)

        if mode == "simulation_room":
            scorer = BuffScorer.from_file(self.data_root / "data" / "sim_buff_priority.json")

            def _read_sim(f: np.ndarray) -> SimRoomSnapshot:
                scr = self.detector.detect_screen(f)
                phase = "DIFFICULTY_SELECT" if scr == "simulation_room_hub" else "NODE_SELECTION"
                return SimRoomSnapshot(
                    phase=phase,
                    difficulty_start_xy=self.detector.roi_center("simulation_room_hub", "begin_simulation_btn", (639, 436)),
                )

            return SimulationRoomFSM(ctx, scorer, screen_reader=_read_sim)

        if mode == "interception":
            def _read_interception(f: np.ndarray) -> InterceptionSnapshot:
                box = self.detector.roi_box("interception_hub", "attempts_remaining", [10, 75, 120, 105])
                txt = self.ocr.read_roi(slice_roi(f, box), cache_key="int_att", is_number=True).text
                cur, _tot = _parse_int_pair(txt, (0, 3))
                return InterceptionSnapshot(
                    attempts_remaining=cur,
                    boss_select_xy=self.detector.roi_center("interception_hub", "level_s_btn", (771, 337)),
                )

            return InterceptionFSM(ctx, screen_reader=_read_interception)

        if mode == "campaign":
            def _read_campaign(f: np.ndarray) -> CampaignSnapshot:
                scr = self.detector.detect_screen(f)
                return CampaignSnapshot(phase="MAP_IDLE" if scr == "campaign_field" else "POST_BATTLE")

            return CampaignFSM(ctx, screen_reader=_read_campaign)

        if mode in ("rookie_arena", "special_arena"):
            return ArenaFSM(
                ctx,
                screen_reader=lambda _f: ArenaSnapshot(free_attempts_remaining=0, battle_btn_costs_gem=True, refresh_is_free=False),
                is_special_arena=(mode == "special_arena"),
            )

        if mode == "tribe_tower":
            return TribeTowerFSM(
                ctx,
                screen_reader=lambda _f: TowerSnapshot(shared_attempts_remaining=0, available_towers=()),
            )

        return ClaimsFSM(ctx)

    def run_mode(
        self,
        mode: str,
        max_steps: int = 40,
        pause_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
        on_step: Callable[[str, str, str], None] | None = None,
    ) -> MachineStatus:
        """Navigate to `mode` and execute its FSM until completion, stop, or error."""
        ctx = self._make_context()
        poll_sec = float(self.settings["vision"].get("poll_interval_ms", 300)) / 1000.0

        # Step A: Navigate to mode entry screen (up to 6 navigation hops)
        for _ in range(6):
            if stop_event and stop_event.is_set():
                return MachineStatus.DEFERRED
            while pause_event and pause_event.is_set():
                time.sleep(0.2)
            frame = self.capturer.grab_frame()
            if self.navigate_to_mode(mode, frame, ctx):
                break
            if on_step:
                on_step(mode, "NAVIGATING", self.detector.detect_screen(frame))
            if self.input_ctrl.dry_run:
                # In dry-run, UI doesn't actually change on screen; proceed straight to FSM test
                break
            time.sleep(poll_sec)

        # Step B: Execute Mode FSM
        fsm = self.build_fsm(mode, ctx)
        for _ in range(max_steps):
            if stop_event and stop_event.is_set():
                return MachineStatus.DEFERRED
            while pause_event and pause_event.is_set():
                time.sleep(0.2)

            frame = self.capturer.grab_frame()
            res = fsm.step(frame)
            if on_step:
                on_step(mode, fsm.current_state, res.action_signature or res.notes)

            if res.status != MachineStatus.CONTINUE:
                return res.status

            if self.input_ctrl.dry_run:
                # Avoid spinning endlessly on static screen during dry-run
                return MachineStatus.COMPLETED

            time.sleep(poll_sec)

        return MachineStatus.DEFERRED

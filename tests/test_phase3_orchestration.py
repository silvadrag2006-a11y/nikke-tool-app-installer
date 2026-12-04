"""Unit tests for Phase 3: HotkeyEngine, PopupInterceptor, Watchdog & BaseStateMachine."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager
from core.input.controller import InputController
from core.input.hotkeys import HotkeyEngine
from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult
from core.state_machine.popup_interceptor import (
    InterceptOutcome,
    PopupCategory,
    PopupInterceptor,
    PopupRule,
    is_gem_cost_present,
)
from core.watchdog.incident_logger import IncidentLogger
from core.watchdog.watchdog import RecoveryLevel, Watchdog


def _make_ctx(tmp_path: Path, interceptor: PopupInterceptor | None = None, watchdog: Watchdog | None = None) -> BotContext:
    cfg = ConfigManager(ROOT_DIR)
    settings = cfg.load_settings()
    selectors = cfg.load_selectors_roi()
    hotkeys_cfg = cfg.load_hotkeys()
    input_ctrl = InputController(dry_run=True)
    return BotContext(
        settings=settings,
        selectors=selectors,
        input_ctrl=input_ctrl,
        hotkeys=HotkeyEngine(hotkeys_cfg, input_ctrl),
        interceptor=interceptor or PopupInterceptor(block_gem_spending=True),
        watchdog=watchdog or Watchdog(default_state_timeout_sec=30.0),
        incident_logger=IncidentLogger(tmp_path / "incidents"),
    )


def test_hotkey_engine_triggers_mapped_keys(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    rec = ctx.hotkeys.trigger("ACTION_NEXT_STAGE")
    assert rec.key == "t"
    assert rec.dry_run is True


def test_popup_interceptor_blocks_gem_spend_and_dismisses_ads(tmp_path: Path) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(frame, (500, 300), (580, 340), (255, 180, 0), -1)
    cv2.circle(frame, (540, 320), 10, (255, 255, 255), -1)
    gem_tmpl = frame[300:340, 500:580].copy()

    interceptor = PopupInterceptor(block_gem_spending=True)
    interceptor.add_rule(
        PopupRule(
            name="gem_confirm_modal",
            category=PopupCategory.GEM_SPEND_WARNING,
            roi_box=[480, 280, 600, 360],
            template=gem_tmpl,
            cancel_xy=(450, 480),
        )
    )
    res = interceptor.inspect(frame)
    assert res.outcome == InterceptOutcome.BLOCKED_GEM_SPEND
    assert res.action_xy == (450, 480)
    assert is_gem_cost_present(frame, ocr_text="Spend 300 Gem?") is True


def test_watchdog_signals_and_circuit_breaker() -> None:
    wd = Watchdog(
        default_state_timeout_sec=10.0,
        noop_repeat_limit=3,
        circuit_breaker_limit=3,
        circuit_breaker_window_sec=120.0,
    )
    # 1. No-Op loop -> LEVEL_2_POPUP_SWEEP
    wd.record_action("LOBBY", "click:ark")
    wd.record_action("LOBBY", "click:ark")
    wd.record_action("LOBBY", "click:ark")
    alert = wd.check("LOBBY", now=1.0)
    assert alert.level == RecoveryLevel.LEVEL_2_POPUP_SWEEP

    # 2. Ping-Pong A -> B -> A -> B -> LEVEL_3_STATE_RESYNC, then Circuit Breaker -> LEVEL_4_SAFE_HALT
    for idx, t in enumerate((2.0, 10.0, 20.0)):
        wd.record_state("A", now=t)
        wd.record_state("B", now=t + 0.5)
        wd.record_state("A", now=t + 1.0)
        a = wd.check("B", now=t + 1.5)
        if idx < 2:
            assert a.level == RecoveryLevel.LEVEL_3_STATE_RESYNC
        else:
            assert a.level == RecoveryLevel.LEVEL_4_SAFE_HALT


def test_base_state_machine_step_flow(tmp_path: Path) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(frame, (1000, 80), (1050, 120), (0, 200, 255), -1)
    cv2.line(frame, (1010, 90), (1040, 110), (255, 255, 255), 2)
    cv2.line(frame, (1040, 90), (1010, 110), (255, 255, 255), 2)
    ad_x_tmpl = frame[80:120, 1000:1050].copy()

    interceptor = PopupInterceptor(block_gem_spending=True)
    interceptor.add_rule(
        PopupRule(
            name="promo_close",
            category=PopupCategory.AD_PROMO,
            roi_box=[990, 70, 1060, 130],
            template=ad_x_tmpl,
            dismiss_xy=(1025, 100),
        )
    )
    ctx = _make_ctx(tmp_path, interceptor=interceptor)

    class _DummyFSM(BaseStateMachine):
        mode_name = "dummy"

        def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
            return StateStepResult(next_state="DONE", status=MachineStatus.COMPLETED, action_signature="done")

    fsm = _DummyFSM(ctx, initial_state="START")
    # Tick 1: PopupInterceptor intercepts AD_PROMO before handle_state runs
    r1 = fsm.step(frame)
    assert r1.status == MachineStatus.CONTINUE
    assert fsm.current_state == "START"

    # Tick 2: Popup cleared (blank frame) -> handle_state executes
    r2 = fsm.step(np.zeros_like(frame))
    assert r2.status == MachineStatus.COMPLETED
    assert fsm.current_state == "DONE"

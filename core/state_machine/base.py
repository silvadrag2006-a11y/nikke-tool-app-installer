"""Base Finite State Machine integrating Popup Interceptor, Watchdog, and Incident Logger."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from core.input.controller import InputController
from core.input.hotkeys import HotkeyEngine
from core.state_machine.popup_interceptor import InterceptOutcome, PopupInterceptor
from core.watchdog.incident_logger import IncidentLogger
from core.watchdog.watchdog import RecoveryLevel, Watchdog


class MachineStatus(str, Enum):
    CONTINUE = "CONTINUE"
    COMPLETED = "COMPLETED"
    DEFERRED = "DEFERRED"
    BLOCKED_PROGRESSION = "BLOCKED_PROGRESSION"
    FAILED_ERROR = "FAILED_ERROR"
    SAFE_HALTED = "SAFE_HALTED"


@dataclass
class StateStepResult:
    """Outcome returned by a single state handler execution."""

    next_state: str
    status: MachineStatus = MachineStatus.CONTINUE
    action_signature: str = ""
    notes: str = ""


@dataclass
class BotContext:
    """Shared runtime services passed to every mode State Machine."""

    settings: dict[str, Any]
    selectors: dict[str, Any]
    input_ctrl: InputController
    hotkeys: HotkeyEngine
    interceptor: PopupInterceptor
    watchdog: Watchdog
    incident_logger: IncidentLogger
    hwnd: int | None = None
    client_origin: tuple[int, int] = (0, 0)
    client_size: tuple[int, int] = (1280, 720)
    extra: dict[str, Any] = field(default_factory=dict)


class BaseStateMachine(ABC):
    """Base FSM that runs PopupInterceptor -> Watchdog -> state handler on every frame."""

    mode_name: str = "base"

    def __init__(self, ctx: BotContext, initial_state: str) -> None:
        self.ctx = ctx
        self.current_state = initial_state
        self.retry_count = 0
        self.ctx.watchdog.reset_for_mode()

    @abstractmethod
    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        """Execute logic for the given state on the captured frame."""

    def on_resync(self, frame_bgr: np.ndarray) -> str:
        """Override in subclasses to recover state from screen anchors; defaults to initial state."""
        _ = frame_bgr
        return self.current_state

    def step(self, frame_bgr: np.ndarray) -> StateStepResult:
        """Run one protected FSM tick: PopupInterceptor -> Watchdog -> handle_state."""
        # 1. Popup & Alert Interceptor runs first
        intercept = self.ctx.interceptor.inspect(frame_bgr)
        if intercept.outcome == InterceptOutcome.BLOCKED_GEM_SPEND:
            if intercept.action_xy:
                self.ctx.input_ctrl.click(
                    *intercept.action_xy,
                    target=f"cancel_gem_{intercept.rule_name}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            self.ctx.incident_logger.log_incident(
                mode=self.mode_name,
                state=self.current_state,
                error_code="GEM_SPEND_BLOCKED",
                severity="WARNING",
                frame_bgr=frame_bgr,
                click_xy=intercept.action_xy,
                diagnostics={"rule": intercept.rule_name},
            )
            return StateStepResult(
                next_state=self.current_state,
                status=MachineStatus.DEFERRED,
                action_signature=f"blocked_gem:{intercept.rule_name}",
                notes="Blocked unexpected Gem spending popup",
            )

        if intercept.outcome == InterceptOutcome.DISMISSED:
            if intercept.action_xy:
                self.ctx.input_ctrl.click(
                    *intercept.action_xy,
                    target=f"dismiss_{intercept.rule_name}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            return StateStepResult(
                next_state=self.current_state,
                status=MachineStatus.CONTINUE,
                action_signature=f"dismiss:{intercept.rule_name}",
                notes=f"Dismissed popup {intercept.rule_name}",
            )

        if intercept.outcome == InterceptOutcome.NETWORK_RETRY:
            if intercept.action_xy:
                self.ctx.input_ctrl.click(
                    *intercept.action_xy,
                    target=f"network_retry_{intercept.rule_name}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            return StateStepResult(
                next_state=self.current_state,
                status=MachineStatus.CONTINUE,
                action_signature=f"network_retry:{intercept.rule_name}",
                notes="Retrying network popup",
            )

        # 2. Watchdog check
        alert = self.ctx.watchdog.check(self.current_state, frame_bgr=frame_bgr)
        if alert.level == RecoveryLevel.LEVEL_4_SAFE_HALT:
            self.ctx.incident_logger.log_incident(
                mode=self.mode_name,
                state=self.current_state,
                error_code=alert.signal,
                severity="ERROR",
                frame_bgr=frame_bgr,
                diagnostics={"detail": alert.detail},
            )
            return StateStepResult(
                next_state=self.current_state,
                status=MachineStatus.SAFE_HALTED,
                notes=alert.detail,
            )

        if alert.level == RecoveryLevel.LEVEL_3_STATE_RESYNC:
            self.current_state = self.on_resync(frame_bgr)
            return StateStepResult(
                next_state=self.current_state,
                status=MachineStatus.CONTINUE,
                action_signature="watchdog_resync",
                notes=alert.detail,
            )

        # 3. Normal state execution
        result = self.handle_state(self.current_state, frame_bgr)
        if result.action_signature:
            self.ctx.watchdog.record_action(self.current_state, result.action_signature)
        self.current_state = result.next_state
        return result

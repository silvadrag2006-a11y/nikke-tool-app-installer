"""Watchdog: monitors 5 health signals and escalates across 4 recovery levels + Circuit Breaker."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from core.vision.matcher import frame_diff_ratio


class RecoveryLevel(str, Enum):
    NONE = "NONE"
    LEVEL_1_SOFT_NUDGE = "LEVEL_1_SOFT_NUDGE"
    LEVEL_2_POPUP_SWEEP = "LEVEL_2_POPUP_SWEEP"
    LEVEL_3_STATE_RESYNC = "LEVEL_3_STATE_RESYNC"
    LEVEL_4_SAFE_HALT = "LEVEL_4_SAFE_HALT"


@dataclass(frozen=True)
class WatchdogAlert:
    level: RecoveryLevel
    signal: str
    detail: str


class Watchdog:
    """Monitors state timeouts, frame stalls, no-op action loops, ping-pong transitions & circuit breaker."""

    def __init__(
        self,
        default_state_timeout_sec: float = 30.0,
        state_timeouts: dict[str, float] | None = None,
        stall_timeout_sec: float = 20.0,
        noop_repeat_limit: int = 3,
        ping_pong_window: int = 6,
        circuit_breaker_limit: int = 3,
        circuit_breaker_window_sec: float = 120.0,
    ) -> None:
        self.default_state_timeout_sec = default_state_timeout_sec
        self.state_timeouts = state_timeouts or {"IN_COMBAT": 180.0, "BOSS_COMBAT": 180.0}
        self.stall_timeout_sec = stall_timeout_sec
        self.noop_repeat_limit = noop_repeat_limit
        self.ping_pong_window = ping_pong_window
        self.circuit_breaker_limit = circuit_breaker_limit
        self.circuit_breaker_window_sec = circuit_breaker_window_sec

        self._current_state: str | None = None
        self._state_entered_at: float = time.monotonic()
        self._last_frame: np.ndarray | None = None
        self._last_frame_changed_at: float = time.monotonic()
        self._recent_actions: deque[tuple[str, str]] = deque(maxlen=10)
        self._recent_states: deque[str] = deque(maxlen=ping_pong_window)
        self._resync_timestamps: deque[float] = deque(maxlen=20)

    def reset_for_mode(self) -> None:
        """Reset per-mode tracking when starting a new mode."""
        self._current_state = None
        self._last_frame = None
        self._recent_actions.clear()
        self._recent_states.clear()

    def record_state(self, state: str, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        if state != self._current_state:
            self._current_state = state
            self._state_entered_at = ts
            self._recent_states.append(state)

    def record_action(self, state: str, action_signature: str) -> None:
        self._recent_actions.append((state, action_signature))

    def _is_ping_pong(self) -> bool:
        if len(self._recent_states) < 4:
            return False
        tail = list(self._recent_states)[-4:]
        return tail[0] != tail[1] and tail[0] == tail[2] and tail[1] == tail[3]

    def _is_noop_loop(self) -> bool:
        if len(self._recent_actions) < self.noop_repeat_limit:
            return False
        tail = list(self._recent_actions)[-self.noop_repeat_limit :]
        return len(set(tail)) == 1 and tail[0][1] != ""

    def _trigger_resync_or_halt(self, signal: str, detail: str, now: float) -> WatchdogAlert:
        while (
            self._resync_timestamps
            and (now - self._resync_timestamps[0]) > self.circuit_breaker_window_sec
        ):
            self._resync_timestamps.popleft()

        self._resync_timestamps.append(now)
        if len(self._resync_timestamps) >= self.circuit_breaker_limit:
            return WatchdogAlert(
                level=RecoveryLevel.LEVEL_4_SAFE_HALT,
                signal=f"{signal}_CIRCUIT_BREAKER",
                detail=f"{detail} (exceeded {self.circuit_breaker_limit} resyncs in {self.circuit_breaker_window_sec:.0f}s)",
            )
        return WatchdogAlert(
            level=RecoveryLevel.LEVEL_3_STATE_RESYNC,
            signal=signal,
            detail=detail,
        )

    def check(
        self,
        state: str,
        frame_bgr: np.ndarray | None = None,
        now: float | None = None,
    ) -> WatchdogAlert:
        """Evaluate all Watchdog signals and return the highest-severity intervention needed."""
        ts = now if now is not None else time.monotonic()
        self.record_state(state, now=ts)

        # 1. State Timeout
        timeout = self.state_timeouts.get(state, self.default_state_timeout_sec)
        elapsed = ts - self._state_entered_at
        if elapsed > timeout:
            return self._trigger_resync_or_halt(
                "STATE_TIMEOUT",
                f"State '{state}' exceeded {timeout:.1f}s (elapsed={elapsed:.1f}s)",
                ts,
            )

        # 2. Ping-Pong Transition (A -> B -> A -> B)
        if self._is_ping_pong():
            self._recent_states.clear()
            return self._trigger_resync_or_halt(
                "PING_PONG_TRANSITION",
                f"Detected A->B->A->B oscillation ending at '{state}'",
                ts,
            )

        # 3. No-Op Action Loop
        if self._is_noop_loop():
            self._recent_actions.clear()
            return WatchdogAlert(
                level=RecoveryLevel.LEVEL_2_POPUP_SWEEP,
                signal="NOOP_ACTION_LOOP",
                detail=f"Repeated identical action {self.noop_repeat_limit}x in '{state}'",
            )

        # 4. Stall / Static Frame
        if frame_bgr is not None and frame_bgr.size > 0:
            if self._last_frame is not None and frame_diff_ratio(self._last_frame, frame_bgr) > 0.005:
                self._last_frame_changed_at = ts
            elif self._last_frame is None:
                self._last_frame_changed_at = ts
            self._last_frame = frame_bgr

            stall_elapsed = ts - self._last_frame_changed_at
            if stall_elapsed > self.stall_timeout_sec and state not in ("IN_COMBAT", "BOSS_COMBAT"):
                return WatchdogAlert(
                    level=RecoveryLevel.LEVEL_1_SOFT_NUDGE,
                    signal="STATIC_FRAME_STALL",
                    detail=f"Frame unchanged for {stall_elapsed:.1f}s in '{state}'",
                )

        return WatchdogAlert(level=RecoveryLevel.NONE, signal="OK", detail="")

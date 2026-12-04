"""Map Scavenger FSM: collects hidden Relics / Lost Items (A/B counter) via Serpentine Grid Sweep."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult
from core.vision.matcher import frame_diff_ratio


def build_serpentine_grid(rows: int = 3, cols: int = 3) -> list[tuple[int, int]]:
    """Generate (row, col) cells in serpentine zig-zag order."""
    order: list[tuple[int, int]] = []
    for r in range(rows):
        col_range = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in col_range:
            order.append((r, c))
    return order


class GridCameraSweep:
    """Tracks serpentine camera sweep progress and detects map boundary stalls."""

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        drag_px: int = 220,
        center_xy: tuple[int, int] = (640, 360),
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.drag_px = drag_px
        self.center_xy = center_xy
        self.path = build_serpentine_grid(rows, cols)
        self.step_idx = 0
        self._same_dir_stalls = 0
        self._last_dir: tuple[int, int] | None = None
        self._prev_frame: np.ndarray | None = None

    @property
    def exhausted(self) -> bool:
        return self.step_idx >= len(self.path) - 1

    def next_drag_vector(self, current_frame: np.ndarray | None = None) -> tuple[int, int, int, int] | None:
        """
        Return (x1, y1, x2, y2) drag coordinates to pan camera to the next grid cell,
        or None if sweep is complete.
        """
        if self.exhausted:
            return None

        cur_r, cur_c = self.path[self.step_idx]
        nxt_r, nxt_c = self.path[self.step_idx + 1]
        dr, dc = nxt_r - cur_r, nxt_c - cur_c

        # Check boundary stall if frame barely changed after consecutive drags in same direction
        if current_frame is not None and self._prev_frame is not None:
            if frame_diff_ratio(self._prev_frame, current_frame) < 0.01 and self._last_dir == (dr, dc):
                self._same_dir_stalls += 1
            else:
                self._same_dir_stalls = 0

        if current_frame is not None:
            self._prev_frame = current_frame.copy()

        # If 2 consecutive stalls in same horizontal direction, fast-forward to next row
        if self._same_dir_stalls >= 2 and dc != 0:
            while self.step_idx < len(self.path) - 1 and self.path[self.step_idx + 1][0] == cur_r:
                self.step_idx += 1
            self._same_dir_stalls = 0
            if self.exhausted:
                return None
            cur_r, cur_c = self.path[self.step_idx]
            nxt_r, nxt_c = self.path[self.step_idx + 1]
            dr, dc = nxt_r - cur_r, nxt_c - cur_c

        self._last_dir = (dr, dc)
        self.step_idx += 1

        # To pan camera right (dc > 0), drag mouse left (dx < 0)
        cx, cy = self.center_xy
        x2 = cx - dc * self.drag_px
        y2 = cy - dr * self.drag_px
        return cx, cy, x2, y2


@dataclass(frozen=True)
class MapScavengerSnapshot:
    collected_count: int
    total_count: int
    relic_candidates: tuple[tuple[int, int], ...] = ()
    claim_popup_visible: bool = False
    blocking_obstacle_xy: tuple[int, int] | None = None
    character_stalled: bool = False
    claim_dismiss_xy: tuple[int, int] = (640, 580)


class MapScavengerFSM(BaseStateMachine):
    """Sweeps Campaign / Lost Sector / Event maps to collect all hidden collectibles (0/15 -> 15/15)."""

    mode_name = "map_scavenger"

    def __init__(
        self,
        ctx: BotContext,
        screen_reader: Callable[[np.ndarray], MapScavengerSnapshot],
        grid_rows: int = 3,
        grid_cols: int = 3,
        max_retries_per_target: int = 3,
    ) -> None:
        super().__init__(ctx, initial_state="COUNTER_CHECK")
        self.screen_reader = screen_reader
        self.sweep = GridCameraSweep(rows=grid_rows, cols=grid_cols)
        self.max_retries_per_target = max_retries_per_target
        self.tried_targets_blacklist: list[tuple[int, int]] = []
        self._active_target: tuple[int, int] | None = None
        self._active_retries = 0
        self._count_before_move = 0

    def _is_blacklisted(self, xy: tuple[int, int], radius: int = 24) -> bool:
        return any(math.hypot(xy[0] - bx, xy[1] - by) <= radius for bx, by in self.tried_targets_blacklist)

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)

        if state == "COUNTER_CHECK":
            if snap.total_count > 0 and snap.collected_count >= snap.total_count:
                return StateStepResult("SCAVENGE_COMPLETE", MachineStatus.COMPLETED, "collectibles_complete")
            return StateStepResult("GRID_SCAN_AND_DETECT", MachineStatus.CONTINUE, "counter_needs_scavenge")

        if state == "GRID_SCAN_AND_DETECT":
            if snap.total_count > 0 and snap.collected_count >= snap.total_count:
                return StateStepResult("SCAVENGE_COMPLETE", MachineStatus.COMPLETED, "collectibles_complete")

            valid = [xy for xy in snap.relic_candidates if not self._is_blacklisted(xy)]
            if valid:
                # Pick candidate closest to screen center (640, 360)
                target = min(valid, key=lambda p: math.hypot(p[0] - 640, p[1] - 360))
                self._active_target = target
                self._active_retries = 0
                self._count_before_move = snap.collected_count
                self.ctx.input_ctrl.click(
                    *target,
                    target="scavenger_move_to_relic",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("MOVE_TO_TARGET", MachineStatus.CONTINUE, f"move_to_relic:{target}")

            return StateStepResult("CAMERA_GRID_STEP", MachineStatus.CONTINUE, "no_visible_relic")

        if state == "MOVE_TO_TARGET":
            if snap.claim_popup_visible:
                return StateStepResult("CLAIM_POPUP_CLEAR", MachineStatus.CONTINUE, "relic_popup_opened")
            if snap.collected_count > self._count_before_move:
                return StateStepResult("COUNTER_CHECK", MachineStatus.CONTINUE, "relic_collected")
            if snap.character_stalled or snap.blocking_obstacle_xy is not None:
                return StateStepResult("OBSTACLE_RESOLVE", MachineStatus.CONTINUE, "obstacle_detected")
            return StateStepResult("MOVE_TO_TARGET", MachineStatus.CONTINUE, "moving_to_relic")

        if state == "CLAIM_POPUP_CLEAR":
            self.ctx.input_ctrl.click(
                *snap.claim_dismiss_xy,
                target="scavenger_claim_dismiss",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("COUNTER_CHECK", MachineStatus.CONTINUE, "claim_popup_cleared")

        if state == "OBSTACLE_RESOLVE":
            self._active_retries += 1
            if snap.blocking_obstacle_xy is not None:
                self.ctx.input_ctrl.click(
                    *snap.blocking_obstacle_xy,
                    target="scavenger_clear_obstacle",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("GRID_SCAN_AND_DETECT", MachineStatus.CONTINUE, "attack_blocking_mob")

            if self._active_retries >= self.max_retries_per_target and self._active_target is not None:
                self.tried_targets_blacklist.append(self._active_target)
                self.ctx.incident_logger.log_incident(
                    mode=self.mode_name,
                    state=state,
                    error_code="RELIC_TARGET_UNREACHABLE",
                    severity="INFO",
                    frame_bgr=frame_bgr,
                    click_xy=self._active_target,
                )
                self._active_target = None
                return StateStepResult("GRID_SCAN_AND_DETECT", MachineStatus.CONTINUE, "blacklist_stubborn_relic")

            # Nudge click around target (±16 px)
            if self._active_target is not None:
                offsets = [(16, 0), (-16, 0), (0, 16), (0, -16)]
                dx, dy = offsets[(self._active_retries - 1) % len(offsets)]
                nx = max(0, min(1279, self._active_target[0] + dx))
                ny = max(0, min(719, self._active_target[1] + dy))
                self.ctx.input_ctrl.click(
                    nx,
                    ny,
                    target="scavenger_nudge_target",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            return StateStepResult("MOVE_TO_TARGET", MachineStatus.CONTINUE, "nudge_retry_relic")

        if state == "CAMERA_GRID_STEP":
            drag_vec = self.sweep.next_drag_vector(frame_bgr)
            if drag_vec is None:
                return StateStepResult("SCAVENGE_COMPLETE", MachineStatus.COMPLETED, "grid_sweep_finished")
            self.ctx.input_ctrl.drag(
                *drag_vec,
                target="scavenger_camera_pan",
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("GRID_SCAN_AND_DETECT", MachineStatus.CONTINUE, "camera_grid_step")

        return StateStepResult("SCAVENGE_COMPLETE", MachineStatus.COMPLETED, "scavenge_done")

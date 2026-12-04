"""Outpost Defense, Free Wipe Out, and Dispatch Board State Machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from core.capture.window_capture import slice_roi
from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult
from core.state_machine.popup_interceptor import is_gem_cost_present
from core.vision.matcher import check_button_active, check_red_dot

DEFAULT_DISPATCH_WEIGHTS: dict[str, int] = {
    "gem": 100,
    "recruit_voucher": 90,
    "mold": 75,
    "core_dust": 65,
    "skill_mat": 55,
    "bond_ticket": 40,
    "credit": 20,
}


@dataclass(frozen=True)
class DispatchTaskCandidate:
    """Represents a dispatch mission on the board."""

    index: int
    reward_type: str
    click_xy: tuple[int, int]
    is_completed: bool = False
    is_locked: bool = False


def rank_dispatch_candidates(
    candidates: list[DispatchTaskCandidate],
    weights: dict[str, int] | None = None,
) -> list[DispatchTaskCandidate]:
    """Sort available (non-locked, non-completed) dispatch tasks by reward priority."""
    w = weights or DEFAULT_DISPATCH_WEIGHTS
    eligible = [c for c in candidates if not c.is_locked and not c.is_completed]
    return sorted(eligible, key=lambda c: w.get(c.reward_type.lower(), 0), reverse=True)


class OutpostFSM(BaseStateMachine):
    """Handles Outpost Defense claim, free-only Wipe Out, and Dispatch board."""

    mode_name = "outpost"

    def __init__(
        self,
        ctx: BotContext,
        wipe_out_free_only: bool = True,
        dispatch_enabled: bool = True,
        dispatch_scanner: Callable[[np.ndarray], list[DispatchTaskCandidate]] | None = None,
        ocr_reader: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        super().__init__(ctx, initial_state="OUTPOST_HUB")
        self.wipe_out_free_only = wipe_out_free_only
        self.dispatch_enabled = dispatch_enabled
        self.dispatch_scanner = dispatch_scanner
        self.ocr_reader = ocr_reader
        self._defense_claimed = False
        self._wipe_out_checked = False

    def _roi(self, key: str, default: list[int]) -> list[int]:
        rois = self.ctx.selectors.get("screens", {}).get("outpost", {}).get("rois", {})
        return rois.get(key, {}).get("box", default)

    @staticmethod
    def _center(box: list[int]) -> tuple[int, int]:
        return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        if state == "OUTPOST_HUB":
            if not self._defense_claimed:
                def_box = self._roi("defense_claim_btn", [280, 520, 440, 580])
                has_dot, _ = check_red_dot(slice_roi(frame_bgr, def_box))
                self._defense_claimed = True
                if has_dot:
                    self.ctx.input_ctrl.click(
                        *self._center(def_box),
                        target="outpost_defense_claim",
                        hwnd=self.ctx.hwnd,
                        client_origin=self.ctx.client_origin,
                        client_size=self.ctx.client_size,
                    )
                    return StateStepResult("OUTPOST_HUB", MachineStatus.CONTINUE, "claim_outpost_defense")

            if not self._wipe_out_checked:
                self._wipe_out_checked = True
                wipe_box = self._roi("wipe_out_btn", [460, 520, 620, 580])
                wipe_roi = slice_roi(frame_bgr, wipe_box)
                wipe_text = self.ocr_reader(wipe_roi) if self.ocr_reader else ""
                gem_cost = is_gem_cost_present(wipe_roi, ocr_text=wipe_text)
                if self.wipe_out_free_only and gem_cost:
                    return StateStepResult(
                        "DISPATCH_BOARD" if self.dispatch_enabled else "OUTPOST_DONE",
                        MachineStatus.CONTINUE if self.dispatch_enabled else MachineStatus.COMPLETED,
                        "skip_wipe_out_gem",
                        notes="Skipped Wipe Out because Gem cost detected",
                    )
                active, _ = check_button_active(wipe_roi)
                if active and not gem_cost:
                    self.ctx.input_ctrl.click(
                        *self._center(wipe_box),
                        target="outpost_wipe_out_free",
                        hwnd=self.ctx.hwnd,
                        client_origin=self.ctx.client_origin,
                        client_size=self.ctx.client_size,
                    )
                    return StateStepResult(
                        "DISPATCH_BOARD" if self.dispatch_enabled else "OUTPOST_DONE",
                        MachineStatus.CONTINUE if self.dispatch_enabled else MachineStatus.COMPLETED,
                        "wipe_out_free",
                    )

            if self.dispatch_enabled:
                board_box = self._roi("dispatch_board_btn", [650, 520, 810, 580])
                self.ctx.input_ctrl.click(
                    *self._center(board_box),
                    target="open_dispatch_board",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("DISPATCH_BOARD", MachineStatus.CONTINUE, "open_dispatch")
            return StateStepResult("OUTPOST_DONE", MachineStatus.COMPLETED, "outpost_done")

        if state == "DISPATCH_BOARD":
            candidates = self.dispatch_scanner(frame_bgr) if self.dispatch_scanner else []
            completed = [c for c in candidates if c.is_completed]
            if completed:
                self.ctx.input_ctrl.click(
                    *completed[0].click_xy,
                    target=f"claim_dispatch_{completed[0].index}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("DISPATCH_BOARD", MachineStatus.CONTINUE, f"claim_dispatch:{completed[0].index}")

            ranked = rank_dispatch_candidates(candidates)
            if ranked:
                top = ranked[0]
                self.ctx.input_ctrl.click(
                    *top.click_xy,
                    target=f"select_dispatch_{top.reward_type}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("ASSIGN_SQUAD", MachineStatus.CONTINUE, f"select_dispatch:{top.index}")

            return StateStepResult("DISPATCH_DONE", MachineStatus.COMPLETED, "dispatch_all_done")

        if state == "ASSIGN_SQUAD":
            auto_box = self._roi("dispatch_auto_assign_btn", [820, 600, 960, 650])
            confirm_box = self._roi("dispatch_confirm_btn", [980, 600, 1120, 650])
            self.ctx.input_ctrl.click(
                *self._center(auto_box),
                target="dispatch_auto_assign",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            self.ctx.input_ctrl.click(
                *self._center(confirm_box),
                target="dispatch_confirm",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("DISPATCH_BOARD", MachineStatus.CONTINUE, "assign_and_dispatch")

        return StateStepResult("OUTPOST_DONE", MachineStatus.COMPLETED, "outpost_complete")

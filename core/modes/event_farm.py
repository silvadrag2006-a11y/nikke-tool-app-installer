"""Event Farm State Machine with ticket/CP checks and Gem ticket-purchase guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class EventSnapshot:
    tickets_remaining: int
    buy_ticket_gem_popup: bool = False
    quick_battle_available: bool = False
    squad_cp: int = 0
    recommended_cp: int = 0
    battle_finished: bool = False
    stage_select_xy: tuple[int, int] = (860, 420)
    enter_battle_xy: tuple[int, int] = (960, 620)
    quick_battle_xy: tuple[int, int] = (760, 620)
    cancel_gem_popup_xy: tuple[int, int] = (480, 520)


class EventFarmFSM(BaseStateMachine):
    """Farms optimal Event stages with free daily tickets while blocking Gem ticket refills."""

    mode_name = "event_farm"

    def __init__(
        self,
        ctx: BotContext,
        screen_reader: Callable[[np.ndarray], EventSnapshot],
        max_cp_deficit_ratio: float = 0.10,
        prefer_quick_battle: bool = True,
    ) -> None:
        super().__init__(ctx, initial_state="EVENT_HUB")
        self.screen_reader = screen_reader
        self.max_cp_deficit_ratio = max_cp_deficit_ratio
        self.prefer_quick_battle = prefer_quick_battle

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)
        block_gems = bool(self.ctx.settings.get("safety", {}).get("block_gem_spending", True))

        if snap.buy_ticket_gem_popup and block_gems:
            self.ctx.input_ctrl.click(
                *snap.cancel_gem_popup_xy,
                target="event_cancel_buy_ticket_gem",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("STOP_EVENT_FARM", MachineStatus.COMPLETED, "cancel_gem_ticket_popup")

        if state == "EVENT_HUB":
            if snap.tickets_remaining <= 0:
                return StateStepResult("STOP_EVENT_FARM", MachineStatus.COMPLETED, "event_tickets_exhausted")
            self.ctx.input_ctrl.click(
                *snap.stage_select_xy,
                target="event_select_farm_stage",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("STAGE_SELECT", MachineStatus.CONTINUE, "open_event_stage")

        if state == "STAGE_SELECT":
            if snap.tickets_remaining <= 0:
                return StateStepResult("STOP_EVENT_FARM", MachineStatus.COMPLETED, "event_tickets_exhausted")
            if snap.recommended_cp > 0:
                deficit = (snap.recommended_cp - snap.squad_cp) / float(snap.recommended_cp)
                if deficit > self.max_cp_deficit_ratio:
                    return StateStepResult("STOP_EVENT_FARM", MachineStatus.BLOCKED_PROGRESSION, "event_cp_too_low")

            if self.prefer_quick_battle and snap.quick_battle_available:
                self.ctx.input_ctrl.click(
                    *snap.quick_battle_xy,
                    target="event_quick_battle",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("EVENT_RESULT", MachineStatus.CONTINUE, "event_quick_battle")

            self.ctx.input_ctrl.click(
                *snap.enter_battle_xy,
                target="event_enter_combat",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("EVENT_COMBAT", MachineStatus.CONTINUE, "enter_event_combat")

        if state == "EVENT_COMBAT":
            if not snap.battle_finished:
                return StateStepResult("EVENT_COMBAT", MachineStatus.CONTINUE, "wait_event_combat")
            return StateStepResult("EVENT_RESULT", MachineStatus.CONTINUE, "event_combat_done")

        if state == "EVENT_RESULT":
            if snap.tickets_remaining <= 0:
                return StateStepResult("STOP_EVENT_FARM", MachineStatus.COMPLETED, "event_farm_complete")
            self.ctx.hotkeys.trigger("ACTION_NEXT_STAGE", hwnd=self.ctx.hwnd)
            return StateStepResult("STAGE_SELECT", MachineStatus.CONTINUE, "event_repeat_stage")

        return StateStepResult("STOP_EVENT_FARM", MachineStatus.COMPLETED, "event_done")

"""Interception (EX / Anomaly) State Machine with Quick Battle & Early Exit at target stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class InterceptionSnapshot:
    attempts_remaining: int
    quick_battle_available: bool = False
    is_mock_battle_selected: bool = False
    in_combat: bool = False
    current_stage: int = 0
    battle_finished: bool = False
    real_battle_xy: tuple[int, int] = (960, 620)
    quick_battle_xy: tuple[int, int] = (760, 620)
    boss_select_xy: tuple[int, int] = (640, 360)
    pause_exit_xy: tuple[int, int] = (1210, 45)
    result_continue_xy: tuple[int, int] = (640, 640)


class InterceptionFSM(BaseStateMachine):
    """Automates Interception / Anomaly Interception daily attempts."""

    mode_name = "interception"

    def __init__(
        self,
        ctx: BotContext,
        screen_reader: Callable[[np.ndarray], InterceptionSnapshot],
        prefer_quick_battle: bool = True,
        early_exit_stage: int | None = None,
    ) -> None:
        super().__init__(ctx, initial_state="MODE_SELECT")
        self.screen_reader = screen_reader
        self.prefer_quick_battle = prefer_quick_battle
        self.early_exit_stage = early_exit_stage

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)

        if state == "MODE_SELECT":
            self.ctx.input_ctrl.click(
                *snap.boss_select_xy,
                target="interception_select_boss",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("BATTLE_PREP", MachineStatus.CONTINUE, "select_boss")

        if state == "BATTLE_PREP":
            if snap.attempts_remaining <= 0:
                return StateStepResult("INTERCEPTION_DONE", MachineStatus.COMPLETED, "interception_exhausted")

            if snap.is_mock_battle_selected:
                # Guard against accidentally entering Mock Battle (no rewards)
                self.ctx.input_ctrl.click(
                    *snap.real_battle_xy,
                    target="interception_switch_real_battle",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("BATTLE_PREP", MachineStatus.CONTINUE, "avoid_mock_battle")

            if self.prefer_quick_battle and snap.quick_battle_available:
                self.ctx.input_ctrl.click(
                    *snap.quick_battle_xy,
                    target="interception_quick_battle",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("REWARD_SUMMARY", MachineStatus.CONTINUE, "quick_battle")

            self.ctx.input_ctrl.click(
                *snap.real_battle_xy,
                target="interception_enter_combat",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("BOSS_COMBAT", MachineStatus.CONTINUE, "enter_boss_combat")

        if state == "BOSS_COMBAT":
            if self.early_exit_stage is not None and snap.current_stage >= self.early_exit_stage:
                self.ctx.hotkeys.trigger("ACTION_BACK_OR_PAUSE", hwnd=self.ctx.hwnd)
                return StateStepResult("REWARD_SUMMARY", MachineStatus.CONTINUE, "early_exit_target_stage")
            if not snap.battle_finished:
                return StateStepResult("BOSS_COMBAT", MachineStatus.CONTINUE, "wait_boss_combat")
            return StateStepResult("REWARD_SUMMARY", MachineStatus.CONTINUE, "boss_combat_done")

        if state == "REWARD_SUMMARY":
            self.ctx.input_ctrl.click(
                *snap.result_continue_xy,
                target="interception_claim_reward",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            if snap.attempts_remaining <= 0:
                return StateStepResult("INTERCEPTION_DONE", MachineStatus.COMPLETED, "interception_complete")
            return StateStepResult("BATTLE_PREP", MachineStatus.CONTINUE, "next_attempt")

        return StateStepResult("INTERCEPTION_DONE", MachineStatus.COMPLETED, "interception_done")

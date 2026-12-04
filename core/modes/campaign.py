"""Campaign State Machine with CP threshold, hotkey chain ('T'), dialogue skip (']') & Base Defense retry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class CampaignSnapshot:
    phase: str  # "MAP_IDLE", "STAGE_PREVIEW", "IN_COMBAT", "POST_BATTLE", "CHAPTER_TRANSITION"
    squad_cp: int = 0
    recommended_cp: int = 0
    story_dialogue_visible: bool = False
    auto_aim_on: bool = True
    auto_burst_on: bool = True
    victory: bool = False
    defeat_time_over: bool = False
    mission_target_xy: tuple[int, int] | None = (640, 360)
    enter_battle_xy: tuple[int, int] = (960, 620)
    auto_aim_xy: tuple[int, int] = (60, 60)
    auto_burst_xy: tuple[int, int] = (120, 60)
    next_stage_xy: tuple[int, int] = (960, 640)
    retry_xy: tuple[int, int] = (760, 640)


class CampaignFSM(BaseStateMachine):
    """Pushes Campaign stages using hotkey chains and CP safety thresholds."""

    mode_name = "campaign"

    def __init__(
        self,
        ctx: BotContext,
        screen_reader: Callable[[np.ndarray], CampaignSnapshot],
        max_cp_deficit_ratio: float = 0.15,
        use_hotkey_chain: bool = True,
        max_stages_per_run: int | None = None,
    ) -> None:
        super().__init__(ctx, initial_state="MAP_IDLE")
        self.screen_reader = screen_reader
        self.max_cp_deficit_ratio = max_cp_deficit_ratio
        self.use_hotkey_chain = use_hotkey_chain
        self.max_stages_per_run = max_stages_per_run
        self.stages_cleared = 0
        self._retried_time_over = False

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)

        if snap.story_dialogue_visible:
            self.ctx.hotkeys.trigger("ACTION_SKIP_DIALOGUE", hwnd=self.ctx.hwnd)
            return StateStepResult(state, MachineStatus.CONTINUE, "skip_story_dialogue")

        if snap.phase == "CHAPTER_TRANSITION":
            return StateStepResult("STOP_MODULE", MachineStatus.COMPLETED, "chapter_transition_complete")

        if state == "MAP_IDLE":
            if self.max_stages_per_run is not None and self.stages_cleared >= self.max_stages_per_run:
                return StateStepResult("STOP_MODULE", MachineStatus.COMPLETED, "max_stages_reached")
            if snap.mission_target_xy is None:
                return StateStepResult("STOP_MODULE", MachineStatus.COMPLETED, "no_more_stages")
            self.ctx.input_ctrl.click(
                *snap.mission_target_xy,
                target="campaign_mission_target",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("STAGE_PREVIEW", MachineStatus.CONTINUE, "open_stage_preview")

        if state == "STAGE_PREVIEW":
            if snap.recommended_cp > 0:
                deficit = (snap.recommended_cp - snap.squad_cp) / float(snap.recommended_cp)
                if deficit > self.max_cp_deficit_ratio:
                    return StateStepResult(
                        "STOP_MODULE",
                        MachineStatus.BLOCKED_PROGRESSION,
                        "cp_deficit_blocked",
                        notes=f"Deficit {deficit:.1%} > {self.max_cp_deficit_ratio:.1%}",
                    )
            self.ctx.input_ctrl.click(
                *snap.enter_battle_xy,
                target="campaign_enter_battle",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("IN_COMBAT", MachineStatus.CONTINUE, "enter_campaign_combat")

        if state == "IN_COMBAT":
            if not snap.auto_aim_on:
                self.ctx.input_ctrl.click(
                    *snap.auto_aim_xy,
                    target="enable_auto_aim",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            if not snap.auto_burst_on:
                self.ctx.input_ctrl.click(
                    *snap.auto_burst_xy,
                    target="enable_auto_burst",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            if snap.phase == "POST_BATTLE":
                return StateStepResult("POST_BATTLE", MachineStatus.CONTINUE, "combat_to_post_battle")
            return StateStepResult("IN_COMBAT", MachineStatus.CONTINUE, "wait_campaign_combat")

        if state == "POST_BATTLE":
            if snap.victory:
                self.stages_cleared += 1
                self._retried_time_over = False
                if self.max_stages_per_run is not None and self.stages_cleared >= self.max_stages_per_run:
                    self.ctx.hotkeys.trigger("ACTION_BACK_OR_PAUSE", hwnd=self.ctx.hwnd)
                    return StateStepResult("STOP_MODULE", MachineStatus.COMPLETED, "campaign_budget_done")

                if self.use_hotkey_chain:
                    self.ctx.hotkeys.trigger("ACTION_NEXT_STAGE", hwnd=self.ctx.hwnd)
                else:
                    self.ctx.input_ctrl.click(
                        *snap.next_stage_xy,
                        target="campaign_next_stage",
                        hwnd=self.ctx.hwnd,
                        client_origin=self.ctx.client_origin,
                        client_size=self.ctx.client_size,
                    )
                return StateStepResult("STAGE_PREVIEW", MachineStatus.CONTINUE, "chain_next_stage")

            # Defeat handling (Base Defense Time Over gets 1 retry)
            if snap.defeat_time_over and not self._retried_time_over:
                self._retried_time_over = True
                self.ctx.input_ctrl.click(
                    *snap.retry_xy,
                    target="campaign_retry_time_over",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("IN_COMBAT", MachineStatus.CONTINUE, "retry_time_over")

            return StateStepResult("STOP_MODULE", MachineStatus.BLOCKED_PROGRESSION, "campaign_defeat_stop")

        return StateStepResult("STOP_MODULE", MachineStatus.COMPLETED, "campaign_done")

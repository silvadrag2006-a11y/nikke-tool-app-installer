"""Tribe Tower State Machine handling shared daily attempts, CP gate & manufacturer caps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class TowerSnapshot:
    shared_attempts_remaining: int
    available_towers: tuple[str, ...]  # e.g. ("main", "elysion", "missilis", "tetra", "pilgrim")
    squad_cp: int = 0
    recommended_cp: int = 0
    missing_burst_role: bool = False
    tower_completed_cap: bool = False
    battle_finished: bool = False
    victory: bool = False
    tower_coords: dict[str, tuple[int, int]] | None = None
    battle_xy: tuple[int, int] = (960, 620)
    next_floor_xy: tuple[int, int] = (760, 640)


class TribeTowerFSM(BaseStateMachine):
    """Climbs General & Manufacturer Tribe Towers respecting shared attempt pool and CP deficit."""

    mode_name = "tribe_tower"

    def __init__(
        self,
        ctx: BotContext,
        screen_reader: Callable[[np.ndarray], TowerSnapshot],
        max_cp_deficit_ratio: float = 0.15,
        tower_priority: tuple[str, ...] = ("main", "elysion", "missilis", "tetra", "pilgrim"),
    ) -> None:
        super().__init__(ctx, initial_state="TOWER_HUB")
        self.screen_reader = screen_reader
        self.max_cp_deficit_ratio = max_cp_deficit_ratio
        self.tower_priority = tower_priority
        self.stuck_towers: set[str] = set()
        self.completed_cap_towers: set[str] = set()
        self._active_tower: str | None = None
        self._retried_floor: bool = False

    def _pick_next_tower(self, available: tuple[str, ...]) -> str | None:
        for t in self.tower_priority:
            if t in available and t not in self.stuck_towers and t not in self.completed_cap_towers:
                return t
        return None

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)

        if state == "TOWER_HUB":
            if snap.shared_attempts_remaining <= 0:
                return StateStepResult("TOWER_DONE", MachineStatus.COMPLETED, "tower_attempts_exhausted")
            nxt = self._pick_next_tower(snap.available_towers)
            if nxt is None:
                return StateStepResult("TOWER_DONE", MachineStatus.BLOCKED_PROGRESSION, "all_towers_stuck")
            self._active_tower = nxt
            self._retried_floor = False
            xy = (snap.tower_coords or {}).get(nxt, (640, 360))
            self.ctx.input_ctrl.click(
                *xy,
                target=f"select_tower_{nxt}",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("FLOOR_SELECT", MachineStatus.CONTINUE, f"enter_tower:{nxt}")

        if state == "FLOOR_SELECT":
            if snap.shared_attempts_remaining <= 0:
                return StateStepResult("TOWER_DONE", MachineStatus.COMPLETED, "tower_attempts_exhausted")
            if snap.tower_completed_cap and self._active_tower:
                self.completed_cap_towers.add(self._active_tower)
                return StateStepResult("TOWER_HUB", MachineStatus.CONTINUE, f"tower_cap:{self._active_tower}")
            if snap.missing_burst_role and self._active_tower:
                self.stuck_towers.add(self._active_tower)
                return StateStepResult("TOWER_HUB", MachineStatus.CONTINUE, f"missing_burst:{self._active_tower}")
            if snap.recommended_cp > 0:
                deficit = (snap.recommended_cp - snap.squad_cp) / float(snap.recommended_cp)
                if deficit > self.max_cp_deficit_ratio and self._active_tower:
                    self.stuck_towers.add(self._active_tower)
                    return StateStepResult("TOWER_HUB", MachineStatus.CONTINUE, f"cp_deficit_skip:{self._active_tower}")

            self.ctx.input_ctrl.click(
                *snap.battle_xy,
                target="tower_start_battle",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("TOWER_COMBAT", MachineStatus.CONTINUE, "tower_enter_combat")

        if state == "TOWER_COMBAT":
            if not snap.battle_finished:
                return StateStepResult("TOWER_COMBAT", MachineStatus.CONTINUE, "wait_tower_combat")
            if snap.victory:
                self._retried_floor = False
                if snap.shared_attempts_remaining <= 0:
                    return StateStepResult("TOWER_DONE", MachineStatus.COMPLETED, "tower_complete")
                self.ctx.input_ctrl.click(
                    *snap.next_floor_xy,
                    target="tower_next_floor",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("FLOOR_SELECT", MachineStatus.CONTINUE, "tower_victory_next")

            if not self._retried_floor:
                self._retried_floor = True
                return StateStepResult("FLOOR_SELECT", MachineStatus.CONTINUE, "tower_retry_once")
            if self._active_tower:
                self.stuck_towers.add(self._active_tower)
            return StateStepResult("TOWER_HUB", MachineStatus.CONTINUE, f"tower_stuck:{self._active_tower}")

        return StateStepResult("TOWER_DONE", MachineStatus.COMPLETED, "tower_done")

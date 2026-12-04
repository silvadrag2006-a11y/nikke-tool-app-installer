"""Rookie Arena & Special Arena (BO3) State Machine with strict Gem Guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class ArenaOpponent:
    """Parsed opponent card in Rookie or Special Arena."""

    index: int
    team_cps: tuple[int, ...]  # 1 element for Rookie, 3 elements for Special Arena BO3
    click_xy: tuple[int, int]

    @property
    def total_cp(self) -> int:
        return sum(self.team_cps)


def count_bo3_favorable_matchups(my_teams_cp: tuple[int, ...], opp_teams_cp: tuple[int, ...]) -> int:
    """Count how many individual rounds our teams out-CP the opponent's corresponding teams."""
    return sum(1 for mine, theirs in zip(my_teams_cp, opp_teams_cp) if mine >= theirs)


def pick_best_opponent(
    my_teams_cp: tuple[int, ...],
    opponents: list[ArenaOpponent],
    is_special_arena: bool = False,
) -> tuple[ArenaOpponent | None, bool]:
    """
    Pick the safest opponent.
    Returns (best_opponent, is_favorable). In Special Arena, checks BO3 (>=2/3 wins).
    """
    if not opponents:
        return None, False

    if is_special_arena and len(my_teams_cp) == 3:
        ranked = sorted(
            opponents,
            key=lambda o: (
                count_bo3_favorable_matchups(my_teams_cp, o.team_cps),
                -o.total_cp,
            ),
            reverse=True,
        )
        best = ranked[0]
        favorable = count_bo3_favorable_matchups(my_teams_cp, best.team_cps) >= 2
        return best, favorable

    best = min(opponents, key=lambda o: o.total_cp)
    return best, best.total_cp <= sum(my_teams_cp)


@dataclass(frozen=True)
class ArenaSnapshot:
    """Parsed Arena screen state."""

    free_attempts_remaining: int
    battle_btn_costs_gem: bool
    refresh_is_free: bool
    accumulated_claim_available: bool = False
    rank_changed_popup: bool = False
    in_battle: bool = False
    battle_finished: bool = False
    my_teams_cp: tuple[int, ...] = (100_000,)
    opponents: tuple[ArenaOpponent, ...] = ()
    claim_xy: tuple[int, int] = (240, 580)
    refresh_xy: tuple[int, int] = (1080, 180)
    confirm_battle_xy: tuple[int, int] = (960, 620)
    rank_changed_ok_xy: tuple[int, int] = (640, 500)


class ArenaFSM(BaseStateMachine):
    """Automates Rookie & Special Arena while strictly blocking Gem attempts/refreshes."""

    mode_name = "arena"

    def __init__(
        self,
        ctx: BotContext,
        screen_reader: Callable[[np.ndarray], ArenaSnapshot],
        is_special_arena: bool = False,
    ) -> None:
        super().__init__(ctx, initial_state="ARENA_HUB")
        self.screen_reader = screen_reader
        self.is_special_arena = is_special_arena
        self._refreshed_this_round = False

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)
        block_gems = bool(self.ctx.settings.get("safety", {}).get("block_gem_spending", True))

        if snap.rank_changed_popup:
            self.ctx.input_ctrl.click(
                *snap.rank_changed_ok_xy,
                target="arena_rank_changed_ok",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("OPPONENT_LIST", MachineStatus.CONTINUE, "dismiss_rank_changed")

        if state == "ARENA_HUB":
            if self.is_special_arena and snap.accumulated_claim_available:
                self.ctx.input_ctrl.click(
                    *snap.claim_xy,
                    target="special_arena_claim",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            return StateStepResult("OPPONENT_LIST", MachineStatus.CONTINUE, "enter_opponent_list")

        if state == "OPPONENT_LIST":
            if snap.free_attempts_remaining <= 0 or (snap.battle_btn_costs_gem and block_gems):
                return StateStepResult("ARENA_DONE", MachineStatus.COMPLETED, "arena_free_exhausted")

            best, favorable = pick_best_opponent(
                snap.my_teams_cp, list(snap.opponents), is_special_arena=self.is_special_arena
            )
            if not favorable and snap.refresh_is_free and not self._refreshed_this_round:
                self._refreshed_this_round = True
                self.ctx.input_ctrl.click(
                    *snap.refresh_xy,
                    target="arena_free_refresh",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("OPPONENT_LIST", MachineStatus.CONTINUE, "free_refresh")

            if best is None:
                return StateStepResult("ARENA_DONE", MachineStatus.DEFERRED, "no_opponents")

            self._refreshed_this_round = False
            self.ctx.input_ctrl.click(
                *best.click_xy,
                target=f"arena_pick_opp_{best.index}",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            self.ctx.input_ctrl.click(
                *snap.confirm_battle_xy,
                target="arena_start_battle",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("ARENA_BATTLE", MachineStatus.CONTINUE, f"start_arena:{best.index}")

        if state == "ARENA_BATTLE":
            if not snap.battle_finished:
                return StateStepResult("ARENA_BATTLE", MachineStatus.CONTINUE, "wait_arena_battle")
            return StateStepResult("ARENA_RESULT", MachineStatus.CONTINUE, "arena_battle_finished")

        if state == "ARENA_RESULT":
            if snap.free_attempts_remaining <= 0 or (snap.battle_btn_costs_gem and block_gems):
                return StateStepResult("ARENA_DONE", MachineStatus.COMPLETED, "arena_complete")
            return StateStepResult("OPPONENT_LIST", MachineStatus.CONTINUE, "next_arena_attempt")

        return StateStepResult("ARENA_DONE", MachineStatus.COMPLETED, "arena_done")

"""Unit tests for Phase 5 combat & daily-limit modes: Arena, Interception, Tribe Tower, Sim Room."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager
from core.input.controller import InputController
from core.input.hotkeys import HotkeyEngine
from core.modes.arena import ArenaFSM, ArenaOpponent, ArenaSnapshot, pick_best_opponent
from core.modes.interception import InterceptionFSM, InterceptionSnapshot
from core.modes.simulation_room import BuffCard, BuffScorer, SimNode, SimRoomSnapshot, SimulationRoomFSM
from core.modes.tribe_tower import TowerSnapshot, TribeTowerFSM
from core.state_machine.base import BotContext, MachineStatus
from core.state_machine.popup_interceptor import PopupInterceptor
from core.watchdog.incident_logger import IncidentLogger
from core.watchdog.watchdog import Watchdog


def _make_ctx(tmp_path: Path) -> BotContext:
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
        interceptor=PopupInterceptor(block_gem_spending=True),
        watchdog=Watchdog(default_state_timeout_sec=30.0),
        incident_logger=IncidentLogger(tmp_path / "incidents"),
    )


def test_special_arena_bo3_and_gem_guard(tmp_path: Path) -> None:
    my_cp = (100_000, 100_000, 100_000)
    # Opponent 0: stacked 1 team (total 310k, but loses T2 & T3 -> we win 2/3!)
    opp_stacked = ArenaOpponent(0, (250_000, 30_000, 30_000), (640, 250))
    # Opponent 1: balanced 110k each (total 330k -> we lose 3/3)
    opp_balanced = ArenaOpponent(1, (110_000, 110_000, 110_000), (640, 380))

    best, favorable = pick_best_opponent(my_cp, [opp_balanced, opp_stacked], is_special_arena=True)
    assert best is not None and best.index == 0
    assert favorable is True

    # Gem guard stops immediately when battle_btn_costs_gem=True
    ctx = _make_ctx(tmp_path)
    snaps = iter(
        [
            ArenaSnapshot(free_attempts_remaining=0, battle_btn_costs_gem=True, refresh_is_free=False),
            ArenaSnapshot(free_attempts_remaining=0, battle_btn_costs_gem=True, refresh_is_free=False),
        ]
    )
    fsm = ArenaFSM(ctx, screen_reader=lambda _f: next(snaps), is_special_arena=True)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert fsm.step(frame).next_state == "OPPONENT_LIST"
    res = fsm.step(frame)
    assert res.status == MachineStatus.COMPLETED
    assert res.action_signature == "arena_free_exhausted"


def test_interception_quick_battle_and_early_exit(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    snaps = iter(
        [
            InterceptionSnapshot(attempts_remaining=3),  # MODE_SELECT
            InterceptionSnapshot(attempts_remaining=3, quick_battle_available=True),  # BATTLE_PREP -> QUICK_BATTLE
            InterceptionSnapshot(attempts_remaining=0),  # REWARD_SUMMARY -> DONE
        ]
    )
    fsm = InterceptionFSM(ctx, screen_reader=lambda _f: next(snaps), prefer_quick_battle=True)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert fsm.step(frame).next_state == "BATTLE_PREP"
    assert fsm.step(frame).action_signature == "quick_battle"
    assert fsm.step(frame).status == MachineStatus.COMPLETED

    # Early exit at target stage in Anomaly Interception
    snaps2 = iter(
        [
            InterceptionSnapshot(attempts_remaining=1),
            InterceptionSnapshot(attempts_remaining=1, quick_battle_available=False),
            InterceptionSnapshot(attempts_remaining=1, in_combat=True, current_stage=6),
            InterceptionSnapshot(attempts_remaining=0),
        ]
    )
    fsm2 = InterceptionFSM(ctx, screen_reader=lambda _f: next(snaps2), early_exit_stage=6)
    assert fsm2.step(frame).next_state == "BATTLE_PREP"
    assert fsm2.step(frame).next_state == "BOSS_COMBAT"
    assert fsm2.step(frame).action_signature == "early_exit_target_stage"
    assert fsm2.step(frame).status == MachineStatus.COMPLETED


def test_tribe_tower_missing_burst_and_shared_pool(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    snaps = iter(
        [
            TowerSnapshot(shared_attempts_remaining=3, available_towers=("main", "elysion")),
            TowerSnapshot(shared_attempts_remaining=3, available_towers=("main", "elysion"), missing_burst_role=True),
            TowerSnapshot(shared_attempts_remaining=0, available_towers=("main", "elysion")),
        ]
    )
    fsm = TribeTowerFSM(ctx, screen_reader=lambda _f: next(snaps))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert fsm.step(frame).next_state == "FLOOR_SELECT"
    r2 = fsm.step(frame)
    assert r2.action_signature == "missing_burst:main"
    assert "main" in fsm.stuck_towers
    assert fsm.step(frame).status == MachineStatus.COMPLETED


def test_simulation_room_buff_scorer_and_8_of_8_replace(tmp_path: Path) -> None:
    scorer = BuffScorer.from_file(ROOT_DIR / "data" / "sim_buff_priority.json")
    sr_atk = BuffCard(0, "SR", "Increase ATK by 18%")
    ssr_def = BuffCard(1, "SSR", "Increase Max HP and DEF by 20%")

    # SR Attack (25 + 35 = 60) beats SSR Defense (40 + 15 = 55)
    assert scorer.score_buff(sr_atk, []) > scorer.score_buff(ssr_def, [])

    # Full 8/8 inventory: replace worst R defense card with SSR Attack
    owned = [BuffCard(i, "R", "Increase Max HP and DEF") for i in range(8)]
    ssr_atk = BuffCard(0, "SSR", "Increase ATK by 30%")
    action, idx = scorer.choose_buff_action([ssr_atk], owned)
    assert action == "REPLACE"
    assert idx == 0

    # Cure node prioritized when squad HP < 65%
    chosen = SimulationRoomFSM.choose_node(
        [SimNode(0, "normal"), SimNode(1, "cure")],
        squad_hp_percent=50.0,
        missing_burst_unit=False,
    )
    assert chosen is not None and chosen.node_type == "cure"

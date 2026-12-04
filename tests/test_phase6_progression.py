"""Unit tests for Phase 6 progression & scavenging modes: Campaign, Event Farm, Map Scavenger."""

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
from core.modes.campaign import CampaignFSM, CampaignSnapshot
from core.modes.event_farm import EventFarmFSM, EventSnapshot
from core.modes.map_scavenger import GridCameraSweep, MapScavengerFSM, MapScavengerSnapshot, build_serpentine_grid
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


def test_campaign_hotkey_chain_dialogue_skip_and_cp_block(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    snaps = iter(
        [
            CampaignSnapshot(phase="MAP_IDLE"),
            CampaignSnapshot(phase="STAGE_PREVIEW", squad_cp=100_000, recommended_cp=110_000),
            CampaignSnapshot(phase="IN_COMBAT", story_dialogue_visible=True),
            CampaignSnapshot(phase="POST_BATTLE"),
            CampaignSnapshot(phase="POST_BATTLE", victory=True),
            # Next stage has huge CP deficit -> BLOCKED_PROGRESSION
            CampaignSnapshot(phase="STAGE_PREVIEW", squad_cp=100_000, recommended_cp=150_000),
        ]
    )
    fsm = CampaignFSM(ctx, screen_reader=lambda _f: next(snaps), max_cp_deficit_ratio=0.15, use_hotkey_chain=True)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    assert fsm.step(frame).next_state == "STAGE_PREVIEW"
    assert fsm.step(frame).next_state == "IN_COMBAT"
    assert fsm.step(frame).action_signature == "skip_story_dialogue"
    assert fsm.step(frame).next_state == "POST_BATTLE"
    r5 = fsm.step(frame)
    assert r5.action_signature == "chain_next_stage"
    assert ctx.input_ctrl.history[-1].key == "t"

    r6 = fsm.step(frame)
    assert r6.status == MachineStatus.BLOCKED_PROGRESSION


def test_event_farm_blocks_gem_ticket_popup(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    snaps = iter(
        [
            EventSnapshot(tickets_remaining=0, buy_ticket_gem_popup=True),
        ]
    )
    fsm = EventFarmFSM(ctx, screen_reader=lambda _f: next(snaps))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = fsm.step(frame)
    assert res.status == MachineStatus.COMPLETED
    assert res.action_signature == "cancel_gem_ticket_popup"


def test_map_scavenger_serpentine_grid_and_obstacle_resolve(tmp_path: Path) -> None:
    grid = build_serpentine_grid(2, 3)
    assert grid == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)]

    sweep = GridCameraSweep(rows=2, cols=2)
    vec = sweep.next_drag_vector()
    # Moving right (0,0)->(0,1) drags mouse left
    assert vec is not None and vec[2] < vec[0]

    ctx = _make_ctx(tmp_path)
    snaps = iter(
        [
            MapScavengerSnapshot(collected_count=4, total_count=15),  # COUNTER_CHECK
            MapScavengerSnapshot(collected_count=4, total_count=15, relic_candidates=((700, 350),)),  # GRID_SCAN
            MapScavengerSnapshot(collected_count=4, total_count=15, blocking_obstacle_xy=(660, 350)),  # MOVE -> OBSTACLE
            MapScavengerSnapshot(collected_count=4, total_count=15, blocking_obstacle_xy=(660, 350)),  # OBSTACLE_RESOLVE
            MapScavengerSnapshot(collected_count=5, total_count=15, relic_candidates=((700, 350),)),  # GRID_SCAN
            MapScavengerSnapshot(collected_count=15, total_count=15, claim_popup_visible=True),  # MOVE -> CLAIM_POPUP
            MapScavengerSnapshot(collected_count=15, total_count=15),  # CLAIM_POPUP_CLEAR -> COUNTER_CHECK
            MapScavengerSnapshot(collected_count=15, total_count=15),  # COUNTER_CHECK -> COMPLETE
        ]
    )
    fsm = MapScavengerFSM(ctx, screen_reader=lambda _f: next(snaps))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    assert fsm.step(frame).next_state == "GRID_SCAN_AND_DETECT"
    assert fsm.step(frame).next_state == "MOVE_TO_TARGET"
    assert fsm.step(frame).next_state == "OBSTACLE_RESOLVE"
    assert fsm.step(frame).action_signature == "attack_blocking_mob"
    assert fsm.step(frame).next_state == "MOVE_TO_TARGET"
    assert fsm.step(frame).next_state == "CLAIM_POPUP_CLEAR"
    assert fsm.step(frame).next_state == "COUNTER_CHECK"
    assert fsm.step(frame).status == MachineStatus.COMPLETED

"""Unit tests for Phase 4 daily modules: Outpost/Dispatch, Shop/Claims, Advise."""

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
from core.modes.advise import AdviseFSM, AdviseMatcher, AdviseScreenSnapshot
from core.modes.outpost import DispatchTaskCandidate, OutpostFSM, rank_dispatch_candidates
from core.modes.shop_claims import ClaimsFSM, ShopFSM, ShopItemCard, is_shop_item_allowed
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


def test_outpost_dispatch_priority_and_gem_guard(tmp_path: Path) -> None:
    tasks = [
        DispatchTaskCandidate(0, "credit", (300, 300)),
        DispatchTaskCandidate(1, "gem", (300, 360)),
        DispatchTaskCandidate(2, "core_dust", (300, 420)),
        DispatchTaskCandidate(3, "recruit_voucher", (300, 480), is_locked=True),
    ]
    ranked = rank_dispatch_candidates(tasks)
    assert [t.reward_type for t in ranked] == ["gem", "core_dust", "credit"]

    ctx = _make_ctx(tmp_path)
    # Simulate Wipe Out showing "Gem" cost -> must skip Wipe Out!
    fsm = OutpostFSM(
        ctx,
        wipe_out_free_only=True,
        dispatch_enabled=False,
        ocr_reader=lambda _img: "Use 50 Gem?",
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    r1 = fsm.step(frame)
    assert r1.status == MachineStatus.COMPLETED
    assert r1.action_signature == "skip_wipe_out_gem"


def test_shop_gem_guard_and_claims(tmp_path: Path) -> None:
    free_item = ShopItemCard("daily_free", "free", 0, False, (200, 300))
    gem_item = ShopItemCard("t9_box", "gem", 1500, False, (400, 300))
    credit_item = ShopItemCard("core_dust_pack", "credit", 50_000, False, (600, 300))

    assert is_shop_item_allowed(free_item, block_gem_spending=True)[0] is True
    assert is_shop_item_allowed(gem_item, block_gem_spending=True)[0] is False
    assert (
        is_shop_item_allowed(
            credit_item,
            credit_allowlist={"core_dust_pack"},
            current_credits=200_000,
            min_credit_reserve=100_000,
        )[0]
        is True
    )

    ctx = _make_ctx(tmp_path)
    # Scanner yields gem_item and free_item; only free_item should be opened & bought
    shop_fsm = ShopFSM(
        ctx,
        item_scanner=lambda _f: [gem_item, free_item],
        modal_currency_reader=lambda _f: "free",
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    s1 = shop_fsm.step(frame)
    assert s1.action_signature == "open_item:daily_free"
    s2 = shop_fsm.step(frame)
    assert s2.action_signature == "confirm_purchase"
    s3 = shop_fsm.step(frame)
    assert s3.status == MachineStatus.COMPLETED

    claims_fsm = ClaimsFSM(ctx)
    assert claims_fsm.step(frame).status == MachineStatus.CONTINUE
    assert claims_fsm.step(frame).status == MachineStatus.COMPLETED


def test_advise_fuzzy_matching_variants_and_db_miss(tmp_path: Path) -> None:
    matcher = AdviseMatcher.from_file(ROOT_DIR / "data" / "advise_answers.json", fuzzy_min=70.0)

    # Exact/fuzzy match on Rapi
    m1 = matcher.choose_option(
        "Rapi",
        "Commander, what do you think is the most important quality for a squad leader",
        "Always charge headfirst",
        "Calm judgment in a crisis",
    )
    assert m1.matched is True
    assert m1.selected_option_index == 1
    assert m1.expected_points == 120

    # Variant distinction: Anis: Sparkling Summer vs base Anis
    m2 = matcher.choose_option(
        "Anis: Sparkling Summer",
        "The beach sun is blinding! What should we do first?",
        "Apply sunscreen and grab a cold drink",
        "Go sleep in the sand",
    )
    assert m2.matched is True
    assert m2.nikke_id == "anis_sparkling_summer"
    assert m2.selected_option_index == 0

    # Unknown Nikke fallback -> option 0 (+60) and logs ADVISE_DB_MISS
    ctx = _make_ctx(tmp_path)
    ready_snap = AdviseScreenSnapshot(
        attempts_remaining=1,
        options_visible=True,
        nikke_name="Brand New Nikke",
        question_text="What is your favorite food?",
        option_a_text="Ramen",
        option_b_text="Burger",
    )
    snap_seq = iter(
        [
            AdviseScreenSnapshot(attempts_remaining=1, options_visible=False),
            AdviseScreenSnapshot(attempts_remaining=1, options_visible=False),  # Wait typewriter
            ready_snap,  # ADVISE_DIALOGUE -> ANSWER_SELECT
            ready_snap,  # ANSWER_SELECT -> NEXT_CHECK
            AdviseScreenSnapshot(attempts_remaining=0, options_visible=False),
        ]
    )
    fsm = AdviseFSM(ctx, matcher, screen_reader=lambda _f: next(snap_seq))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert fsm.step(frame).next_state == "ADVISE_DIALOGUE"
    assert fsm.step(frame).action_signature == "wait_typewriter"
    assert fsm.step(frame).action_signature == "dialogue_ready"
    assert fsm.step(frame).action_signature == "select_option:0"
    assert fsm.step(frame).status == MachineStatus.COMPLETED
    assert any("advise_db_miss" in p.name for p in (tmp_path / "incidents").iterdir())

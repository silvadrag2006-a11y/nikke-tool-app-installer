from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from core.autonomous.auto_player import (
    AutoPlayConfig,
    Reverse1999AutoPlayer,
    classify_screen_and_decide,
)
from core.autonomous.safety_guard import SafetyGuard
from core.ocr.ocr_engine import OcrEngine


def test_ocr_engine_read_boxes_and_read_text_v3_and_legacy() -> None:
    eng = OcrEngine()

    # RapidOCR v3+ dataclass-like output
    eng._engine = lambda _img: SimpleNamespace(
        boxes=[[[10, 20], [110, 20], [110, 50], [10, 50]], [[200, 300], [320, 300], [320, 340], [200, 340]]],
        txts=["Victory", "Replay"],
        scores=[0.98, 0.92],
    )
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = eng.read_boxes(img)
    assert len(boxes) == 2
    assert boxes[0] == ((10, 20, 110, 50), "Victory", 0.98)
    res = eng.read_text(img)
    assert res.text == "Victory\nReplay"
    assert abs(res.confidence - 0.95) < 1e-6

    # Legacy tuple output
    eng._engine = lambda _img: ([[[[5, 5], [55, 5], [55, 25], [5, 25]], "Auto", 0.90]], 0.01)
    boxes_leg = eng.read_boxes(img)
    assert boxes_leg == [((5, 5, 55, 25), "Auto", 0.90)]


def test_classify_screen_currency_guard_and_defeat() -> None:
    cfg = AutoPlayConfig(max_runs=5, stop_on_currency_guard=True, stop_on_defeat=True)
    guard = SafetyGuard({"forbidden_keywords": ["clear drop", "unilog"]})

    d_guard = classify_screen_and_decide(
        [((400, 300, 700, 340), "Use 60 Clear Drop to replenish?", 0.95)],
        cfg,
        runs_done=0,
        safety_guard=guard,
    )
    assert d_guard.screen_state == "clear_drop_guard"
    assert d_guard.action == "halt"

    d_defeat = classify_screen_and_decide(
        [((500, 200, 780, 260), "DEFEAT", 0.99)],
        cfg,
        runs_done=1,
        safety_guard=guard,
    )
    assert d_defeat.screen_state == "defeat"
    assert d_defeat.action == "halt"


def test_classify_screen_victory_replay_and_max_runs() -> None:
    cfg = AutoPlayConfig(max_runs=3, auto_replay=True)
    boxes = [
        ((520, 120, 760, 180), "VICTORY", 0.98),
        ((960, 610, 1140, 660), "Replay", 0.96),
    ]
    d1 = classify_screen_and_decide(boxes, cfg, runs_done=1)
    assert d1.screen_state == "victory"
    assert d1.action == "click"
    assert d1.label == "Replay"
    assert d1.target_xy == (1050, 635)

    d_done = classify_screen_and_decide(boxes, cfg, runs_done=3)
    assert d_done.screen_state == "victory"
    assert d_done.action == "done"


def test_classify_screen_stage_prep_and_combat() -> None:
    cfg = AutoPlayConfig(mode="smart_battle", max_runs=5)

    d_prep = classify_screen_and_decide(
        [
            ((100, 80, 350, 120), "Episode 1-1 Cost 18", 0.95),
            ((980, 600, 1160, 660), "Start", 0.97),
        ],
        cfg,
        runs_done=0,
    )
    assert d_prep.screen_state == "stage_prep"
    assert d_prep.action == "click"
    assert d_prep.target_xy == (1070, 630)

    # Top-right Auto button in combat
    d_auto = classify_screen_and_decide(
        [
            ((50, 40, 180, 80), "Round 1/3", 0.95),
            ((1120, 40, 1220, 90), "Auto", 0.96),
        ],
        cfg,
        runs_done=0,
    )
    assert d_auto.screen_state == "combat"
    assert d_auto.action == "click"
    assert d_auto.label == "Auto"

    # Fallback to CardBattleAI slot when Auto HUD is absent
    d_card = classify_screen_and_decide(
        [((50, 40, 180, 80), "Round 2/3 AP 3", 0.95)],
        cfg,
        runs_done=0,
    )
    assert d_card.screen_state == "combat"
    assert d_card.action == "click"
    assert d_card.label.startswith("CardSlot-")


def test_auto_player_lifecycle_without_window(tmp_path) -> None:
    logs: list[tuple[str, str]] = []
    statuses: list[str] = []
    ap = Reverse1999AutoPlayer(
        game_dir=tmp_path,
        hwnd_provider=lambda: None,
        on_log=lambda lvl, msg: logs.append((lvl, msg)),
        on_status=lambda st: statuses.append(st["status"]),
    )
    ap.start(AutoPlayConfig(interval_sec=0.05, dry_run=True))
    assert ap.is_running is True
    ap.toggle_pause()
    assert ap.is_paused is True
    ap.toggle_pause()
    assert ap.is_paused is False
    ap.stop(emergency=True)
    assert ap.is_running is False
    assert statuses[-1] == "SAFE_HALTED"
    assert any("EMERGENCY STOP" in msg for _, msg in logs)


def test_card_vision_auto_active_hp_and_merge_detection() -> None:
    from core.autonomous.card_vision import (
        HAND_X_START,
        HAND_Y1,
        HAND_Y2,
        SLOT_WIDTH,
        detect_hand_cards,
        estimate_team_hp_ratio,
        is_auto_active,
        slot_center_xy,
    )

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    auto_bbox = (1140, 45, 1210, 75)

    # Gray Auto button -> inactive
    frame[45:75, 1140:1210] = (140, 140, 140)
    assert is_auto_active(frame, auto_bbox) is False

    # Warm gold Auto button (BGR: B=30, G=180, R=240) -> active
    frame[45:75, 1140:1210] = (30, 180, 240)
    assert is_auto_active(frame, auto_bbox) is True

    # Half green / half red HP bar in team region
    frame[70:85, 60:160] = (40, 210, 40)
    frame[70:85, 160:260] = (30, 30, 220)
    hp = estimate_team_hp_ratio(frame)
    assert 0.40 <= hp <= 0.60

    # Draw two identical 1-star cards in slots 0 and 1 (different pattern across halves so dHash is non-zero)
    for slot in (0, 1):
        x1 = HAND_X_START + slot * SLOT_WIDTH + 4
        x2 = HAND_X_START + (slot + 1) * SLOT_WIDTH - 4
        frame[HAND_Y1:HAND_Y2, x1:x2] = (50, 50, 190)
        frame[HAND_Y1 + 26 : HAND_Y1 + 65, x1 + 10 : x2 - 10] = (210, 210, 230)
        frame[HAND_Y1 + 65 : HAND_Y1 + 105, x1 + 10 : x2 - 10] = (30, 30, 80)

    cards = detect_hand_cards(frame)
    assert len(cards) == 2
    assert cards[0].character == cards[1].character

    # classify_screen_and_decide with Auto ON should wait instead of toggling Auto off
    cfg = AutoPlayConfig(mode="smart_battle")
    d_wait = classify_screen_and_decide(
        [((50, 40, 180, 80), "Round 1/3", 0.95), (auto_bbox, "Auto", 0.96)],
        cfg,
        runs_done=0,
        norm_bgr=frame,
    )
    assert d_wait.screen_state == "combat"
    assert d_wait.action == "wait"

    # Without Auto HUD and healthy team HP, smart_battle detects the identical pair and plans a drag-merge
    frame[70:85, 60:260] = (40, 210, 40)
    d_merge = classify_screen_and_decide(
        [((50, 40, 180, 80), "Round 1/3 AP 3", 0.95)],
        cfg,
        runs_done=0,
        norm_bgr=frame,
    )
    assert d_merge.screen_state == "combat"
    assert d_merge.action == "drag"
    assert d_merge.target_xy == slot_center_xy(0)
    assert d_merge.drag_to_xy == slot_center_xy(1)


def test_combat_target_selection_prompt() -> None:
    from core.autonomous.auto_player import ENEMY_TARGET_POINTS_1280, MODAL_ALLY_PORTRAITS_1280

    cfg = AutoPlayConfig(mode="smart_battle")
    boxes = [((480, 180, 800, 220), "Select a target", 0.95)]

    d_enemy = classify_screen_and_decide(boxes, cfg, runs_done=0, pending_target_side="enemy")
    assert d_enemy.screen_state == "combat_target"
    assert d_enemy.action == "click"
    assert d_enemy.target_xy == ENEMY_TARGET_POINTS_1280[0]

    d_ally = classify_screen_and_decide(
        [((420, 210, 860, 250), "Select a skill target", 0.97)],
        cfg,
        runs_done=0,
        pending_target_side="ally",
    )
    assert d_ally.screen_state == "combat_target"
    assert d_ally.action == "click"
    assert d_ally.target_xy == MODAL_ALLY_PORTRAITS_1280[0]


def test_bloodtithe_strategy_holds_ult_until_golden_burst() -> None:
    from core.autonomous.auto_player import sense_bloodtithe_state
    from core.autonomous.card_battle_ai import BloodtitheState, CardBattleAI, IncantationCard

    ai = CardBattleAI()
    hand = [
        IncantationCard(0, "Nautika", "ult", "ultimate", star_rank=3, afflatus="spirit", is_ultimate=True),
        IncantationCard(1, "Semmelweis", "s2", "buff", star_rank=1, afflatus="mineral"),
        IncantationCard(2, "Sentinel", "s1", "attack", star_rank=1, afflatus="mineral"),
        IncantationCard(3, "Rubuska", "s2", "heal", star_rank=1, afflatus="mineral"),
    ]

    # 1. Charge phase (24/64 Bloodtithe, healthy HP 80%): MUST hold Nautika's Ultimate and suppress Rubuska overheal
    charge_state = BloodtitheState(bloodtithe_points=24, max_bloodtithe=64, buff_ready=False, round_num=2)
    charge_actions = ai.plan_bloodtithe_turn(hand, action_points=3, team_hp_ratio=0.80, state=charge_state)
    chosen_slots = [a.slots[0] for a in charge_actions]
    assert 0 not in chosen_slots  # Nautika Ult held!
    assert 1 in chosen_slots      # Semmelweis buff played
    assert 2 in chosen_slots      # Sentinel attack played

    # 2. Golden Burst Window (60/64 Bloodtithe): buff first, then Nautika Ultimate!
    burst_state = BloodtitheState(bloodtithe_points=60, max_bloodtithe=64, buff_ready=False, round_num=4)
    burst_actions = ai.plan_bloodtithe_turn(hand, action_points=3, team_hp_ratio=0.65, state=burst_state)
    assert burst_actions[0].slots == (1,)  # Buff first
    assert burst_actions[1].slots == (0,)  # Nautika Ult second
    assert "GOLDEN BURST" in burst_actions[1].reason

    # 3. Critical HP (< 45%): Rubuska heal comes first!
    low_hp_actions = ai.plan_bloodtithe_turn(hand, action_points=2, team_hp_ratio=0.35, state=charge_state)
    assert low_hp_actions[0].slots == (3,)
    assert "Shadow Guards" in low_hp_actions[0].reason

    # 4. OCR sensing for Bloodtithe gauge and round
    sensed = sense_bloodtithe_state(
        [((50, 40, 180, 80), "Round 3/5", 0.95), ((600, 500, 720, 540), "Bloodtithe 58/64", 0.94)],
        BloodtitheState(),
    )
    assert sensed.round_num == 3
    assert sensed.bloodtithe_points == 58
    assert sensed.max_bloodtithe == 64


def test_skill_rotation_solver_same_turn_charge_to_burst_and_rng_merge() -> None:
    from core.autonomous.card_battle_ai import BloodtitheState, IncantationCard
    from core.autonomous.skill_rotation import solve_bloodtithe_rotation

    # Case A: 44/64 Bloodtithe -> Semmelweis S2 (+12 => 56/64 + Buff) unlocks Nautika Ult in the SAME turn!
    hand_a = [
        IncantationCard(0, "Nautika", "ult", "ultimate", star_rank=3, afflatus="spirit", is_ultimate=True),
        IncantationCard(1, "Semmelweis", "s2", "buff", star_rank=1, afflatus="mineral"),
        IncantationCard(2, "Sentinel", "s1", "attack", star_rank=1, afflatus="mineral"),
    ]
    st_a = BloodtitheState(bloodtithe_points=44, max_bloodtithe=64, buff_ready=False, round_num=3)
    plan_a = solve_bloodtithe_rotation(hand_a, action_points=3, team_hp_ratio=0.75, state=st_a)
    # Both Semmelweis S2 (+12) and Sentinel S1 (+6) charge 44 -> 62/64 + Buff BEFORE Nautika Ult fires!
    assert {plan_a[0].slots[0], plan_a[1].slots[0]} == {1, 2}
    assert plan_a[2].slots == (0,)   # Nautika Ult fires at peak 62/64!
    assert "GOLDEN BURST" in plan_a[2].reason

    # Case B: Low Bloodtithe (12/64) with duplicate 1-star Nautika cards -> holds Ult & merges 1★+1★ for Moxie
    hand_b = [
        IncantationCard(0, "Nautika", "ult", "ultimate", star_rank=3, afflatus="spirit", is_ultimate=True),
        IncantationCard(1, "Nautika", "s1", "attack", star_rank=1, afflatus="spirit"),
        IncantationCard(2, "Nautika", "s1", "attack", star_rank=1, afflatus="spirit"),
        IncantationCard(3, "Rubuska", "s2", "heal", star_rank=1, afflatus="mineral"),
    ]
    st_b = BloodtitheState(bloodtithe_points=12, max_bloodtithe=64, buff_ready=False, round_num=1)
    plan_b = solve_bloodtithe_rotation(hand_b, action_points=2, team_hp_ratio=0.85, state=st_b)
    assert all(a.slots != (0,) for a in plan_b)  # Carry Ult strictly held
    assert any(a.action_type == "merge_cards" and a.slots == (1, 2) for a in plan_b)


def test_combat_choice_modal_prydwen_store_and_video_training(monkeypatch, tmp_path) -> None:
    import json as _json
    from core.autonomous.prydwen_sync import PrydwenKnowledgeStore, parse_prydwen_characters_page_data
    from core.autonomous.video_dataset import analyze_youtube_url_with_gemini, train_policy_from_dataset

    # 1. Versatile / Choice modal handling
    cfg = AutoPlayConfig(mode="bloodtithe")
    d_choice = classify_screen_and_decide(
        [((420, 200, 860, 240), "Select an option", 0.96)],
        cfg,
        runs_done=0,
    )
    assert d_choice.screen_state == "combat_choice"
    assert d_choice.action == "click"

    # 2. Prydwen page-data parser & store
    fake_page_data = {
        "result": {
            "data": {
                "allContentfulCharacter": {
                    "nodes": [
                        {
                            "name": "Nautika",
                            "rarity": 6,
                            "afflatus": "Spirit",
                            "role": ["DPS", "Bloodtithe"],
                            "skill1": {"name": "HP Strike", "type": "Attack", "description": "Sacrifices HP for Spirit DMG."},
                        }
                    ]
                }
            }
        }
    }
    entries = parse_prydwen_characters_page_data(fake_page_data)
    assert len(entries) == 1
    store = PrydwenKnowledgeStore(tmp_path / "prydwen_skills.json")
    assert store.save_characters(entries) == 1
    assert "Sacrifices HP" in store.format_for_prompt("Nautika")

    # 3. YouTube Gemini analyzer (mocked) + ActionPolicyNN training
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setattr(
        "core.autonomous.video_dataset.urlopen_json_with_retry",
        lambda req, timeout_sec=90.0: {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": _json.dumps(
                                    [
                                        {
                                            "screen_state": "combat",
                                            "action": "click",
                                            "target_xy": [540, 620],
                                            "label": "Semmelweis-S2",
                                            "reason": "Buff before burst",
                                        }
                                    ]
                                )
                            }
                        ]
                    }
                }
            ]
        },
    )
    ds_path = tmp_path / "combat_dataset.jsonl"
    nn_path = tmp_path / "action_policy_nn.json"
    added = analyze_youtube_url_with_gemini("https://www.youtube.com/watch?v=dQw4w9WgXcQ", ds_path)
    assert added == 1
    trained, out_model = train_policy_from_dataset(ds_path, nn_path, epochs=2)
    assert trained == 2
    assert out_model.exists()


def test_gates_of_horn_and_ivory_adaptive() -> None:
    cfg_bt = AutoPlayConfig(mode="bloodtithe")
    # Even though text contains 'for 3 rounds', it must match Gates of Horn and Ivory modal -> click Adaptive!
    boxes = [
        ((300, 120, 620, 160), "Gates of Horn and Ivory", 0.96),
        ((200, 420, 720, 480), "Grants [Adversity I] to all allies for 3 rounds.", 0.94),
        ((380, 540, 540, 590), "Adaptive", 0.98),
    ]
    dec = classify_screen_and_decide(boxes, cfg_bt, runs_done=0)
    assert dec.screen_state == "combat_choice"
    assert dec.action == "click"
    assert dec.target_xy == (460, 565)


def test_manes_bulletin_combat_hud_recognized() -> None:
    cfg_bt = AutoPlayConfig(mode="bloodtithe")
    boxes = [
        ((150, 40, 260, 70), "Round: 1/20", 0.95),
        ((30, 80, 180, 110), "Battle Intel", 0.94),
        ((30, 130, 190, 160), "Enemy Actions", 0.93),
    ]
    dec = classify_screen_and_decide(boxes, cfg_bt, runs_done=0)
    assert dec.screen_state == "combat"
    assert dec.action == "click"


def test_success_screen_and_auto_capture_unique_screen(tmp_path) -> None:
    import numpy as np
    from core.autonomous.auto_player import auto_capture_unique_screen

    cfg = AutoPlayConfig(mode="bloodtithe", max_runs=5, auto_replay=True)
    dec = classify_screen_and_decide(
        [((520, 120, 760, 170), "Challenge Success", 0.96), ((560, 560, 720, 610), "Confirm", 0.95)],
        cfg,
        runs_done=0,
    )
    assert dec.screen_state == "success"
    assert dec.action == "click"

    rng = np.random.default_rng(9)
    frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    saved1 = auto_capture_unique_screen(frame, "success", dataset_root=tmp_path)
    assert saved1 is not None and saved1.exists()
    # Duplicate frame must be skipped
    assert auto_capture_unique_screen(frame.copy(), "success", dataset_root=tmp_path) is None


def test_battling_anim_waits_when_no_hand_cards_and_salient_probe() -> None:
    import cv2
    import numpy as np
    from core.autonomous.auto_player import _find_salient_interactive_point

    cfg = AutoPlayConfig(mode="bloodtithe")
    dark_anim = np.zeros((720, 1280, 3), dtype=np.uint8)
    dec = classify_screen_and_decide(
        [((150, 40, 260, 70), "Round: 2/20", 0.95)],
        cfg,
        runs_done=0,
        norm_bgr=dark_anim,
    )
    assert dec.screen_state == "battling_anim"
    assert dec.action == "wait"

    # Glowing purple QTE sigil around (965, 575)
    cv2.circle(dark_anim, (965, 575), 45, (230, 80, 210), -1)
    xy = _find_salient_interactive_point(dark_anim)
    assert xy is not None
    assert abs(xy[0] - 965) <= 10 and abs(xy[1] - 575) <= 10


def test_unique_skill_ocr_marks_ultimate_and_phasegate_blocks_anim() -> None:
    import numpy as np
    from core.autonomous.card_vision import detect_hand_cards_with_xy

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rng = np.random.default_rng(88)
    # Draw 1 card at x=420..495, y=560..685
    frame[560:685, 420:495] = rng.integers(30, 230, (125, 75, 3), dtype=np.uint8)
    boxes = [((425, 655, 490, 680), "UNIQUE SKILL", 0.96)]
    cards, _ = detect_hand_cards_with_xy(frame, ocr_boxes=boxes)
    assert len(cards) == 1
    assert cards[0].is_ultimate is True

    # Without Round / Battle Intel HUD, even 'moxie' alone must stay in battling_anim
    dec = classify_screen_and_decide([((20, 20, 100, 50), "moxie", 0.90)], AutoPlayConfig(mode="bloodtithe"), 0, norm_bgr=frame)
    assert dec.screen_state == "battling_anim"
    assert dec.action == "wait"

    from core.autonomous.auto_player import build_pre_action_thought
    from core.autonomous.card_battle_ai import BloodtitheState

    thought = build_pre_action_thought(
        dec,
        frame,
        boxes,
        bt_state=BloodtitheState(bloodtithe_points=32, max_bloodtithe=64),
    )
    assert "NHÌN THẤY:" in thought
    assert "PHÂN TÍCH:" in thought
    assert "KHUYẾN NGHỊ:" in thought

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
    from core.autonomous.auto_player import ALLY_TARGET_POINTS_1280, ENEMY_TARGET_POINTS_1280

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
    assert d_ally.target_xy == ALLY_TARGET_POINTS_1280[0]


def test_auto_player_adb_backend_mocked(monkeypatch, tmp_path) -> None:
    import time as _time

    clicks: list[tuple[int, int, str]] = []
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    class FakeAdb:
        def __init__(self, serial="", target_width=1280, target_height=720, dry_run=True):
            self.serial = serial

        def list_devices(self):
            return ["emulator-5554"]

        def grab_frame(self):
            return frame

        def click(self, x, y, target=""):
            clicks.append((x, y, target))

        def drag(self, x1, y1, x2, y2, target=""):
            clicks.append((x2, y2, target))

    class FakeOcr:
        def read_boxes(self, _img):
            return [((980, 600, 1160, 660), "Start", 0.96), ((100, 80, 350, 120), "Episode 1-1 Cost 18", 0.95)]

    monkeypatch.setattr("core.capture.adb_backend.AdbBackend", FakeAdb)
    monkeypatch.setattr("core.ocr.ocr_engine.OcrEngine", FakeOcr)

    ap = Reverse1999AutoPlayer(game_dir=tmp_path, hwnd_provider=lambda: None)
    ap.start(AutoPlayConfig(backend="adb", interval_sec=0.05, dry_run=False))
    deadline = _time.monotonic() + 2.0
    while _time.monotonic() < deadline and not clicks:
        _time.sleep(0.05)
    ap.stop(emergency=False)

    assert len(clicks) >= 1
    assert clicks[0] == (1070, 630, "Start")

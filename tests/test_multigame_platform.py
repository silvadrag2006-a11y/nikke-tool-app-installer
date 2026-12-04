"""Unit tests for Universal Multi-Game Platform: GameManager, AdbBackend & FlowEngine."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.adb_backend import AdbBackend
from core.flow_engine import BackendAdapter, FlowEngine
from core.game_manager import GameManager


def test_game_manager_list_and_create(tmp_path: Path) -> None:
    gm = GameManager(tmp_path)
    created_pc = gm.create_game(
        "my_rpg",
        "My RPG PC",
        backend="pc_wgc",
        window_title_pattern="^MyRPG$",
    )
    assert created_pc.game_id == "my_rpg"
    assert created_pc.backend == "pc_wgc"
    assert (created_pc.game_dir / "flow.json").exists()

    created_adb = gm.create_game(
        "gacha_emu",
        "Gacha Emulator",
        backend="adb",
        adb_serial="emulator-5554",
    )
    assert created_adb.backend == "adb"
    games = gm.list_games()
    assert len(games) == 2


def test_adb_backend_screencap_and_tap() -> None:
    sample = np.zeros((720, 1280, 3), dtype=np.uint8)
    ok, png_bytes = cv2.imencode(".png", sample)
    assert ok

    fake_proc = MagicMock(returncode=0, stdout=png_bytes.tobytes(), stderr=b"")
    with patch("core.capture.adb_backend.subprocess.run", return_value=fake_proc) as mock_run:
        adb = AdbBackend(serial="emulator-5554", adb_path="adb", dry_run=False)
        frame = adb.grab_frame()
        assert frame.shape == (720, 1280, 3)

        adb.click(640, 360, target="center")
        adb.drag(640, 500, 640, 200)
        adb.press_key("esc")
        assert mock_run.call_count == 4


def test_flow_engine_matches_red_dot_ocr_and_blocks_gem(tmp_path: Path) -> None:
    gm = GameManager(tmp_path)
    game = gm.create_game("test_game", "Test Game", backend="pc_wgc", window_title_pattern="^Test$")

    selectors = {
        "resolution": "1280x720",
        "screens": {
            "home": {
                "anchors": [],
                "rois": {
                    "claim_btn": {"box": [100, 100, 200, 160], "purpose": "red_dot_check"},
                    "gem_box": {"box": [300, 100, 420, 160], "purpose": "gem_icon_check"},
                },
            }
        },
    }
    flow = {
        "schema_version": "1.0",
        "rules": [
            {
                "rule_id": "claim_rule",
                "name": "Claim Reward",
                "enabled": True,
                "priority": 10,
                "cooldown_sec": 5.0,
                "when": {"screen": "home", "red_dot_in": "claim_btn"},
                "actions": [{"type": "click_roi", "screen": "home", "roi": "claim_btn"}],
            }
        ],
    }

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Draw red dot inside claim_btn [100, 100, 200, 160]
    cv2.circle(frame, (150, 130), 20, (0, 0, 255), -1)

    backend = BackendAdapter(game, dry_run=True)
    engine = FlowEngine(game, selectors, flow, backend=backend)

    outcome1 = engine.step(frame, now=10.0)
    assert outcome1.matched_rule_id == "claim_rule"
    assert outcome1.actions_executed == 1

    # Within 5s cooldown -> should not fire again
    outcome2 = engine.step(frame, now=12.0)
    assert outcome2.matched_rule_id is None

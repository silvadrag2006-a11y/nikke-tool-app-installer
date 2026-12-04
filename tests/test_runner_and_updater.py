"""Unit tests for LiveRunner (ScreenDetector, Navigation, FSM wiring) & Auto-Updater."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config_loader import ConfigManager
from core.runner import LiveRunner, ScreenDetector
from core.updater import is_newer_version, parse_release_payload, parse_version


def test_screen_detector_recognizes_calibrated_screens() -> None:
    cfg = ConfigManager(ROOT_DIR)
    selectors = cfg.load_selectors_roi()
    assets_root = ROOT_DIR / "assets" / "resolution_1280x720"
    detector = ScreenDetector(selectors, assets_root, threshold=0.85)

    checks = [
        (ROOT_DIR / "logs" / "lobby_1280x720.png", "lobby"),
        (ROOT_DIR / "logs" / "screens" / "outpost.png", "outpost"),
        (ROOT_DIR / "logs" / "screens" / "ark.png", "ark"),
        (ROOT_DIR / "logs" / "screens" / "advise_list.png", "advise_list"),
        (ROOT_DIR / "logs" / "screens" / "simulation_room_hub.png", "simulation_room_hub"),
        (ROOT_DIR / "logs" / "screens" / "interception_hub.png", "interception_hub"),
        (ROOT_DIR / "logs" / "screens" / "campaign_field.png", "campaign_field"),
    ]
    for img_path, expected_screen in checks:
        if not img_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        assert detector.detect_screen(frame) == expected_screen


def test_live_runner_navigation_dry_run() -> None:
    lobby_path = ROOT_DIR / "logs" / "lobby_1280x720.png"
    if not lobby_path.exists():
        return
    cfg = ConfigManager(ROOT_DIR)
    runner = LiveRunner(
        ROOT_DIR,
        cfg.load_settings(),
        cfg.load_selectors_roi(),
        cfg.load_hotkeys(),
        dry_run=True,
    )
    ctx = runner._make_context()
    frame = cv2.imread(str(lobby_path))
    # From lobby, navigating to 'outpost' clicks lobby_outpost button in dry-run
    assert runner.navigate_to_mode("outpost", frame, ctx) is False
    assert runner.input_ctrl.history[-1].target == "nav_lobby_outpost"


def test_updater_version_comparison_and_payload() -> None:
    assert parse_version("v1.2.10") == (1, 2, 10)
    assert is_newer_version("v1.0.1", "1.0.0") is True
    assert is_newer_version("1.0.0", "1.0.0") is False
    assert is_newer_version("0.9.9", "1.0.0") is False

    payload = {
        "tag_name": "v1.1.0",
        "body": "Bug fixes and new simulation room heuristics.",
        "assets": [
            {
                "name": "NIKKE-PC-Automation-Setup-1.1.0.exe",
                "browser_download_url": "https://example.com/NIKKE-PC-Automation-Setup-1.1.0.exe",
            }
        ],
    }
    info = parse_release_payload(payload, current_ver="1.0.0")
    assert info.available is True
    assert info.latest_version == "1.1.0"
    assert info.installer_url is not None

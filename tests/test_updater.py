"""Unit tests for Auto-Updater version comparison and release payload parsing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.updater import is_newer_version, parse_release_payload, parse_version


def test_updater_version_comparison_and_payload() -> None:
    assert parse_version("v1.2.10") == (1, 2, 10)
    assert is_newer_version("v1.0.1", "1.0.0") is True
    assert is_newer_version("1.0.0", "1.0.0") is False
    assert is_newer_version("0.9.9", "1.0.0") is False

    payload = {
        "tag_name": "v1.1.0",
        "body": "UI polish and multi-game flow improvements.",
        "assets": [
            {
                "name": "Game-Auto-Studio-Setup-1.1.0.exe",
                "browser_download_url": "https://example.com/Game-Auto-Studio-Setup-1.1.0.exe",
            }
        ],
    }
    info = parse_release_payload(payload, current_ver="1.0.0")
    assert info.available is True
    assert info.latest_version == "1.1.0"
    assert info.installer_url is not None

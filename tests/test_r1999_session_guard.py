"""Unit tests for SessionGuard stability & SafeHotkeyRegistry."""

from __future__ import annotations

from pathlib import Path

from core.autonomous import SafeHotkeyRegistry, SessionGuard, SessionGuardConfig


def test_session_guard_limits_ping_pong_and_freeze(tmp_path: Path):
    log_file = tmp_path / "session.jsonl"
    guard = SessionGuard(
        config=SessionGuardConfig(
            max_runtime_sec=60,
            max_vlm_calls=2,
            max_static_frames=3,
            ping_pong_repeat_limit=2,
        ),
        log_path=log_file,
    )

    assert guard.check_limits() is None
    guard.record_vlm_call(True)
    guard.record_vlm_call(True)
    assert "max_vlm_calls" in (guard.check_limits() or "")

    assert guard.record_action("lobby", "hs_01") is False
    assert guard.record_action("lobby", "hs_01") is True
    assert guard.is_blacklisted("lobby", "hs_01") is True

    assert guard.record_frame_diff(0.0) is False
    assert guard.record_frame_diff(0.0001) is False
    assert guard.record_frame_diff(0.0) is True

    guard.log_event({"event": "test"})
    assert log_file.exists() and '"event": "test"' in log_file.read_text(encoding="utf-8")


def test_safe_hotkey_registry_blocks_summon_key():
    root = Path(__file__).resolve().parent.parent
    reg = SafeHotkeyRegistry.from_file(
        root / "games" / "reverse_1999" / "knowledge" / "keybindings.json"
    )
    assert reg.get_safe_key("home_page", "enter_show") == "Enter"
    assert reg.get_safe_key("home_page", "mail") == "E"
    assert reg.get_safe_key("home_page", "tasks") == "Q"
    assert reg.get_safe_key("home_page", "crew") == "C"
    # Summon ('S') MUST always be blocked!
    assert reg.get_safe_key("home_page", "summon") is None

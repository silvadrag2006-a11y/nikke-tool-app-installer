"""Semantic Hotkey Engine mapping game actions to configurable PC keybinds."""

from __future__ import annotations

from typing import Any

from core.input.controller import InputActionRecord, InputController


class HotkeyEngine:
    """Translates semantic actions (e.g. ACTION_NEXT_STAGE) to configured PC keys."""

    def __init__(self, hotkeys_config: dict[str, Any], input_ctrl: InputController) -> None:
        self.actions: dict[str, str] = dict(hotkeys_config.get("actions", {}))
        self.global_hotkeys: dict[str, str] = dict(hotkeys_config.get("global_hotkeys", {}))
        self.input_ctrl = input_ctrl

    def get_key(self, action_name: str) -> str | None:
        """Return configured key for a semantic action, or None if unmapped."""
        return self.actions.get(action_name)

    def trigger(self, action_name: str, hwnd: int | None = None) -> InputActionRecord:
        """Execute a semantic hotkey action via InputController."""
        key = self.actions.get(action_name)
        if not key:
            raise KeyError(f"Unmapped semantic hotkey action: '{action_name}'")
        return self.input_ctrl.press_key(key=key, target=action_name, hwnd=hwnd)

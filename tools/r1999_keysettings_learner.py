"""Automated routine to scan ALL tabs & scroll ALL rows inside Reverse: 1999 Key Settings."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from core.autonomous.screen_prober import compute_frame_diff  # noqa: E402
from core.autonomous.vlm_providers import (  # noqa: E402
    GeminiVisionProvider,
    encode_frame_jpeg_base64,
    parse_json_object,
)
from core.capture.window_capture import (  # noqa: E402
    WindowCapturer,
    get_window_geometry,
    normalize_resolution,
)
from core.input.controller import ensure_foreground  # noqa: E402

FORBIDDEN_ACTION_WORDS = ("summon", "gacha", "shop", "bank", "purchase", "buy", "reset", "delete", "recharge", "top-up")
CAUTION_ACTION_WORDS = ("wilderness", "warehouse", "hide ui", "replay", "confirm", "use", "upgrade")


def _f8_pressed() -> bool:
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _classify_risk(action_name: str) -> str:
    low = action_name.lower()
    if any(w in low for w in FORBIDDEN_ACTION_WORDS):
        return "forbidden"
    if any(w in low for w in CAUTION_ACTION_WORDS):
        return "caution"
    return "safe"


def _extract_bindings_with_gemini(provider: GeminiVisionProvider, frame: np.ndarray) -> dict[str, Any]:
    import urllib.request

    b64 = encode_frame_jpeg_base64(frame, max_width=1024, jpeg_quality=80)
    prompt = (
        "Read this Reverse: 1999 'Settings -> Key Settings' screenshot.\n"
        "Return ONLY a valid JSON object (no markdown):\n"
        "{\n"
        '  "active_tab": "name of the currently highlighted orange top tab",\n'
        '  "visible_tabs": ["list", "of", "all", "visible", "top", "tabs"],\n'
        '  "bindings": {"Action Name": "KEY_LABEL"}\n'
        "}\n"
        "Only include rows whose action name and key label are clearly readable. "
        "Skip 'Key Prompt', 'ON/OFF', and 'Reset'."
    )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{provider.model}:generateContent?key={provider.api_key}"
    )
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=provider.timeout_sec) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    parts = raw.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(str(p.get("text", "")) for p in parts)
    return parse_json_object(text)


def _merge_bindings(kb_path: Path, tab_name: str, new_bindings: dict[str, str]) -> int:
    data = json.loads(kb_path.read_text(encoding="utf-8-sig")) if kb_path.exists() else {}
    bindings = data.setdefault("bindings", {})
    never_press = set(data.get("never_press_keys", []))
    tab_slug = _slug(tab_name) or "unknown_tab"
    tab_map = bindings.setdefault(tab_slug, {})
    added = 0

    for action, key in new_bindings.items():
        if not action or not key:
            continue
        act_slug = _slug(str(action))
        key_clean = str(key).strip()
        if not act_slug or not key_clean:
            continue
        risk = _classify_risk(str(action))
        if risk == "forbidden":
            never_press.add(key_clean)
        if act_slug not in tab_map:
            tab_map[act_slug] = {"key": key_clean, "risk_level": risk, "verified": True, "source": "key_settings_routine"}
            added += 1

    data["never_press_keys"] = sorted(never_press)
    tmp = kb_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, kb_path)
    return added


def main() -> int:
    parser = argparse.ArgumentParser(description="Learn ALL tabs & rows in Reverse: 1999 Key Settings")
    parser.add_argument("--game-id", default="reverse_1999")
    parser.add_argument("--model", default="3.5-flash-lite")
    parser.add_argument("--hwnd", type=int, default=0, help="Explicit embedded HWND if running inside Dashboard")
    parser.add_argument("--max-scrolls-per-tab", type=int, default=12)
    parser.add_argument("--max-tab-swipes", type=int, default=4)
    parser.add_argument("--settle-sec", type=float, default=0.8)
    args = parser.parse_args()

    game_dir = ROOT / "games" / args.game_id
    kb_path = game_dir / "knowledge" / "keybindings.json"
    meta = json.loads((game_dir / "game.json").read_text(encoding="utf-8-sig"))
    res = meta.get("target_resolution", {})
    tw, th = int(res.get("width", 1280)), int(res.get("height", 720))

    capturer = WindowCapturer(str(meta.get("window_title_pattern", r"^Reverse:\s+1999$")), tw, th)
    provider = GeminiVisionProvider(model=args.model)

    def _get_geom():
        if args.hwnd:
            return get_window_geometry(int(args.hwnd), title="embedded_game")
        return capturer.refresh_window()

    def _grab() -> np.ndarray:
        if not args.hwnd:
            return capturer.grab_frame()
        import mss

        geom = _get_geom()
        mon = {
            "left": int(geom.client_left),
            "top": int(geom.client_top),
            "width": max(1, int(geom.client_width)),
            "height": max(1, int(geom.client_height)),
        }
        _mss_cls = getattr(mss, "MSS", mss.mss)
        with _mss_cls() as sct:
            raw = np.array(sct.grab(mon))[:, :, :3].copy()
        return normalize_resolution(raw, tw, th)

    def _swipe_norm(start: list[float], end: list[float]) -> None:
        if _f8_pressed():
            raise KeyboardInterrupt("F8 EMERGENCY STOP")
        geom = _get_geom()
        ensure_foreground(geom.hwnd)
        sx1, sy1 = geom.client_left + int(round(start[0] * geom.client_width)), geom.client_top + int(round(start[1] * geom.client_height))
        sx2, sy2 = geom.client_left + int(round(end[0] * geom.client_width)), geom.client_top + int(round(end[1] * geom.client_height))
        user32 = ctypes.windll.user32
        user32.SetCursorPos(sx1, sy1)
        time.sleep(0.05)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        for i in range(1, 13):
            if _f8_pressed():
                user32.mouse_event(0x0004, 0, 0, 0, 0)
                raise KeyboardInterrupt("F8 EMERGENCY STOP")
            user32.SetCursorPos(int(sx1 + (sx2 - sx1) * (i / 12)), int(sy1 + (sy2 - sy1) * (i / 12)))
            time.sleep(0.015)
        user32.mouse_event(0x0004, 0, 0, 0, 0)

    def _click_norm(nx: float, ny: float) -> None:
        if _f8_pressed():
            raise KeyboardInterrupt("F8 EMERGENCY STOP")
        from core.input.controller import _send_input_click

        geom = _get_geom()
        ensure_foreground(geom.hwnd)
        _send_input_click(
            geom.client_left + int(round(nx * geom.client_width)),
            geom.client_top + int(round(ny * geom.client_height)),
        )

    print("TIP: Open 'Settings -> Key Settings' first. Press F8 anytime to STOP safely.")
    visited_tabs: set[str] = set()
    total_added = 0

    try:
        for tab_page in range(args.max_tab_swipes + 1):
            if _f8_pressed():
                break
            # Scan across visible tab slots in top bar [0.21..0.75, y=0.195]
            for tab_x in (0.30, 0.445, 0.59, 0.71):
                if _f8_pressed():
                    break
                _click_norm(tab_x, 0.195)
                time.sleep(args.settle_sec)
                frame = _grab()
                parsed = _extract_bindings_with_gemini(provider, frame)
                active_tab = str(parsed.get("active_tab", "")).strip()
                tab_slug = _slug(active_tab)
                if not tab_slug or tab_slug in visited_tabs:
                    continue
                visited_tabs.add(tab_slug)
                added = _merge_bindings(kb_path, active_tab, parsed.get("bindings", {}) or {})
                total_added += added
                print(f"[tab '{active_tab}'] initial rows added={added} (total_added={total_added})")

                # Scroll DOWN repeatedly inside this tab until bottom reached (2 stagnant diffs).
                stagnant = 0
                prev_frame = frame
                for s_idx in range(args.max_scrolls_per_tab):
                    if _f8_pressed():
                        break
                    _swipe_norm([0.48, 0.78], [0.48, 0.36])
                    time.sleep(args.settle_sec)
                    cur_frame = _grab()
                    diff = compute_frame_diff(prev_frame, cur_frame)
                    if diff < 0.015:
                        stagnant += 1
                        if stagnant >= 2:
                            print(f"  -> reached bottom of '{active_tab}' (diff={diff:.4f})")
                            break
                        continue
                    stagnant = 0
                    prev_frame = cur_frame
                    sub = _extract_bindings_with_gemini(provider, cur_frame)
                    sub_added = _merge_bindings(kb_path, active_tab, sub.get("bindings", {}) or {})
                    total_added += sub_added
                    print(f"  [scroll {s_idx + 1}] '{active_tab}' added={sub_added} (diff={diff:.4f})")

            # Swipe top tab bar horizontally to reveal any remaining tabs.
            if tab_page < args.max_tab_swipes:
                before_bar = _grab()[100:180, 250:960]
                _swipe_norm([0.70, 0.195], [0.26, 0.195])
                time.sleep(args.settle_sec)
                after_bar = _grab()[100:180, 250:960]
                if compute_frame_diff(before_bar, after_bar) < 0.015:
                    print("Reached end of Key Settings top tab bar.")
                    break
    except KeyboardInterrupt as exc:
        print(f"STOPPED: {exc}")

    print(f"DONE! Visited tabs={sorted(visited_tabs)}, new bindings saved={total_added} -> {kb_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

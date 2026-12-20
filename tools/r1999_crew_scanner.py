"""Fast, zero-waste Crew Roster Scanner for Reverse: 1999.

Unlike generic ExplorerBot (which probes swipes & creates a graph node per character),
this routine sweeps the uniform Crew grid once, deduplicates by character name, and
writes straight to games/reverse_1999/knowledge/roster.json for TeamAdvisor & R1999-P5.
"""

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
    urlopen_json_with_retry,
)
from core.capture.window_capture import (  # noqa: E402
    WindowCapturer,
    get_window_geometry,
    normalize_resolution,
)
from core.input.controller import ensure_foreground  # noqa: E402

IGNORE_OCR_LABELS = frozenset(
    {
        "crew",
        "sort",
        "filter",
        "sort and filter",
        "level",
        "rarity",
        "afflatus",
        "insight",
        "back",
        "all",
        "star",
        "mineral",
        "beast",
        "plant",
        "spirit",
        "intellect",
        "unknown",
        "draft",
        "dice",
        "layer",
        "wilderness",
        "zanj",
        "horus",
        "appledore",
    }
)


def _f8_pressed() -> bool:
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000)


def _norm_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


def _extract_grid_with_gemini(provider: GeminiVisionProvider, frame: np.ndarray) -> list[dict[str, Any]]:
    import urllib.request

    b64 = encode_frame_jpeg_base64(frame, max_width=1024, jpeg_quality=80)
    prompt = (
        "Read all visible character cards in this Reverse: 1999 'Crew' roster grid.\n"
        "Return ONLY a valid JSON object (no markdown):\n"
        "{\n"
        '  "characters": [\n'
        '    {"name": "Character Name", "afflatus": "star|mineral|beast|plant|spirit|intellect|unknown", '
        '"rarity": 6, "insight": 3, "level": 30}\n'
        "  ]\n"
        "}\n"
        "Skip UI chrome like Sort, Filter, Back, header text. "
        "If insight/level/afflatus is unreadable on a card, use 0/1/'unknown'."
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
    raw = urlopen_json_with_retry(req, timeout_sec=provider.timeout_sec)
    parts = raw.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(str(p.get("text", "")) for p in parts)
    parsed = parse_json_object(text)
    return list(parsed.get("characters") or [])


def _extract_grid_with_ocr(ocr_engine: Any, frame: np.ndarray) -> list[dict[str, Any]]:
    res = ocr_engine(frame)
    txts = getattr(res, "txts", None) or []
    scores = getattr(res, "scores", None) or []
    boxes = getattr(res, "boxes", None)
    chars: list[dict[str, Any]] = []
    if boxes is None:
        return chars
    h, w = frame.shape[:2]
    for txt, sc, box in zip(txts, scores, boxes):
        name = str(txt).strip()
        if float(sc) < 0.72 or len(name) < 2:
            continue
        if name.lower() in IGNORE_OCR_LABELS:
            continue
        if re.fullmatch(r"[\d/:.\s+Lv-]+", name, flags=re.IGNORECASE):
            continue
        # Ignore top navigation header bar.
        ys = [float(p[1]) for p in box]
        if max(ys) / max(1, h) < 0.12:
            continue
        chars.append(
            {
                "name": name,
                "afflatus": "unknown",
                "rarity": 0,
                "insight": 0,
                "level": 1,
                "portray": 0,
                "roles": [],
            }
        )
    return chars


def _extract_detail_with_gemini(provider: GeminiVisionProvider, frame: np.ndarray) -> dict[str, Any]:
    import urllib.request

    b64 = encode_frame_jpeg_base64(frame, max_width=1024, jpeg_quality=82)
    prompt = (
        "Read this Reverse: 1999 Character Detail screen and return ONLY a single valid JSON object (no markdown):\n"
        "{\n"
        '  "name": "Character Name",\n'
        '  "afflatus": "star|mineral|beast|plant|spirit|intellect|unknown",\n'
        '  "rarity": 6,\n'
        '  "insight": 3,\n'
        '  "level": 30,\n'
        '  "max_level": 60,\n'
        '  "bond_pct": 100,\n'
        '  "roles": ["Support", "DPS", "Remove Debuffs", "Eureka"],\n'
        '  "stats": {"atk": 1564, "hp": 9277, "reality_def": 759, "mental_def": 799, "crit_technique": 420},\n'
        '  "inheritance": "Passive title if readable",\n'
        '  "euphoria_unlocked": false,\n'
        '  "psychube_lv": 50,\n'
        '  "resonance_lv": 10,\n'
        '  "resonance_red_dot": true,\n'
        '  "portrait": 0\n'
        "}\n"
        "Note on Name: read the character name located DIRECTLY below the rarity stars (next to the small white bust icon). "
        "NEVER put a role tag (like 'Support', 'DPS', 'Healer', 'Defense') as the character name.\n"
        "Note on Insight: 0=none, 1=one triangle, 2=two triangles, 3=three gold triangles. "
        "Count rarity stars carefully (2..6). If a numeric field is unreadable use 0."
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
    raw = urlopen_json_with_retry(req, timeout_sec=provider.timeout_sec)
    parts = raw.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(str(p.get("text", "")) for p in parts)
    return parse_json_object(text)


def _merge_roster(roster_path: Path, discovered: list[dict[str, Any]]) -> tuple[int, int]:
    if roster_path.exists():
        data = json.loads(roster_path.read_text(encoding="utf-8-sig"))
    else:
        data = {
            "schema_version": "1.0",
            "notes": "Auto-scanned Reverse: 1999 Crew roster.",
            "characters": [],
        }

    existing_list: list[dict[str, Any]] = list(data.get("characters", []))
    by_name: dict[str, dict[str, Any]] = {_norm_name(c["name"]): c for c in existing_list if c.get("name")}
    added = 0

    for item in discovered:
        raw_name = str(item.get("name", "")).strip()
        key = _norm_name(raw_name)
        if not key or key in IGNORE_OCR_LABELS:
            continue
        if key not in by_name:
            entry = {
                "name": raw_name,
                "afflatus": str(item.get("afflatus", "unknown")).lower(),
                "rarity": int(item.get("rarity", 0) or 0),
                "insight": int(item.get("insight", 0) or 0),
                "level": int(item.get("level", 1) or 1),
                "portray": int(item.get("portray", 0) or 0),
                "roles": list(item.get("roles", [])),
            }
            existing_list.append(entry)
            by_name[key] = entry
            added += 1
        else:
            cur = by_name[key]
            # Upgrade unknown/missing fields if newer scan captured richer values.
            if cur.get("afflatus", "unknown") == "unknown" and item.get("afflatus", "unknown") != "unknown":
                cur["afflatus"] = str(item["afflatus"]).lower()
            for num_k in ("insight", "level", "max_level", "rarity", "bond_pct", "psychube_lv", "resonance_lv", "portray", "portrait"):
                new_v = item.get(num_k)
                if new_v is not None and int(new_v or 0) > int(cur.get(num_k, 0) or 0):
                    cur[num_k] = int(new_v)
            for rich_k in ("stats", "inheritance", "euphoria_unlocked", "resonance_red_dot"):
                if rich_k in item and item[rich_k] not in (None, "", {}):
                    cur[rich_k] = item[rich_k]
            if item.get("roles"):
                cur["roles"] = list(item["roles"])

    data["characters"] = existing_list
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = roster_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, roster_path)
    return added, len(existing_list)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast Reverse: 1999 Crew Roster Scanner")
    parser.add_argument("--game-id", default="reverse_1999")
    parser.add_argument("--mode", choices=("ocr", "gemini"), default="gemini", help="gemini reads Afflatus/Insight/Level per page; ocr is 0-token name scan")
    parser.add_argument("--model", default="3.5-flash-lite")
    parser.add_argument("--hwnd", type=int, default=0, help="Explicit embedded HWND if running inside Dashboard")
    parser.add_argument("--max-scrolls", type=int, default=18, help="Max vertical scroll pages")
    parser.add_argument("--settle-sec", type=float, default=0.75)
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Deep-scan Character Detail screen (stats, bond, inheritance, euphoria, psychube, resonance)",
    )
    parser.add_argument("--max-chars", type=int, default=120, help="Safety cap for --deep character count")
    parser.add_argument("--reset", action="store_true", help="Clear existing roster.json before scanning (fresh exact count)")
    args = parser.parse_args()

    game_dir = ROOT / "games" / args.game_id
    roster_path = game_dir / "knowledge" / "roster.json"
    if args.reset and roster_path.exists():
        roster_path.unlink()
        print(f"Reset {roster_path} for a fresh scan.")
    meta = json.loads((game_dir / "game.json").read_text(encoding="utf-8-sig"))
    res = meta.get("target_resolution", {})
    tw, th = int(res.get("width", 1280)), int(res.get("height", 720))

    capturer = WindowCapturer(str(meta.get("window_title_pattern", r"^Reverse:\s+1999$")), tw, th)
    provider = GeminiVisionProvider(model=args.model) if args.mode == "gemini" else None
    ocr_engine = None
    if args.mode == "ocr":
        from rapidocr import RapidOCR

        ocr_engine = RapidOCR()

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

    def _scroll_down() -> None:
        if _f8_pressed():
            raise KeyboardInterrupt("F8 EMERGENCY STOP")
        geom = _get_geom()
        ensure_foreground(geom.hwnd)
        cx = geom.client_left + int(round(0.50 * geom.client_width))
        sy1 = geom.client_top + int(round(0.76 * geom.client_height))
        sy2 = geom.client_top + int(round(0.26 * geom.client_height))
        user32 = ctypes.windll.user32
        user32.SetCursorPos(cx, sy1)
        time.sleep(0.08)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        for i in range(1, 11):
            if _f8_pressed():
                user32.mouse_event(0x0004, 0, 0, 0, 0)
                raise KeyboardInterrupt("F8 EMERGENCY STOP")
            user32.SetCursorPos(cx, int(sy1 + (sy2 - sy1) * (i / 10)))
            time.sleep(0.02)
        time.sleep(0.10)  # kill scroll momentum
        user32.mouse_event(0x0004, 0, 0, 0, 0)

    if args.deep:
        if provider is None:
            print("ERROR: --deep requires --mode gemini (with GEMINI_API_KEY in .env).")
            return 1
        print(f"Deep Crew Scanner started (max_chars={args.max_chars}). Stand on any Character Detail screen. Press F8 to STOP.")
        seen_names: set[str] = set()
        total_added = 0
        total_chars = 0
        chosen_method: dict[str, str] = {"name": ""}

        def _tap_vk(vk: int) -> None:
            user32 = ctypes.windll.user32
            scan = user32.MapVirtualKeyW(vk, 0)
            user32.keybd_event(vk, scan, 0, 0)
            time.sleep(0.05)
            user32.keybd_event(vk, scan, 2, 0)

        def _do_method(method: str) -> None:
            if _f8_pressed():
                raise KeyboardInterrupt("F8 EMERGENCY STOP")
            geom = _get_geom()
            ensure_foreground(geom.hwnd)
            if method == "right_key":
                _tap_vk(0x27)  # VK_RIGHT
            elif method == "d_key":
                _tap_vk(0x44)  # 'D'
            elif method == "wide_swipe":
                cy = geom.client_top + int(round(0.45 * geom.client_height))
                sx1 = geom.client_left + int(round(0.62 * geom.client_width))
                sx2 = geom.client_left + int(round(0.14 * geom.client_width))
                user32 = ctypes.windll.user32
                user32.SetCursorPos(sx1, cy)
                time.sleep(0.06)
                user32.mouse_event(0x0002, 0, 0, 0, 0)
                for i in range(1, 10):
                    if _f8_pressed():
                        user32.mouse_event(0x0004, 0, 0, 0, 0)
                        raise KeyboardInterrupt("F8 EMERGENCY STOP")
                    user32.SetCursorPos(int(sx1 + (sx2 - sx1) * (i / 9)), cy)
                    time.sleep(0.012)
                user32.mouse_event(0x0004, 0, 0, 0, 0)

        def _advance_next_character(before_frame: np.ndarray) -> bool:
            order = (
                [chosen_method["name"]]
                if chosen_method["name"]
                else ["right_key", "wide_swipe", "d_key"]
            )
            for method in order:
                _do_method(method)
                time.sleep(args.settle_sec)
                after = _grab()
                diff = compute_frame_diff(before_frame, after)
                if diff >= 0.025:
                    if not chosen_method["name"]:
                        chosen_method["name"] = method
                        print(f"  -> Auto-selected next-character method: '{method}' (diff={diff:.3f})")
                    return True
            return False

        try:
            for idx in range(args.max_chars):
                if _f8_pressed():
                    print("EMERGENCY STOP: F8 pressed.")
                    break
                frame = _grab()
                detail = _extract_detail_with_gemini(provider, frame)
                name = str(detail.get("name", "")).strip()
                nkey = _norm_name(name)
                if not nkey:
                    print(f"[{idx}] unreadable name, skipping advance.")
                elif nkey in seen_names and len(seen_names) >= 3:
                    print(f"[{idx}] wrapped back to already-scanned '{name}' after {len(seen_names)} characters. Done!")
                    break
                elif nkey not in seen_names:
                    seen_names.add(nkey)
                    added, total_chars = _merge_roster(roster_path, [detail])
                    total_added += added
                    print(
                        f"[{idx}] {name} | {detail.get('rarity', '?')}* {detail.get('afflatus', '?')} "
                        f"I{detail.get('insight', 0)} Lv.{detail.get('level', 0)} "
                        f"Bond={detail.get('bond_pct', 0)}% Res=Lv.{detail.get('resonance_lv', 0)} "
                        f"Psychube=Lv.{detail.get('psychube_lv', 0)} (roster={total_chars})"
                    )
                if not _advance_next_character(frame):
                    print("Could not advance to next character (tried right_key / wide_swipe / d_key). Stopping cleanly.")
                    break
        except KeyboardInterrupt as exc:
            print(f"STOPPED: {exc}")
        print(f"DEEP SCAN DONE! Scanned={len(seen_names)}, added={total_added}, total={total_chars} -> {roster_path}")
        return 0

    print(f"Crew Scanner started (mode={args.mode}). Open 'Crew' grid first. Press F8 anytime to STOP.")
    prev_frame: np.ndarray | None = None
    stagnant = 0
    total_added = 0
    total_chars = 0

    try:
        for page in range(args.max_scrolls + 1):
            if _f8_pressed():
                print("EMERGENCY STOP: F8 pressed.")
                break
            frame = _grab()
            if prev_frame is not None:
                diff = compute_frame_diff(prev_frame, frame)
                if diff < 0.015:
                    stagnant += 1
                    if stagnant >= 2:
                        print(f"Reached bottom of Crew grid (diff={diff:.4f}).")
                        break
                else:
                    stagnant = 0
            prev_frame = frame

            found = (
                _extract_grid_with_gemini(provider, frame)
                if provider is not None
                else _extract_grid_with_ocr(ocr_engine, frame)
            )
            added, total_chars = _merge_roster(roster_path, found)
            total_added += added
            print(f"[page {page}] seen={len(found)} added={added} total_roster={total_chars}")

            if page < args.max_scrolls:
                _scroll_down()
                time.sleep(args.settle_sec)
    except KeyboardInterrupt as exc:
        print(f"STOPPED: {exc}")

    print(f"DONE! Added {total_added} new character(s). Total={total_chars} -> {roster_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

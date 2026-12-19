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
    with urllib.request.urlopen(req, timeout=provider.timeout_sec) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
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
            # Upgrade unknown fields if newer scan captured richer values.
            if cur.get("afflatus", "unknown") == "unknown" and item.get("afflatus", "unknown") != "unknown":
                cur["afflatus"] = str(item["afflatus"]).lower()
            if int(item.get("insight", 0) or 0) > int(cur.get("insight", 0) or 0):
                cur["insight"] = int(item["insight"])
            if int(item.get("level", 0) or 0) > int(cur.get("level", 0) or 0):
                cur["level"] = int(item["level"])
            if int(item.get("rarity", 0) or 0) > int(cur.get("rarity", 0) or 0):
                cur["rarity"] = int(item["rarity"])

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
    args = parser.parse_args()

    game_dir = ROOT / "games" / args.game_id
    roster_path = game_dir / "knowledge" / "roster.json"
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

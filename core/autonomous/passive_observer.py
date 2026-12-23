"""Passive, read-only Character Detail observer for Reverse: 1999.

Watches the embedded game window silently when the user plays manually.
Whenever a Character Detail screen is detected, extracts Level / Resonance /
Psychube / Bond via local RapidOCR and updates `roster.json` without ever
touching the mouse or keyboard.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.capture.recorder import _capture_hwnd_bgra
from core.vision.matcher import frame_diff_ratio
from .kornblume_db import KornblumeDB

DETAIL_MARKERS = ("insight", "resonance", "portrait", "personal stats", "psychube")


def _extract_character_from_ocr(
    lines: list[str],
    known_names: list[str],
) -> dict[str, Any] | None:
    """Parse Character Detail OCR lines against known Kornblume arcanist names."""
    joined_low = " | ".join(lines).lower()
    hits = sum(1 for m in DETAIL_MARKERS if m in joined_low)
    if hits < 3:
        return None

    # Match known arcanist name (longest match first to avoid '6' false hits)
    matched_name: str | None = None
    for name in sorted(known_names, key=len, reverse=True):
        nl = name.lower()
        if len(nl) <= 2:
            if any(line.strip().lower() == nl for line in lines):
                matched_name = name
                break
        elif nl in joined_low:
            matched_name = name
            break

    if not matched_name:
        return None

    level = None
    max_level = None
    for line in lines:
        m = re.search(r"\b(\d{1,2})\s*/\s*(30|40|50|60)\b", line)
        if m:
            level = int(m.group(1))
            max_level = int(m.group(2))
            break

    # Infer Insight tier from max_level if visible
    insight = None
    if max_level == 30:
        insight = 0
    elif max_level == 40:
        insight = 1
    elif max_level == 50:
        insight = 2
    elif max_level == 60:
        insight = 3

    bond = None
    for line in lines:
        m = re.search(r"\b(\d{1,3})\s*%", line)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 100:
                bond = val
                break

    # Resonance & Psychube levels appear as Lv.XX near the bottom-right cards
    lv_nums = [int(x) for x in re.findall(r"lv\.?\s*(\d{1,2})", joined_low)]
    res_idx = next((i for i, v in enumerate(lv_nums) if 1 <= v <= 15), None)
    res_lv = lv_nums[res_idx] if res_idx is not None else None
    remaining_lv = [v for i, v in enumerate(lv_nums) if i != res_idx]
    psy_lv = next((v for v in remaining_lv if 1 <= v <= 60), None)

    return {
        "name": matched_name,
        "insight": insight,
        "level": level,
        "bond_pct": bond,
        "resonance_lv": res_lv,
        "psychube_lv": psy_lv,
    }


def upsert_roster_entry(roster_path: Path, parsed: dict[str, Any]) -> tuple[bool, str]:
    """Merge observed character fields into `roster.json`. Returns (changed, summary)."""
    roster_path = Path(roster_path)
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    if roster_path.exists():
        try:
            data = json.loads(roster_path.read_text(encoding="utf-8-sig"))
        except Exception:
            data = {"characters": []}
    else:
        data = {"characters": []}

    chars: list[dict[str, Any]] = data.setdefault("characters", [])
    target_name = str(parsed["name"]).strip()
    existing = next((c for c in chars if str(c.get("name", "")).strip().lower() == target_name.lower()), None)

    changed = False
    if existing is None:
        existing = {"name": target_name}
        chars.append(existing)
        changed = True

    for key in ("insight", "level", "bond_pct", "resonance_lv", "psychube_lv"):
        val = parsed.get(key)
        if val is not None and existing.get(key) != val:
            existing[key] = val
            changed = True

    if changed:
        data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = roster_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, roster_path)

    summary = (
        f"{target_name} (I{existing.get('insight', '?')} Lv.{existing.get('level', '?')}, "
        f"Res.{existing.get('resonance_lv', '?')})"
    )
    return changed, summary


class PassiveRosterObserver:
    """Background read-only observer that updates `roster.json` as the user plays."""

    def __init__(
        self,
        game_dir: Path,
        hwnd_provider: Callable[[], int | None],
        on_update: Callable[[str], None] | None = None,
        interval_sec: float = 2.5,
    ) -> None:
        self.game_dir = Path(game_dir)
        self.hwnd_provider = hwnd_provider
        self.on_update = on_update
        self.interval_sec = interval_sec
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._enabled = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, val: bool) -> None:
        self._enabled = bool(val)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self) -> None:
        from core.ocr.ocr_engine import OcrEngine

        db = KornblumeDB(self.game_dir / "knowledge" / "kornblume")
        known_names = db.list_arcanist_names(released_only=False)
        roster_path = self.game_dir / "knowledge" / "roster.json"
        ocr: OcrEngine | None = None
        prev_small: np.ndarray | None = None

        while not self._stop_ev.is_set():
            try:
                if not self._enabled:
                    self._stop_ev.wait(self.interval_sec)
                    continue
                hwnd = self.hwnd_provider()
                if not hwnd:
                    self._stop_ev.wait(self.interval_sec)
                    continue
                bgra = _capture_hwnd_bgra(hwnd)
                if bgra is None:
                    self._stop_ev.wait(self.interval_sec)
                    continue

                bgr = bgra[:, :, :3]
                small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
                if prev_small is not None and frame_diff_ratio(prev_small, small) < 0.015:
                    self._stop_ev.wait(self.interval_sec)
                    continue
                prev_small = small

                if ocr is None:
                    ocr = OcrEngine()
                # Read OCR lines from normalized 1280x720 frame
                norm = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
                res = ocr.read_text(norm)
                lines = [t.strip() for t in res.text.splitlines() if t.strip()]
                parsed = _extract_character_from_ocr(lines, known_names)
                if parsed:
                    changed, summary = upsert_roster_entry(roster_path, parsed)
                    if changed and self.on_update is not None:
                        self.on_update(summary)
            except Exception:
                pass
            self._stop_ev.wait(self.interval_sec)

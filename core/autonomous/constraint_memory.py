"""Dynamic Constraint Memory & Human-Like Curiosity Engine for Reverse: 1999.

1. Learns unknown buff/debuff icons on the fly from:
   - Curiosity inspections (tapping an unknown buff/debuff icon cluster to read its tooltip)
   - Scroll/swipe reading when Battle Intel / tooltip text is clipped
   - Online combat outcomes (e.g. Boss Counter/Shield feedback)
2. Persists icon embeddings + learned risk/reward constraints to `constraint_memory.json`
   so every future battle recognizes them in <2ms without retraining ONNX on Colab.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ui_graph import compute_dhash, hamming_distance


@dataclass
class LearnedIconConstraint:
    icon_id: str
    dhash: str
    vec: list[float]
    name: str = "unknown"
    risk_delta: float = 0.0
    reward_delta: float = 0.0
    avoid_attack: bool = False
    observations: int = 1
    source: str = "curiosity_ocr"


def _icon_vec(bgr: np.ndarray) -> list[float]:
    small = cv2.resize(bgr, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    n = float(np.linalg.norm(small))
    if n > 1e-6:
        small /= n
    return [round(float(x), 5) for x in small]


def extract_aura_icon_crops(
    norm_bgr: np.ndarray,
    unit_points: list[tuple[int, int]],
) -> list[tuple[tuple[int, int], np.ndarray]]:
    """Crop individual buff/debuff icon clusters sitting above unit HP bars."""
    if norm_bgr is None or norm_bgr.size == 0:
        return []
    h, w = norm_bgr.shape[:2]
    crops: list[tuple[tuple[int, int], np.ndarray]] = []
    for cx, cy in unit_points:
        bar_y = max(25, cy - 45)
        sy1, sy2 = max(0, bar_y - 30), max(1, bar_y - 4)
        sx1, sx2 = max(0, cx - 45), min(w, cx + 45)
        strip = norm_bgr[sy1:sy2, sx1:sx2]
        if strip.size == 0 or float(np.std(strip)) < 12.0:
            continue
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        active = (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 100)
        contours, _ = cv2.findContours(active.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 8 or ch < 8 or cw > 36 or ch > 36:
                continue
            icx = sx1 + x + cw // 2
            icy = sy1 + y + ch // 2
            crop = strip[max(0, y - 2) : min(strip.shape[0], y + ch + 2), max(0, x - 2) : min(strip.shape[1], x + cw + 2)]
            if crop.size > 0:
                crops.append(((icx, icy), crop))
    return crops


def parse_tooltip_to_constraint(tooltip_text: str) -> tuple[str, float, float, bool]:
    """Convert OCR tooltip text into (name, risk_delta, reward_delta, avoid_attack)."""
    low = (tooltip_text or "").lower()
    if any(k in low for k in ("counter", "riposte", "reflect", "retaliate")):
        return "counter_aura", -1.5, 0.0, True
    if any(k in low for k in ("invincible", "immune", "immunity", "shield", "barrier")):
        return "shield_or_immune", -1.2, 0.0, True
    if any(k in low for k in ("blood domain", "crit", "dmg bonus", "power", "buff")):
        return "offensive_buff", 0.0, 0.8, False
    if any(k in low for k in ("vulnerable", "def down", "fragile", "confusion", "bleed", "burn", "poison")):
        return "enemy_debuff", 0.0, 1.0, False
    name = (tooltip_text.strip().split("|")[0][:32] or "status_effect").strip()
    return name, 0.0, 0.0, False


def needs_scroll_to_read_more(boxes: list[tuple[Any, str, float]]) -> bool:
    """Heuristic: detect if a modal/Battle Intel text reaches near the bottom edge (likely clipped)."""
    if not boxes:
        return False
    bottom_lines = 0
    for bbox, txt, _ in boxes:
        if not txt.strip():
            continue
        ys = [pt[1] for pt in bbox] if isinstance(bbox, (list, tuple)) and isinstance(bbox[0], (list, tuple)) else [bbox[3]]
        if max(ys) >= 520:
            bottom_lines += 1
    return bottom_lines >= 2


class ConstraintMemory:
    """Persistent store of icon embeddings -> learned tactical constraints."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[LearnedIconConstraint] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
            for item in raw.get("icons") or []:
                self.entries.append(LearnedIconConstraint(**item))
        except Exception:
            self.entries = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"icons": [e.__dict__ for e in self.entries]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def lookup(self, crop_bgr: np.ndarray, min_sim: float = 0.82) -> LearnedIconConstraint | None:
        if crop_bgr is None or crop_bgr.size == 0 or not self.entries:
            return None
        dh = compute_dhash(crop_bgr)
        v = np.array(_icon_vec(crop_bgr), dtype=np.float32)
        best: LearnedIconConstraint | None = None
        best_sc = -1.0
        for e in self.entries:
            if hamming_distance(dh, e.dhash) <= 4:
                return e
            ev = np.array(e.vec, dtype=np.float32)
            if ev.shape == v.shape:
                sc = float(np.dot(v, ev))
                if sc > best_sc:
                    best_sc = sc
                    best = e
        return best if (best is not None and best_sc >= min_sim) else None

    def upsert_from_tooltip(self, crop_bgr: np.ndarray, tooltip_text: str) -> LearnedIconConstraint:
        name, risk_d, rew_d, avoid = parse_tooltip_to_constraint(tooltip_text)
        existing = self.lookup(crop_bgr)
        if existing is not None:
            existing.name = name
            existing.risk_delta = round((existing.risk_delta + risk_d) / 2.0, 3)
            existing.reward_delta = round((existing.reward_delta + rew_d) / 2.0, 3)
            existing.avoid_attack = existing.avoid_attack or avoid
            existing.observations += 1
            self.save()
            return existing

        entry = LearnedIconConstraint(
            icon_id=f"icon_{int(time.time() * 1000)}_{len(self.entries)}",
            dhash=compute_dhash(crop_bgr),
            vec=_icon_vec(crop_bgr),
            name=name,
            risk_delta=risk_d,
            reward_delta=rew_d,
            avoid_attack=avoid,
            observations=1,
            source="curiosity_ocr",
        )
        self.entries.append(entry)
        self.save()
        return entry

    def record_outcome(self, crop_bgr: np.ndarray, reward: float) -> None:
        """Online update from combat outcome when an unknown icon was on target."""
        existing = self.lookup(crop_bgr)
        if existing is None:
            existing = LearnedIconConstraint(
                icon_id=f"icon_{int(time.time() * 1000)}_{len(self.entries)}",
                dhash=compute_dhash(crop_bgr),
                vec=_icon_vec(crop_bgr),
                name="observed_aura",
                risk_delta=-0.4 if reward < 0 else 0.0,
                reward_delta=0.4 if reward > 0 else 0.0,
                observations=1,
                source="online_outcome",
            )
            self.entries.append(existing)
        else:
            delta = 0.25 if reward > 0 else -0.35
            existing.risk_delta = max(-3.0, min(2.0, round(existing.risk_delta + delta, 3)))
            existing.observations += 1
        self.save()

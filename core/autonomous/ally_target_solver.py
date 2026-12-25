"""Multi-constraint ally target selector for Reverse: 1999 'Select a skill target' modal.

Instead of hardcoding a fixed character (like always picking Nautika), this module:
1. Matches the 4 modal portrait crops against `datasets/cv_classifier/cleaned/portraits/` (<2ms).
2. Looks up each character's roles (`DPS`, `Support`, `Sustain`) & skill text from `prydwen_skills.json`.
3. Evaluates multiple constraints together:
   - Offensive buff / Fresh Blood -> prefers Main DPS/Carry, avoids critically low HP (<25%) on HP-drain buffs.
   - Heal / Shield / Cleanse -> prefers lowest-HP ally on the battlefield.
   - Retry penalty -> avoids re-clicking a slot that didn't resolve the modal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_PORTRAITS_DIR = ROOT_DIR / "datasets" / "cv_classifier" / "cleaned" / "portraits"
DEFAULT_PRYDWEN_JSON = ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "prydwen_skills.json"

MODAL_ALLY_BOXES_1280: tuple[tuple[int, int, int, int], ...] = (
    (205, 330, 325, 450),
    (370, 330, 490, 450),
    (535, 330, 655, 450),
    (700, 330, 820, 450),
)


def detect_modal_portrait_boxes(norm_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Dynamically locate the 4 bright portrait squares in the 'Select a skill target' modal."""
    if norm_bgr is None or norm_bgr.size == 0:
        return list(MODAL_ALLY_BOXES_1280)
    h, w = norm_bgr.shape[:2]
    y1, y2 = int(h * 0.40), int(h * 0.68)
    x1, x2 = int(w * 0.12), int(w * 0.72)
    band = norm_bgr[y1:y2, x1:x2]
    if band.size == 0:
        return list(MODAL_ALLY_BOXES_1280)
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    # Portraits are bright, high-contrast squares over the dark blurred overlay
    _, mask = cv2.threshold(gray, 95, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if 75 <= bw <= 155 and 75 <= bh <= 155 and 0.75 <= (bw / max(1, bh)) <= 1.35:
            boxes.append((x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh))
    boxes.sort(key=lambda b: b[0])
    return boxes if len(boxes) == 4 else list(MODAL_ALLY_BOXES_1280)

_PORTRAIT_INDEX_CACHE: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
_ROLES_CACHE: dict[str, list[str]] | None = None


def _portrait_sig(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
    cv2.normalize(hist, hist)
    small = cv2.resize(bgr, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    n = float(np.linalg.norm(small))
    if n > 1e-6:
        small /= n
    return hist.astype(np.float32), small


def load_portrait_index(portraits_dir: Path = DEFAULT_PORTRAITS_DIR) -> list[tuple[str, np.ndarray, np.ndarray]]:
    key = str(portraits_dir)
    if key in _PORTRAIT_INDEX_CACHE:
        return _PORTRAIT_INDEX_CACHE[key]
    refs: list[tuple[str, np.ndarray, np.ndarray]] = []
    if portraits_dir.exists():
        for p in sorted(portraits_dir.glob("*.png")):
            img = cv2.imread(str(p))
            if img is None or img.size == 0:
                continue
            h, v = _portrait_sig(img)
            refs.append((p.stem, h, v))
    _PORTRAIT_INDEX_CACHE[key] = refs
    return refs


def _get_character_roles(slug: str, prydwen_json: Path = DEFAULT_PRYDWEN_JSON) -> list[str]:
    global _ROLES_CACHE
    if _ROLES_CACHE is None:
        _ROLES_CACHE = {}
        try:
            if prydwen_json.exists():
                chars = json.loads(prydwen_json.read_text(encoding="utf-8-sig")).get("characters") or {}
                for v in chars.values():
                    if isinstance(v, dict) and v.get("slug"):
                        _ROLES_CACHE[str(v["slug"]).lower()] = [str(r).lower() for r in (v.get("roles") or [])]
        except Exception:
            _ROLES_CACHE = {}
    return _ROLES_CACHE.get((slug or "").lower(), [])


def identify_modal_allies(
    norm_bgr: np.ndarray,
    portraits_dir: Path = DEFAULT_PORTRAITS_DIR,
    min_score: float = 0.48,
) -> list[tuple[int, tuple[int, int], str, float]]:
    """Identify the 4 ally portraits in the 'Select a skill target' modal."""
    if norm_bgr is None or norm_bgr.size == 0:
        return []
    refs = load_portrait_index(portraits_dir)
    out: list[tuple[int, tuple[int, int], str, float]] = []
    h, w = norm_bgr.shape[:2]
    boxes = detect_modal_portrait_boxes(norm_bgr)
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        crop = norm_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if crop.size == 0 or float(np.std(crop)) < 12.0:
            continue
        best_slug, best_sc = "unknown", 0.0
        if refs:
            hist, vec = _portrait_sig(crop)
            for slug, r_h, r_v in refs:
                sc = 0.45 * float(np.dot(hist, r_h)) + 0.55 * float(np.dot(vec, r_v))
                if sc > best_sc:
                    best_sc = sc
                    best_slug = slug
        if best_sc < min_score:
            best_slug = "unknown"
        out.append((idx, (cx, cy), best_slug, round(best_sc, 3)))
    return out


@dataclass(frozen=True)
class AllyTargetChoice:
    slot_idx: int
    xy: tuple[int, int]
    character_slug: str
    score: float
    reason: str


def choose_ally_by_constraints(
    allies: list[tuple[int, tuple[int, int], str, float]],
    skill_kind: str = "buff",  # buff | heal | shield | hp_drain_buff
    ally_hp_ratios: list[float] | None = None,
    avoid_slots: set[int] | None = None,
    prydwen_json: Path = DEFAULT_PRYDWEN_JSON,
) -> AllyTargetChoice | None:
    """Rank detected ally portraits using role, HP, and skill-type constraints."""
    if not allies:
        return None
    avoid = avoid_slots or set()
    best: AllyTargetChoice | None = None

    for idx, xy, slug, _conf in allies:
        roles = _get_character_roles(slug, prydwen_json=prydwen_json)
        hp = ally_hp_ratios[idx] if (ally_hp_ratios and idx < len(ally_hp_ratios)) else 0.85
        score = 0.0
        reasons: list[str] = []

        # Constraint 1: Role suitability
        is_dps = any("dps" in r or "carry" in r or "damage" in r for r in roles) or slug in ("nautika", "lucy", "windsong", "anjo-nala")
        is_sub = "sub" in " ".join(roles) or slug in ("rubuska", "semmelweis")
        if skill_kind in ("buff", "hp_drain_buff"):
            if is_dps:
                score += 3.0
                reasons.append("Carry/DPS")
            elif is_sub:
                score += 1.5
                reasons.append("Sub-DPS")
        elif skill_kind in ("heal", "shield"):
            # Constraint 2: Lowest HP ally gets priority for heal/shield
            hp_need = max(0.0, 1.0 - hp) * 4.5
            score += hp_need
            if hp < 0.6:
                reasons.append(f"HP thấp ({int(hp * 100)}%)")

        # Constraint 3: Survival guard — never drain HP of an ally below 28% HP
        if skill_kind == "hp_drain_buff" and hp < 0.28:
            score -= 4.0
            reasons.append("Tránh rút máu khi HP<28%")

        # Constraint 4: Slight tie-break for front slot + penalty for failed retries
        score += (3 - idx) * 0.1
        if idx in avoid:
            score -= 5.0
            reasons.append("Tránh ô vừa kẹt")

        reason_txt = f"{slug} ({', '.join(reasons) if reasons else skill_kind})"
        cand = AllyTargetChoice(idx, xy, slug, round(score, 2), reason_txt)
        if best is None or cand.score > best.score:
            best = cand
    return best

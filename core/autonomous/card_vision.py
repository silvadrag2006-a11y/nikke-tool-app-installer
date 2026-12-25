"""Computer-vision helpers for Reverse: 1999 combat HUD (Auto toggle, HP, and Incantation cards)."""

from __future__ import annotations

import cv2
import numpy as np

from .card_battle_ai import IncantationCard
from .ui_graph import compute_dhash, hamming_distance

# 7 candidate card slots along the bottom hand bar in 1280x720 space
HAND_Y1, HAND_Y2 = 550, 690
HAND_X_START = 420
SLOT_WIDTH = 80
MAX_SLOTS = 7


def slot_center_xy(slot_index: int) -> tuple[int, int]:
    """Return the (x, y) center of a 0-based card slot in 1280x720 coordinates."""
    idx = max(0, min(MAX_SLOTS - 1, int(slot_index)))
    cx = HAND_X_START + idx * SLOT_WIDTH + SLOT_WIDTH // 2
    cy = (HAND_Y1 + HAND_Y2) // 2
    return cx, cy


def is_auto_active(
    norm_bgr: np.ndarray,
    auto_bbox: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return True when the top-right Auto battle toggle glows warm gold/amber."""
    if norm_bgr.size == 0:
        return False
    h, w = norm_bgr.shape[:2]
    if auto_bbox is not None and auto_bbox[2] > auto_bbox[0] and auto_bbox[3] > auto_bbox[1]:
        x1 = max(0, auto_bbox[0] - 12)
        y1 = max(0, auto_bbox[1] - 10)
        x2 = min(w, auto_bbox[2] + 12)
        y2 = min(h, auto_bbox[3] + 10)
    else:
        x1, y1, x2, y2 = 1130, 35, 1225, 85

    roi = norm_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Warm gold/amber glow in OpenCV HSV (H: 0..179)
    gold_mask = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 35)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 150)
    )
    return float(np.mean(gold_mask)) >= 0.08


def estimate_team_hp_ratio(norm_bgr: np.ndarray) -> float:
    """Estimate lowest visible ally HP ratio from green/red bar pixels (defaults to 0.85)."""
    if norm_bgr.size == 0:
        return 0.85
    roi = norm_bgr[55:115, 40:360]
    if roi.size == 0:
        return 0.85
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green_px = int(np.sum((hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 90)))
    red_px = int(
        np.sum(
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 165))
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 90)
        )
    )
    total = green_px + red_px
    if total < 40:
        return 0.85
    return max(0.05, min(1.0, green_px / float(total)))


def _detect_star_rank(slot_bgr: np.ndarray) -> int:
    """Estimate 1..3 star rank from bright star clusters in the top strip of a card."""
    top = slot_bgr[2:24, 10:-10]
    if top.size == 0:
        return 1
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    bright = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 130)).astype(np.uint8)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    stars = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 4 <= area <= 140:
            stars += 1
    return max(1, min(3, stars))


def _classify_card_type(slot_bgr: np.ndarray) -> tuple[str, bool]:
    """Infer ``(card_type, is_ultimate)`` from card border glow and dominant tint."""
    hsv = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2HSV)
    gold_ratio = float(
        np.mean((hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 140))
    )
    if gold_ratio >= 0.14:
        return "ultimate", True

    mid = hsv[24:-16, 10:-10]
    if mid.size == 0:
        return "attack", False

    sat = mid[:, :, 1] >= 70
    if not np.any(sat):
        return "attack", False

    hues = mid[:, :, 0][sat]
    green_r = float(np.mean((hues >= 40) & (hues <= 85)))
    blue_r = float(np.mean((hues >= 90) & (hues <= 125)))
    purple_r = float(np.mean((hues >= 130) & (hues <= 165)))

    if green_r >= 0.25:
        return "heal", False
    if blue_r >= 0.25:
        return "buff", False
    if purple_r >= 0.25:
        return "debuff", False
    return "attack", False


def detect_hand_cards_with_xy(norm_bgr: np.ndarray) -> tuple[list[IncantationCard], dict[int, tuple[int, int]]]:
    """Detect occupied Incantation card slots dynamically and return (cards, slot_centers)."""
    if norm_bgr.size == 0 or norm_bgr.shape[0] < HAND_Y2 or norm_bgr.shape[1] < HAND_X_START + SLOT_WIDTH:
        return [], {}

    raw_slots: list[tuple[int, int, int, np.ndarray]] = []
    try:
        from .decision_core import detect_dynamic_hand_slots

        raw_slots = detect_dynamic_hand_slots(norm_bgr)
    except Exception:
        raw_slots = []

    if not raw_slots:
        for idx in range(MAX_SLOTS):
            x1 = HAND_X_START + idx * SLOT_WIDTH + 4
            x2 = HAND_X_START + (idx + 1) * SLOT_WIDTH - 4
            if x2 > norm_bgr.shape[1]:
                break
            slot_bgr = norm_bgr[HAND_Y1:HAND_Y2, x1:x2]
            gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
            if float(np.std(gray)) < 14.0 or float(np.mean(gray)) < 22.0:
                continue
            raw_slots.append((idx, (x1 + x2) // 2, (HAND_Y1 + HAND_Y2) // 2, slot_bgr))

    slot_centers: dict[int, tuple[int, int]] = {}
    raw_cards: list[tuple[int, str, int, bool, int, str, str]] = []
    for idx, cx, cy, slot_bgr in raw_slots:
        slot_centers[idx] = (cx, cy)
        ctype, is_ult = _classify_card_type(slot_bgr)
        stars = 3 if is_ult else _detect_star_rank(slot_bgr)
        art = slot_bgr[26:110, 8:-8]
        sig = compute_dhash(art) if art.size > 0 else compute_dhash(slot_bgr)
        cv_char, cv_skill = "", ""
        try:
            from .cv_classifier import parse_card_label, predict_card

            pred = predict_card(slot_bgr)
            if pred is not None:
                cv_char, cv_skill = parse_card_label(pred[0])
        except Exception:
            pass
        raw_cards.append((idx, ctype, stars, is_ult, sig, cv_char, cv_skill))

    groups: list[tuple[int, int, str, str]] = []
    result: list[IncantationCard] = []
    for idx, ctype, stars, is_ult, sig, cv_char, cv_skill in raw_cards:
        char_id = cv_char or f"Card{idx}"
        skill_id = cv_skill or f"s{idx}"
        if not cv_char and not is_ult and stars < 3:
            matched_group = None
            for g_sig, g_stars, g_char, g_skill in groups:
                if g_stars == stars and hamming_distance(sig, g_sig) <= 6:
                    matched_group = (g_char, g_skill)
                    break
            if matched_group is not None:
                char_id, skill_id = matched_group
            else:
                groups.append((sig, stars, char_id, skill_id))

        result.append(
            IncantationCard(
                slot_index=idx,
                character=char_id,
                skill_id=skill_id,
                card_type=ctype,
                star_rank=stars,
                is_ultimate=is_ult,
            )
        )
    return result, slot_centers


def detect_hand_cards(norm_bgr: np.ndarray) -> list[IncantationCard]:
    """Detect occupied Incantation card slots in a 1280x720 frame and group matching cards."""
    cards, _ = detect_hand_cards_with_xy(norm_bgr)
    return cards

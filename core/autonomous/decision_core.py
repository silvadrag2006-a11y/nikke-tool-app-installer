"""Unified Multi-Layer Neural Decision Core for Reverse: 1999 Auto Play.

Combines:
1. Dynamic hand-card slot detection (handles 1..9 cards at any horizontal shift).
2. ONNX Vision (`screens_classifier` + `cards_classifier`) + OCR perception.
3. 4-layer NumPy MLP (`24 -> 64 -> 32 -> 16 -> 1`) that scores all candidate actions
   each frame and learns online from board-change feedback (+1.0 / -1.0) so it never
   loops endlessly on an unconsumable card or wrong target.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FEATURE_DIM = 24


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _sigmoid(x: float) -> float:
    c = max(-20.0, min(20.0, float(x)))
    return float(1.0 / (1.0 + np.exp(-c)))


@dataclass(frozen=True)
class ActionCandidate:
    action_type: str  # card | target_enemy | target_ally | choice | replay | confirm | wait
    xy: tuple[int, int]
    label: str
    reason: str
    features: np.ndarray
    target_hint: str = ""
    slot_index: int = -1


class MultiLayerDecisionBrain:
    """4-layer MLP (24 -> 64 -> 32 -> 16 -> 1) with online reward feedback."""

    def __init__(self, weights_path: Path | None = None, seed: int = 1999) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((FEATURE_DIM, 64)) * np.sqrt(2.0 / FEATURE_DIM)).astype(np.float32)
        self.b1 = np.zeros(64, dtype=np.float32)
        self.w2 = (rng.standard_normal((64, 32)) * np.sqrt(2.0 / 64)).astype(np.float32)
        self.b2 = np.zeros(32, dtype=np.float32)
        self.w3 = (rng.standard_normal((32, 16)) * np.sqrt(2.0 / 32)).astype(np.float32)
        self.b3 = np.zeros(16, dtype=np.float32)
        self.w4 = (rng.standard_normal((16, 1)) * np.sqrt(2.0 / 16)).astype(np.float32)
        self.b4 = np.zeros(1, dtype=np.float32)

        # Strategic prior weights added on top of learned MLP residual so cold-start is already smart
        self._prior = np.array(
            [
                2.5,   # 0: is_card
                0.8,   # 1: is_target
                2.0,   # 2: is_choice / modal
                1.8,   # 3: is_replay / confirm
                0.6,   # 4: card_is_attack
                0.9,   # 5: card_is_buff
                0.7,   # 6: card_is_heal
                0.8,   # 7: card_is_debuff
                1.5,   # 8: card_is_ultimate
                0.5,   # 9: card_star_norm
                1.2,   # 10: bloodtithe_golden_burst_ready
                -1.2,  # 11: hold_ult_before_golden_burst
                1.1,   # 12: need_heal_low_hp
                0.9,   # 13: target_matches_hint
                -2.2,  # 14: failed_recently_penalty
                -1.5,  # 15: card_stuck_penalty
                0.6,   # 16: cv_confidence
                0.4,   # 17: screen_combat
                0.4,   # 18: screen_choice
                0.4,   # 19: screen_result
                0.5,   # 20: ap_free_norm
                0.3,   # 21: slot_center_bias
                0.8,   # 22: is_bloodtithe_core_char
                0.2,   # 23: bias_feature
            ],
            dtype=np.float32,
        )
        if self.weights_path and self.weights_path.exists():
            self.load(self.weights_path)

    def _forward_hidden(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h1 = _relu(x @ self.w1 + self.b1)
        h2 = _relu(h1 @ self.w2 + self.b2)
        h3 = _relu(h2 @ self.w3 + self.b3)
        logit = float((h3 @ self.w4 + self.b4)[0])
        return h1, h2, h3, np.float32(logit)

    def score(self, features: np.ndarray) -> float:
        x = np.asarray(features, dtype=np.float32).reshape(FEATURE_DIM)
        _, _, _, nn_logit = self._forward_hidden(x)
        prior_score = float(np.dot(x, self._prior))
        return _sigmoid(prior_score + 0.35 * float(nn_logit))

    def rank(self, candidates: list[ActionCandidate]) -> list[tuple[ActionCandidate, float]]:
        scored = [(c, self.score(c.features)) for c in candidates]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def update_feedback(self, features: np.ndarray, reward: float, lr: float = 0.03) -> float:
        """Online SGD update on 4-layer MLP from +1.0 (board changed) or 0.0 (stuck)."""
        x = np.asarray(features, dtype=np.float32).reshape(FEATURE_DIM)
        h1, h2, h3, nn_logit = self._forward_hidden(x)
        pred = _sigmoid(float(np.dot(x, self._prior)) + 0.35 * float(nn_logit))
        target = 1.0 if reward > 0.5 else 0.0
        err = (pred - target) * 0.35

        # Backprop through 4 layers
        grad_w4 = np.outer(h3, [err]).astype(np.float32)
        grad_b4 = np.array([err], dtype=np.float32)

        dh3 = (self.w4[:, 0] * err) * (h3 > 0).astype(np.float32)
        grad_w3 = np.outer(h2, dh3).astype(np.float32)
        grad_b3 = dh3

        dh2 = (self.w3 @ dh3) * (h2 > 0).astype(np.float32)
        grad_w2 = np.outer(h1, dh2).astype(np.float32)
        grad_b2 = dh2

        dh1 = (self.w2 @ dh2) * (h1 > 0).astype(np.float32)
        grad_w1 = np.outer(x, dh1).astype(np.float32)
        grad_b1 = dh1

        self.w4 -= lr * np.clip(grad_w4, -1.0, 1.0)
        self.b4 -= lr * np.clip(grad_b4, -1.0, 1.0)
        self.w3 -= lr * np.clip(grad_w3, -1.0, 1.0)
        self.b3 -= lr * np.clip(grad_b3, -1.0, 1.0)
        self.w2 -= lr * np.clip(grad_w2, -1.0, 1.0)
        self.b2 -= lr * np.clip(grad_b2, -1.0, 1.0)
        self.w1 -= lr * np.clip(grad_w1, -1.0, 1.0)
        self.b1 -= lr * np.clip(grad_b1, -1.0, 1.0)
        return float(abs(pred - target))

    def save(self, path: Path | None = None) -> None:
        dest = Path(path or self.weights_path or "decision_brain_mlp.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "w1": self.w1.tolist(), "b1": self.b1.tolist(),
            "w2": self.w2.tolist(), "b2": self.b2.tolist(),
            "w3": self.w3.tolist(), "b3": self.b3.tolist(),
            "w4": self.w4.tolist(), "b4": self.b4.tolist(),
        }
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, dest)

    def load(self, path: Path) -> None:
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            self.w1 = np.array(d["w1"], dtype=np.float32)
            self.b1 = np.array(d["b1"], dtype=np.float32)
            self.w2 = np.array(d["w2"], dtype=np.float32)
            self.b2 = np.array(d["b2"], dtype=np.float32)
            self.w3 = np.array(d["w3"], dtype=np.float32)
            self.b3 = np.array(d["b3"], dtype=np.float32)
            self.w4 = np.array(d["w4"], dtype=np.float32)
            self.b4 = np.array(d["b4"], dtype=np.float32)
        except Exception:
            pass


def detect_dynamic_hand_slots(norm_bgr: np.ndarray) -> list[tuple[int, int, int, np.ndarray]]:
    """Detect actual card centers along bottom hand bar (works for 1..9 cards at any shift).

    Returns list of (slot_idx, cx, cy, card_crop_bgr).
    """
    if norm_bgr is None or norm_bgr.size == 0:
        return []
    h, w = norm_bgr.shape[:2]
    y1, y2 = int(h * 0.77), int(h * 0.96)  # ~554..691 in 1280x720
    x_min, x_max = int(w * 0.14), int(w * 0.88)  # ~179..1126 in 1280x720
    strip = norm_bgr[y1:y2, x_min:x_max]
    if strip.size == 0:
        return []

    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    col_std = np.std(gray, axis=0)
    col_mean = np.mean(gray, axis=0)
    active = (col_std > 16.0) & (col_mean > 25.0)

    # Smooth horizontal mask to bridge thin borders inside cards, then split wide runs into ~78px cards
    slots: list[tuple[int, int, int, np.ndarray]] = []
    in_run = False
    run_start = 0
    for x in range(len(active)):
        if active[x] and not in_run:
            in_run = True
            run_start = x
        elif not active[x] and in_run:
            in_run = False
            _emit_run_cards(norm_bgr, x_min + run_start, x_min + x, y1, y2, slots)
    if in_run:
        _emit_run_cards(norm_bgr, x_min + run_start, x_min + len(active), y1, y2, slots)
    return slots


def _emit_run_cards(
    norm_bgr: np.ndarray,
    rx1: int,
    rx2: int,
    y1: int,
    y2: int,
    out: list[tuple[int, int, int, np.ndarray]],
) -> None:
    width = rx2 - rx1
    card_h = max(60, y2 - y1)
    if width < int(card_h * 0.32):
        return
    # Nominal aspect ratio of a hand card is ~0.56 (e.g. 76px wide at 136px tall);
    # when 10+ cards are on hand, they shrink slightly (~0.45..0.56 * card_h).
    nom_w = max(44.0, card_h * 0.56)
    n_cards = max(1, int(round(width / nom_w)))
    # If wide contiguous run, refine split boundaries using local minima of column variance
    gray_run = cv2.cvtColor(norm_bgr[y1:y2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    col_std = np.std(gray_run, axis=0)
    boundaries = [rx1]
    step = width / n_cards
    for i in range(1, n_cards):
        approx = int(round(i * step))
        lo = max(1, approx - int(step * 0.22))
        hi = min(width - 1, approx + int(step * 0.22))
        if hi > lo:
            best_rel = lo + int(np.argmin(col_std[lo:hi]))
        else:
            best_rel = approx
        boundaries.append(rx1 + best_rel)
    boundaries.append(rx2)

    cy = (y1 + y2) // 2
    for i in range(len(boundaries) - 1):
        sx1, sx2 = boundaries[i], boundaries[i + 1]
        if sx2 - sx1 < 32:
            continue
        cx = (sx1 + sx2) // 2
        crop = norm_bgr[y1:y2, max(0, sx1) : min(norm_bgr.shape[1], sx2)]
        if crop.size > 0 and float(np.std(crop)) >= 14.0:
            out.append((len(out), cx, cy, crop))


def detect_battlefield_targets(norm_bgr: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Detect living enemy and ally click centers from HP bars in 1280x720 combat space.

    Returns (enemy_points, ally_points) ordered front-to-back.
    """
    if norm_bgr is None or norm_bgr.size == 0:
        return [], []
    h, w = norm_bgr.shape[:2]
    y1, y2 = int(h * 0.22), int(h * 0.64)  # ~158..460 in 1280x720
    roi = norm_bgr[y1:y2, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Enemy HP bars: red/orange/yellow-gold on left half (x < 0.43 * w)
    left_w = int(w * 0.43)
    e_hsv = hsv[:, :left_w]
    e_mask = (
        (((e_hsv[:, :, 0] <= 26) | (e_hsv[:, :, 0] >= 165)) & (e_hsv[:, :, 1] >= 110) & (e_hsv[:, :, 2] >= 110))
    ).astype(np.uint8) * 255
    enemies = _extract_hp_bar_targets(e_mask, x_offset=0, y_offset=y1, min_w=24, max_h=16, reverse_x=True)

    # Ally HP bars: green on right half (x in 0.42*w .. 0.85*w)
    ax1, ax2 = int(w * 0.42), int(w * 0.85)
    a_hsv = hsv[:, ax1:ax2]
    a_mask = (
        (a_hsv[:, :, 0] >= 35) & (a_hsv[:, :, 0] <= 90) & (a_hsv[:, :, 1] >= 90) & (a_hsv[:, :, 2] >= 100)
    ).astype(np.uint8) * 255
    allies = _extract_hp_bar_targets(a_mask, x_offset=ax1, y_offset=y1, min_w=22, max_h=16, reverse_x=False)
    return enemies, allies


def _extract_hp_bar_targets(
    mask: np.ndarray,
    x_offset: int,
    y_offset: int,
    min_w: int,
    max_h: int,
    reverse_x: bool,
) -> list[tuple[int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts: list[tuple[int, int]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < min_w or ch > max_h or cw < ch * 2.2:
            continue
        cx = x_offset + x + cw // 2
        cy = min(700, y_offset + y + ch + 45)
        pts.append((cx, cy))
    pts.sort(key=lambda p: p[0], reverse=reverse_x)
    return pts

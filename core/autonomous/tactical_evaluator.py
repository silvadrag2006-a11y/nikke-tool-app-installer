"""Tactical Evaluator: Calculate, Proportion, Risk, Predict + Afflatus/Buff/Battle-Intel perception."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .card_battle_ai import BloodtitheState, IncantationCard


@dataclass
class UnitAuraState:
    side: str  # enemy | ally
    xy: tuple[int, int]
    afflatus: str = "unknown"  # beast | plant | star | mineral | spirit | intellect | unknown
    buff_count: int = 0
    debuff_count: int = 0
    has_shield_or_counter: bool = False


@dataclass
class BattleIntelRules:
    prefer_dmg_type: str = ""  # mental | reality | ""
    avoid_counter_attacks: bool = False
    focus_adds_first: bool = False
    heal_reduced: bool = False
    notes: list[str] = field(default_factory=list)


_AFFLATUS_COUNTER: dict[str, str] = {
    "beast": "plant",
    "plant": "star",
    "star": "mineral",
    "mineral": "beast",
    "spirit": "intellect",
    "intellect": "spirit",
}


def afflatus_multiplier(attacker: str, defender: str) -> float:
    a, d = (attacker or "").lower(), (defender or "").lower()
    if a and d and _AFFLATUS_COUNTER.get(a) == d:
        return 1.30
    return 1.0


def _classify_afflatus_patch(patch_bgr: np.ndarray) -> str:
    if patch_bgr is None or patch_bgr.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = hsv[:, :, 1] >= 75
    if int(np.count_nonzero(sat_mask)) < 8:
        return "unknown"
    h_med = float(np.median(hsv[:, :, 0][sat_mask]))
    if h_med <= 10 or h_med >= 165:
        return "beast"
    if 11 <= h_med <= 24:
        return "mineral"
    if 25 <= h_med <= 36:
        return "intellect"
    if 37 <= h_med <= 85:
        return "plant"
    if 86 <= h_med <= 125:
        return "star"
    if 126 <= h_med <= 164:
        return "spirit"
    return "unknown"


def sense_unit_auras(
    norm_bgr: np.ndarray,
    enemy_points: list[tuple[int, int]],
    ally_points: list[tuple[int, int]],
) -> list[UnitAuraState]:
    """Detect Afflatus color and count blue/cyan buffs vs red/purple debuffs above each unit."""
    if norm_bgr is None or norm_bgr.size == 0:
        return []
    h, w = norm_bgr.shape[:2]
    auras: list[UnitAuraState] = []

    for side, pts in (("enemy", enemy_points), ("ally", ally_points)):
        for cx, cy in pts:
            # HP bar sits ~45px above the click center
            bar_y = max(25, cy - 45)
            # Afflatus badge sits just left of HP bar
            ax1, ax2 = max(0, cx - 58), max(1, cx - 34)
            ay1, ay2 = max(0, bar_y - 12), min(h, bar_y + 12)
            aff = _classify_afflatus_patch(norm_bgr[ay1:ay2, ax1:ax2]) if side == "enemy" else "unknown"

            # Buff / Debuff strip above HP bar
            sy1, sy2 = max(0, bar_y - 28), max(1, bar_y - 4)
            sx1, sx2 = max(0, cx - 45), min(w, cx + 45)
            strip = norm_bgr[sy1:sy2, sx1:sx2]
            buffs, debuffs, shield = 0, 0, False
            if strip.size > 0:
                shsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
                blue_m = (shsv[:, :, 0] >= 88) & (shsv[:, :, 0] <= 125) & (shsv[:, :, 1] >= 80) & (shsv[:, :, 2] >= 110)
                red_m = ((shsv[:, :, 0] <= 12) | (shsv[:, :, 0] >= 150)) & (shsv[:, :, 1] >= 90) & (shsv[:, :, 2] >= 100)
                # Count connected blobs roughly as icon count
                b_cnt, _ = cv2.connectedComponents(blue_m.astype(np.uint8))
                r_cnt, _ = cv2.connectedComponents(red_m.astype(np.uint8))
                buffs = max(0, b_cnt - 1)
                debuffs = max(0, r_cnt - 1)
                # White/silver shield bar check
                s_bar = norm_bgr[max(0, bar_y - 4) : min(h, bar_y + 6), max(0, cx - 30) : min(w, cx + 30)]
                if s_bar.size > 0:
                    sg = cv2.cvtColor(s_bar, cv2.COLOR_BGR2HSV)
                    white_ratio = float(np.mean((sg[:, :, 1] < 35) & (sg[:, :, 2] > 210)))
                    shield = white_ratio >= 0.25
            auras.append(UnitAuraState(side, (cx, cy), aff, buffs, debuffs, shield))
    return auras


def parse_battle_intel_rules(ocr_text: str) -> BattleIntelRules:
    """Extract combat constraints from Battle Intel or Prydwen stage-mechanic text."""
    low = (ocr_text or "").lower()
    rules = BattleIntelRules()
    if any(k in low for k in ("mental dmg", "weak to mental", "reality dmg taken -", "mental vulnerability")):
        rules.prefer_dmg_type = "mental"
        rules.notes.append("Ưu tiên Mental DMG")
    elif any(k in low for k in ("reality dmg", "weak to reality", "mental dmg taken -", "reality vulnerability")):
        rules.prefer_dmg_type = "reality"
        rules.notes.append("Ưu tiên Reality DMG")

    if any(k in low for k in ("counter", "riposte", "reflect", "retaliate")):
        rules.avoid_counter_attacks = True
        rules.notes.append("Boss có phản đòn/Counter — hạn chế đánh liều khi HP thấp")
    if any(k in low for k in ("summon", "minion", "subordinate", "defeat all")):
        rules.focus_adds_first = True
        rules.notes.append("Ưu tiên dọn quái phụ trước")
    if any(k in low for k in ("healing reduced", "cannot be healed", "anti-heal")):
        rules.heal_reduced = True
        rules.notes.append("Bị giảm hồi máu")
    return rules


@dataclass(frozen=True)
class TacticalScore:
    slot_index: int
    total_score: float
    calc: float
    proportion: float
    risk: float
    predict: float
    guess: float
    reason: str


class TacticalEvaluator:
    """Evaluates cards using Calculate, Proportion, Risk, Predict, and Guess."""

    def score_card(
        self,
        card: IncantationCard,
        hand: list[IncantationCard],
        team_hp_ratio: float = 1.0,
        bt_state: BloodtitheState | None = None,
        enemy_auras: list[UnitAuraState] | None = None,
        intel_rules: BattleIntelRules | None = None,
    ) -> TacticalScore:
        # 1. CALCULATE: Base value + Afflatus multiplier + Bloodtithe burst
        calc = 1.0 + 0.45 * card.star_rank
        if card.is_ultimate:
            calc += 2.2
        if enemy_auras:
            best_mult = max((afflatus_multiplier(card.afflatus, ea.afflatus) for ea in enemy_auras), default=1.0)
            calc *= best_mult
        if bt_state is not None and card.is_ultimate and (getattr(bt_state, "is_golden_window", False) or bt_state.ratio >= 0.85):
            calc += 2.0

        # 2. PROPORTION: Offensive vs Defensive balance by team HP
        prop = 0.0
        if team_hp_ratio < 0.55 and card.card_type in ("heal", "buff"):
            prop += (0.65 - team_hp_ratio) * 4.5
        elif team_hp_ratio >= 0.75 and card.card_type in ("attack", "buff", "debuff"):
            prop += 0.6
        if intel_rules and intel_rules.heal_reduced and card.card_type == "heal":
            prop -= 1.2

        # 3. RISK & RISK ACCEPTANCE: Avoid suicide HP-drain when low HP, unless Bloodtithe burst / high risk_tolerance justifies accepting risk
        risk = 0.0
        risk_tolerance = 0.35
        if bt_state is not None and (getattr(bt_state, "is_golden_window", False) or bt_state.ratio >= 0.75):
            risk_tolerance = 0.85  # High-reward Bloodtithe window -> accept HP-drain risk!
        elif team_hp_ratio >= 0.65:
            risk_tolerance = 0.65

        is_hp_drain = card.character.lower() in ("semmelweis", "nautika") and card.card_type in ("attack", "buff")
        if is_hp_drain and team_hp_ratio < 0.30:
            # Risk acceptance scales down penalty when Bloodtithe burst window is active
            risk -= 3.5 * (1.0 - 0.55 * risk_tolerance)
        if card.is_ultimate and enemy_auras and all(ea.has_shield_or_counter for ea in enemy_auras):
            risk -= 1.8 * (1.0 - 0.4 * risk_tolerance)
        if intel_rules and intel_rules.avoid_counter_attacks and card.card_type == "attack" and team_hp_ratio < 0.40:
            risk -= 1.2 * (1.0 - 0.5 * risk_tolerance)

        # 4. PREDICT: 1-step lookahead (does playing/merging build Moxie or unlock Blood Domain?)
        pred = 0.0
        same_adjacent = any(
            abs(other.slot_index - card.slot_index) == 1
            and other.character == card.character
            and other.skill_id == card.skill_id
            and other.star_rank == card.star_rank
            and not card.is_ultimate
            for other in hand
        )
        if same_adjacent and card.star_rank < 3:
            pred += 0.9  # Playing middle/adjacent card can trigger auto-merge & +1 Moxie
        if bt_state is not None and not bt_state.buff_ready and card.card_type == "buff":
            pred += 1.4  # Setting up buff before Ultimate burst

        # 5. GUESS: Probabilistic draw/RNG & uncertainty estimate (cycle low-value slot when hand lacks Ult/Heal)
        guess = 0.0
        has_ult = any(c.is_ultimate for c in hand)
        has_heal = any(c.card_type == "heal" for c in hand)
        if not has_ult and not card.is_ultimate and card.star_rank == 1:
            # Cycling a 1-star card gives ~25% chance to draw an Ultimate/pair next slot
            guess += 0.35
        if team_hp_ratio < 0.45 and not has_heal and card.star_rank == 1:
            guess += 0.40  # Cycle fast to fish for a Heal card
        if card.character.startswith("Card") or card.character.startswith("Slot"):
            guess -= 0.15  # Slight uncertainty discount when CV didn't identify character

        total = round(calc + prop + risk + pred + guess, 3)
        reason = f"[Calc={calc:.1f} Prop={prop:+.1f} Risk={risk:+.1f} Pred={pred:+.1f} Guess={guess:+.1f}]"
        return TacticalScore(card.slot_index, total, calc, prop, risk, pred, guess, reason)

"""Incantation card decision engine for Reverse: 1999 turn-based combat."""

from __future__ import annotations

from dataclasses import dataclass

from .team_advisor import AFFLATUS_ADVANTAGE


@dataclass(frozen=True)
class IncantationCard:
    slot_index: int
    character: str
    skill_id: str
    card_type: str  # ultimate | attack | buff | debuff | heal | shield
    star_rank: int = 1  # 1..3 (3 for ultimate as well)
    afflatus: str = ""
    is_ultimate: bool = False


@dataclass(frozen=True)
class PlannedCardAction:
    action_type: str  # play_card | merge_cards
    slots: tuple[int, ...]
    reason: str
    priority: float


@dataclass
class BloodtitheState:
    """Combat state tracker for the Bloodtithe (Nautika / Sentinel / Semmelweis / Rubuska) team."""

    bloodtithe_points: int = 0
    max_bloodtithe: int = 64
    buff_ready: bool = False
    round_num: int = 1
    carry_names: tuple[str, ...] = ("nautika",)
    enabler_names: tuple[str, ...] = ("semmelweis", "sentinel")
    sustain_names: tuple[str, ...] = ("rubuska",)

    @property
    def ratio(self) -> float:
        return min(1.0, max(0.0, self.bloodtithe_points / max(1, self.max_bloodtithe)))

    def is_burst_window(self, team_hp_ratio: float, min_ratio: float = 0.85) -> bool:
        """Return True when Bloodtithe gauge & buffs are ready for Nautika's Ultimate nuke."""
        if self.ratio >= 0.95 and team_hp_ratio >= 0.25:
            return True
        if self.ratio >= min_ratio and self.buff_ready and team_hp_ratio >= 0.30:
            return True
        if self.round_num >= 8 and self.ratio >= 0.60:
            return True
        return False


class CardBattleAI:
    """Heuristic Incantation card planner respecting AP budget, HP safety, and star merges."""

    def __init__(self, low_hp_threshold: float = 0.55) -> None:
        self.low_hp_threshold = low_hp_threshold

    def _card_score(
        self,
        card: IncantationCard,
        team_hp_ratio: float,
        enemy_afflatus: str,
    ) -> float:
        base_weights = {
            "ultimate": 120.0,
            "attack": 50.0,
            "debuff": 44.0,
            "buff": 42.0,
            "heal": 30.0,
            "shield": 28.0,
        }
        score = base_weights.get(card.card_type.lower(), 25.0)
        if card.is_ultimate:
            score = max(score, 120.0)
        score += card.star_rank * 12.0

        if team_hp_ratio < self.low_hp_threshold and card.card_type.lower() in ("heal", "shield"):
            score += 75.0 * (1.0 - team_hp_ratio)

        enemy = enemy_afflatus.strip().lower()
        if enemy and card.card_type.lower() in ("attack", "ultimate"):
            if enemy in AFFLATUS_ADVANTAGE.get(card.afflatus.lower(), set()):
                score += 18.0
        return score

    @staticmethod
    def _find_best_merge_pair(hand: list[IncantationCard]) -> tuple[int, int] | None:
        """Find two identical non-ultimate cards with star_rank < 3 to merge (rank up)."""
        sorted_hand = sorted(hand, key=lambda c: c.slot_index)
        for i in range(len(sorted_hand)):
            a = sorted_hand[i]
            if a.is_ultimate or a.star_rank >= 3:
                continue
            for j in range(i + 1, len(sorted_hand)):
                b = sorted_hand[j]
                if b.is_ultimate or b.star_rank >= 3:
                    continue
                if a.character == b.character and a.skill_id == b.skill_id and a.star_rank == b.star_rank:
                    # Prefer adjacent pairs first (no wasted movement in real game, simplified here).
                    return (a.slot_index, b.slot_index)
        return None

    def plan_turn(
        self,
        hand: list[IncantationCard],
        action_points: int = 3,
        team_hp_ratio: float = 1.0,
        enemy_afflatus: str = "",
        prefer_merge: bool = True,
    ) -> list[PlannedCardAction]:
        """Select up to `action_points` actions (play or merge) for the current turn."""
        if not hand or action_points <= 0:
            return []

        remaining_ap = action_points
        available = list(hand)
        actions: list[PlannedCardAction] = []

        # 1. Always fire ready Ultimates first if AP allows.
        ultimates = sorted(
            [c for c in available if c.is_ultimate or c.card_type.lower() == "ultimate"],
            key=lambda c: self._card_score(c, team_hp_ratio, enemy_afflatus),
            reverse=True,
        )
        for ult in ultimates:
            if remaining_ap <= 0:
                break
            actions.append(
                PlannedCardAction(
                    action_type="play_card",
                    slots=(ult.slot_index,),
                    reason=f"Cast Ultimate ({ult.character})",
                    priority=self._card_score(ult, team_hp_ratio, enemy_afflatus),
                )
            )
            available.remove(ult)
            remaining_ap -= 1

        # 2. If team HP is healthy and we have >= 2 AP left, consider one rank-up merge.
        if prefer_merge and remaining_ap >= 2 and team_hp_ratio >= self.low_hp_threshold:
            pair = self._find_best_merge_pair(available)
            if pair is not None:
                a_slot, b_slot = pair
                a_card = next(c for c in available if c.slot_index == a_slot)
                b_card = next(c for c in available if c.slot_index == b_slot)
                actions.append(
                    PlannedCardAction(
                        action_type="merge_cards",
                        slots=(a_slot, b_slot),
                        reason=f"Merge {a_card.character} {a_card.skill_id} (★{a_card.star_rank} -> ★{a_card.star_rank + 1})",
                        priority=68.0,
                    )
                )
                available.remove(a_card)
                available.remove(b_card)
                remaining_ap -= 1

        # 3. Fill remaining AP with highest-scoring playable cards.
        available.sort(
            key=lambda c: self._card_score(c, team_hp_ratio, enemy_afflatus),
            reverse=True,
        )
        for card in available:
            if remaining_ap <= 0:
                break
            score = self._card_score(card, team_hp_ratio, enemy_afflatus)
            actions.append(
                PlannedCardAction(
                    action_type="play_card",
                    slots=(card.slot_index,),
                    reason=f"Play {card.character} {card.card_type} ★{card.star_rank}",
                    priority=round(score, 2),
                )
            )
            remaining_ap -= 1

        return actions

    def plan_bloodtithe_turn(
        self,
        hand: list[IncantationCard],
        action_points: int = 3,
        team_hp_ratio: float = 1.0,
        enemy_afflatus: str = "",
        state: BloodtitheState | None = None,
    ) -> list[PlannedCardAction]:
        """Bloodtithe-aware planner: holds Carry Ultimate until Blood Chalice & buffs peak."""
        if not hand or action_points <= 0:
            return []

        st = state or BloodtitheState()
        remaining_ap = action_points
        available = list(hand)
        actions: list[PlannedCardAction] = []

        def _is_carry(c: IncantationCard) -> bool:
            return c.character.strip().lower() in st.carry_names

        def _is_sustain(c: IncantationCard) -> bool:
            return c.character.strip().lower() in st.sustain_names

        def _is_ult(c: IncantationCard) -> bool:
            return c.is_ultimate or c.card_type.lower() == "ultimate"

        carry_ults = [c for c in available if _is_ult(c) and _is_carry(c)]
        support_ults = [c for c in available if _is_ult(c) and not _is_carry(c)]

        # Check if we can activate a buff this turn before bursting
        has_buff_in_hand = any(c.card_type.lower() in ("buff", "debuff") for c in available)
        burst_now = st.is_burst_window(team_hp_ratio) or (
            st.ratio >= 0.85 and has_buff_in_hand and remaining_ap >= 2 and team_hp_ratio >= 0.30
        )

        # 1. Critical sustain first if HP is dangerously low (< 45%)
        if team_hp_ratio < 0.45:
            heals = sorted(
                [c for c in available if c.card_type.lower() in ("heal", "shield") or (_is_sustain(c) and _is_ult(c))],
                key=lambda c: c.star_rank + (2 if _is_ult(c) else 0),
                reverse=True,
            )
            if heals and remaining_ap > 0:
                h = heals[0]
                actions.append(
                    PlannedCardAction(
                        action_type="play_card",
                        slots=(h.slot_index,),
                        reason=f"[Bloodtithe] Cứu máu khẩn cấp ({team_hp_ratio:.0%}) bằng {h.character}",
                        priority=130.0,
                    )
                )
                available.remove(h)
                remaining_ap -= 1

        # 2. Golden Burst Window: Buff/Enabler first -> Carry Ultimate!
        if burst_now and carry_ults and remaining_ap > 0:
            if not st.buff_ready and remaining_ap >= 2:
                buffs = [
                    c
                    for c in available
                    if (c.card_type.lower() in ("buff", "debuff") or (not _is_carry(c) and not _is_sustain(c) and _is_ult(c)))
                ]
                if buffs:
                    b = max(buffs, key=lambda c: c.star_rank + (2 if _is_ult(c) else 0))
                    actions.append(
                        PlannedCardAction(
                            action_type="play_card",
                            slots=(b.slot_index,),
                            reason=f"[Bloodtithe] Kích buff {b.character} trước khi xả Ulti",
                            priority=125.0,
                        )
                    )
                    available.remove(b)
                    remaining_ap -= 1

            for cu in carry_ults:
                if remaining_ap <= 0:
                    break
                actions.append(
                    PlannedCardAction(
                        action_type="play_card",
                        slots=(cu.slot_index,),
                        reason=f"🌟 GOLDEN BURST ({st.bloodtithe_points}/{st.max_bloodtithe}): Xả Ulti {cu.character}!",
                        priority=140.0,
                    )
                )
                available.remove(cu)
                remaining_ap -= 1

        # 3. Charge Phase: hold Carry Ultimates! Play support Ult/buffs, merge, and HP-loss attacks.
        held_carry_ults = [c for c in available if _is_ult(c) and _is_carry(c)]
        playable = [c for c in available if c not in held_carry_ults]

        # Fire enabler/support Ults (e.g. Semmelweis array) when not wasting Rubuska overheal
        for su in support_ults:
            if su not in playable or remaining_ap <= 0:
                continue
            if _is_sustain(su) and team_hp_ratio >= 0.72 and not burst_now:
                continue
            actions.append(
                PlannedCardAction(
                    action_type="play_card",
                    slots=(su.slot_index,),
                    reason=f"[Bloodtithe] Bật Ulti hỗ trợ {su.character} (giữ Ulti Carry {st.bloodtithe_points}/{st.max_bloodtithe})",
                    priority=95.0,
                )
            )
            playable.remove(su)
            remaining_ap -= 1

        # Merge identical 1-star cards to build Moxie & rank-up during charge phase
        if not burst_now and remaining_ap >= 2 and team_hp_ratio >= 0.45:
            pair = self._find_best_merge_pair(playable)
            if pair is not None:
                a_slot, b_slot = pair
                a_card = next(c for c in playable if c.slot_index == a_slot)
                b_card = next(c for c in playable if c.slot_index == b_slot)
                actions.append(
                    PlannedCardAction(
                        action_type="merge_cards",
                        slots=(a_slot, b_slot),
                        reason=f"[Bloodtithe] Ghép thẻ tích Moxie & giữ Ulti ({st.bloodtithe_points}/{st.max_bloodtithe})",
                        priority=75.0,
                    )
                )
                playable.remove(a_card)
                playable.remove(b_card)
                remaining_ap -= 1

        def _bloodtithe_score(c: IncantationCard) -> float:
            ct = c.card_type.lower()
            # Suppress overhealing when HP >= 70% so Bloodtithe charges faster
            if ct in ("heal", "shield") and team_hp_ratio >= 0.70:
                return 5.0
            base = self._card_score(c, team_hp_ratio, enemy_afflatus)
            if ct in ("buff", "debuff"):
                base += 20.0
            if ct == "attack":
                base += 12.0
            return base

        for card in sorted(playable, key=_bloodtithe_score, reverse=True):
            if remaining_ap <= 0:
                break
            actions.append(
                PlannedCardAction(
                    action_type="play_card",
                    slots=(card.slot_index,),
                    reason=f"[Bloodtithe] Nạp Huyết Tế ({st.bloodtithe_points}/{st.max_bloodtithe}): {card.character} {card.card_type} ★{card.star_rank}",
                    priority=round(_bloodtithe_score(card), 2),
                )
            )
            remaining_ap -= 1

        return actions

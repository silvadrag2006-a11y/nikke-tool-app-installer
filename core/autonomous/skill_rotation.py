"""Skill-knowledge-driven turn rotation solver for Reverse: 1999 (Bloodtithe & RNG hands)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .card_battle_ai import BloodtitheState, IncantationCard, PlannedCardAction
from .team_advisor import AFFLATUS_ADVANTAGE

DEFAULT_SKILLS_PATH = (
    Path(__file__).resolve().parents[2]
    / "games"
    / "reverse_1999"
    / "knowledge"
    / "bloodtithe_skills.json"
)


@dataclass(frozen=True)
class SkillSpec:
    name: str
    card_type: str
    bloodtithe_gain: int = 0
    self_hp_cost: float = 0.0
    team_hp_cost: float = 0.0
    heal_pct: float = 0.0
    suppress_above_hp: float = 1.0
    base_damage: float = 35.0
    scales_with_bloodtithe: bool = False
    grants_buff: bool = False
    grants_array: bool = False
    grants_ult_buff: bool = False
    is_carry_ult: bool = False
    requires_bloodtithe: int = 0


def load_skill_knowledge(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_SKILLS_PATH
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    return {"max_bloodtithe": 64, "burst_threshold": 54, "characters": {}}


def resolve_skill_spec(card: IncantationCard, kb: dict[str, Any]) -> SkillSpec:
    """Resolve exact skill metadata by (character, skill_id) or fallback to (character, card_type)."""
    chars = kb.get("characters") or {}
    c_entry = chars.get(card.character.strip().lower()) or {}
    skills: dict[str, Any] = c_entry.get("skills") or {}

    is_ult = card.is_ultimate or card.card_type.lower() == "ultimate"
    sid = card.skill_id.strip().lower()
    raw = None if is_ult else skills.get(sid)
    if raw is None:
        # Fallback match by card_type (or ultimate)
        want_type = "ultimate" if is_ult else card.card_type.lower()
        for sk in skills.values():
            if str(sk.get("card_type", "")).lower() == want_type:
                raw = sk
                break

    if isinstance(raw, dict):
        return SkillSpec(
            name=str(raw.get("name", card.skill_id)),
            card_type=str(raw.get("card_type", card.card_type)),
            bloodtithe_gain=int(raw.get("bloodtithe_gain", 0) or 0),
            self_hp_cost=float(raw.get("self_hp_cost", 0.0) or 0.0),
            team_hp_cost=float(raw.get("team_hp_cost", 0.0) or 0.0),
            heal_pct=float(raw.get("heal_pct", 0.0) or 0.0),
            suppress_above_hp=float(raw.get("suppress_above_hp", 1.0) or 1.0),
            base_damage=float(raw.get("base_damage", 35.0) or 35.0),
            scales_with_bloodtithe=bool(raw.get("scales_with_bloodtithe", False)),
            grants_buff=bool(raw.get("grants_buff", False)),
            grants_array=bool(raw.get("grants_array", False)),
            grants_ult_buff=bool(raw.get("grants_ult_buff", False)),
            is_carry_ult=bool(raw.get("is_carry_ult", False)),
            requires_bloodtithe=int(raw.get("requires_bloodtithe", 0) or 0),
        )

    is_ult = card.is_ultimate or card.card_type.lower() == "ultimate"
    is_carry = card.character.strip().lower() == "nautika" and is_ult
    return SkillSpec(
        name=f"{card.character} {card.card_type}",
        card_type="ultimate" if is_ult else card.card_type.lower(),
        bloodtithe_gain=8 if card.card_type.lower() in ("buff", "attack") else 0,
        base_damage=120.0 if is_ult else 42.0,
        grants_buff=card.card_type.lower() in ("buff", "debuff"),
        is_carry_ult=is_carry,
        requires_bloodtithe=54 if is_carry else 0,
    )


def solve_bloodtithe_rotation(
    hand: list[IncantationCard],
    action_points: int = 3,
    team_hp_ratio: float = 1.0,
    enemy_afflatus: str = "",
    state: BloodtitheState | None = None,
    skill_kb: dict[str, Any] | None = None,
) -> list[PlannedCardAction]:
    """Search for the highest-EV turn rotation given any random hand & Bloodtithe state."""
    if not hand or action_points <= 0:
        return []

    kb = skill_kb or load_skill_knowledge()
    st = state or BloodtitheState()
    max_bt = int(kb.get("max_bloodtithe", st.max_bloodtithe) or 64)
    burst_thr = int(kb.get("burst_threshold", 54) or 54)
    enemy = enemy_afflatus.strip().lower()

    specs = {c.slot_index: resolve_skill_spec(c, kb) for c in hand}
    star_mult = {1: 1.0, 2: 1.35, 3: 1.75}

    best_score = -1e9
    best_plan: list[PlannedCardAction] = []

    def _eval_step(
        card: IncantationCard,
        bt: int,
        hp: float,
        buff_on: bool,
        array_on: bool,
    ) -> tuple[float, int, float, bool, bool, str]:
        sp = specs[card.slot_index]
        sm = star_mult.get(card.star_rank, 1.0)

        # Carry Ultimate gating: hold until burst threshold or late round
        if sp.is_carry_ult:
            req = sp.requires_bloodtithe or burst_thr
            ready = (bt >= req and (buff_on or array_on or bt >= int(max_bt * 0.94))) or (
                st.round_num >= 8 and bt >= int(max_bt * 0.60)
            )
            if not ready:
                return -500.0, bt, hp, buff_on, array_on, f"[Bloodtithe] Giữ Ulti {card.character} ({bt}/{max_bt})"
            bt_scale = 1.0 + 0.70 * (bt / max(1, max_bt))
            synergy = (1.35 if buff_on else 1.0) * (1.20 if array_on else 1.0)
            aff_bonus = 1.15 if (enemy and enemy in AFFLATUS_ADVANTAGE.get(card.afflatus.lower(), set())) else 1.0
            score = sp.base_damage * bt_scale * synergy * aff_bonus
            return (
                score,
                0,
                hp,
                buff_on,
                array_on,
                f"🌟 GOLDEN BURST ({bt}/{max_bt}): Xả Ulti {card.character} ({sp.name})!",
            )

        score = 0.0
        new_hp = max(0.05, min(1.0, hp - sp.self_hp_cost * 0.4 - sp.team_hp_cost + sp.heal_pct))
        new_bt = min(max_bt, bt + round(sp.bloodtithe_gain * (1.0 + 0.15 * (card.star_rank - 1))))

        # Heal / Sustain evaluation
        if sp.heal_pct > 0 and sp.card_type == "heal":
            if hp < 0.45:
                score += 145.0 * (1.0 - hp)
            elif hp < sp.suppress_above_hp:
                score += 38.0 * (sp.suppress_above_hp - hp) / max(0.05, sp.suppress_above_hp - 0.45)
            else:
                score -= 28.0  # Avoid overhealing when HP is already healthy
        elif sp.heal_pct > 0 and sp.card_type == "ultimate":
            # Rubuska Ult: valuable when HP < 0.68 or as ult-buff before Carry Ult
            score += 75.0 if hp < 0.68 else 32.0

        # Buff / Array activation value (huge when not yet active!)
        new_buff = buff_on or sp.grants_buff or sp.grants_ult_buff
        new_array = array_on or sp.grants_array
        if sp.grants_array and not array_on:
            score += 88.0
        elif (sp.grants_buff or sp.grants_ult_buff) and not buff_on:
            score += 62.0
        elif sp.grants_buff or sp.grants_array:
            score += 18.0

        # Bloodtithe charge value (higher when below burst threshold)
        if bt < burst_thr and new_bt > bt:
            score += (new_bt - bt) * 3.2
            if bt < burst_thr <= new_bt:
                score += 45.0  # Crossed the burst threshold this step!

        # Damage value with current active buff/array synergy
        bt_dmg_mult = (1.0 + 0.35 * (bt / max(1, max_bt))) if sp.scales_with_bloodtithe else 1.0
        syn_mult = (1.22 if buff_on else 1.0) * (1.15 if array_on else 1.0)
        aff_mult = 1.15 if (enemy and enemy in AFFLATUS_ADVANTAGE.get(card.afflatus.lower(), set())) else 1.0
        score += sp.base_damage * sm * bt_dmg_mult * syn_mult * aff_mult * 0.65

        # Survival guard against self-damage before healing when HP is critical
        if hp < 0.45 and (sp.team_hp_cost > 0 or sp.self_hp_cost > 0) and sp.heal_pct == 0:
            score -= 60.0
        if new_hp < 0.18 and sp.heal_pct == 0:
            score -= 180.0

        reason = f"[Bloodtithe] {card.character}: {sp.name} ★{card.star_rank} ({bt}→{new_bt}/{max_bt})"
        return score, new_bt, new_hp, new_buff, new_array, reason

    # Pre-find all valid merge pairs (1★/2★ identical cards)
    merge_pairs: list[tuple[int, int]] = []
    sorted_hand = sorted(hand, key=lambda c: c.slot_index)
    for i in range(len(sorted_hand)):
        a = sorted_hand[i]
        if a.is_ultimate or a.star_rank >= 3:
            continue
        for j in range(i + 1, len(sorted_hand)):
            b = sorted_hand[j]
            if not b.is_ultimate and b.star_rank == a.star_rank and a.character == b.character and a.skill_id == b.skill_id:
                merge_pairs.append((a.slot_index, b.slot_index))

    def _search(
        rem_cards: tuple[IncantationCard, ...],
        rem_ap: int,
        bt: int,
        hp: float,
        buff_on: bool,
        array_on: bool,
        cur_score: float,
        cur_plan: list[PlannedCardAction],
        merged_used: bool,
    ) -> None:
        nonlocal best_score, best_plan
        if rem_ap == 0 or not rem_cards:
            if cur_score > best_score:
                best_score = cur_score
                best_plan = list(cur_plan)
            return

        # Option 1: Play any remaining card
        for idx, card in enumerate(rem_cards):
            sc, nbt, nhp, nbuf, narr, rsn = _eval_step(card, bt, hp, buff_on, array_on)
            if sc <= -400.0:
                continue  # Never pick held Carry Ult
            nxt_cards = rem_cards[:idx] + rem_cards[idx + 1 :]
            cur_plan.append(
                PlannedCardAction(
                    action_type="play_card",
                    slots=(card.slot_index,),
                    reason=rsn,
                    priority=round(sc, 2),
                )
            )
            _search(nxt_cards, rem_ap - 1, nbt, nhp, nbuf, narr, cur_score + sc, cur_plan, merged_used)
            cur_plan.pop()

        # Option 2: Merge an identical pair (builds +1 Moxie & upgrades star rank)
        if not merged_used and hp >= 0.40:
            rem_by_slot = {c.slot_index: c for c in rem_cards}
            for s1, s2 in merge_pairs[:3]:
                if s1 in rem_by_slot and s2 in rem_by_slot:
                    c1 = rem_by_slot[s1]
                    m_score = 42.0 + (12.0 if c1.character.lower() in ("nautika", "semmelweis") else 0.0)
                    # Holding burst -> merging to build Moxie is extra valuable
                    if bt < burst_thr:
                        m_score += 14.0
                    upgraded = IncantationCard(
                        slot_index=c1.slot_index,
                        character=c1.character,
                        skill_id=c1.skill_id,
                        card_type=c1.card_type,
                        star_rank=min(3, c1.star_rank + 1),
                        afflatus=c1.afflatus,
                        is_ultimate=c1.is_ultimate,
                    )
                    nxt_cards = tuple(
                        upgraded if c.slot_index == s1 else c
                        for c in rem_cards
                        if c.slot_index != s2
                    )
                    cur_plan.append(
                        PlannedCardAction(
                            action_type="merge_cards",
                            slots=(s1, s2),
                            reason=f"[Bloodtithe] Ghép {c1.character} {c1.skill_id} (★{c1.star_rank}→★{c1.star_rank + 1}) lấy Moxie",
                            priority=round(m_score, 2),
                        )
                    )
                    _search(nxt_cards, rem_ap - 1, bt, hp, buff_on, array_on, cur_score + m_score, cur_plan, True)
                    cur_plan.pop()

        # Allow ending turn early if only held Carry Ultimates remain
        if cur_plan and cur_score > best_score:
            best_score = cur_score
            best_plan = list(cur_plan)

    _search(
        tuple(hand),
        min(action_points, 4),
        st.bloodtithe_points,
        team_hp_ratio,
        st.buff_ready,
        False,
        0.0,
        [],
        False,
    )
    return best_plan

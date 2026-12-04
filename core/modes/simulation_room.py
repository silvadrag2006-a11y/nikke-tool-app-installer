"""Simulation Room State Machine & Dynamic Buff Scoring Engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class BuffCard:
    """Represents a Legacy Buff card (offered or currently owned)."""

    index: int
    tier: str  # "SSR", "SR", "R", "UNKNOWN"
    description: str
    click_xy: tuple[int, int] = (0, 0)
    ocr_confidence: float = 1.0


@dataclass(frozen=True)
class SimNode:
    """Represents a selectable node in Simulation Room."""

    index: int
    node_type: str  # "cure", "non_combat", "normal", "hard", "boss"
    quick_battle_available: bool = False
    click_xy: tuple[int, int] = (640, 360)


class BuffScorer:
    """Scores Legacy Buff cards and decides Replace vs Skip when inventory is full (8/8)."""

    def __init__(self, config_data: dict[str, Any]) -> None:
        self.cfg = config_data

    @classmethod
    def from_file(cls, path: Path) -> "BuffScorer":
        with path.open("r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def _detect_stat_key(self, description: str) -> tuple[str | None, str]:
        desc_l = description.lower()
        for stat_key, info in self.cfg.get("stat_weights", {}).items():
            for kw in info.get("keywords", []):
                if kw.lower() in desc_l:
                    return stat_key, info.get("category", "utility")
        return None, "utility"

    def score_buff(
        self,
        card: BuffCard,
        owned_buffs: list[BuffCard],
        squad_weapons: list[str] | None = None,
        squad_hp_percent: float = 100.0,
        remaining_nodes_to_boss: int = 5,
    ) -> float:
        """Compute dynamic score: W_base + EffectiveStatScore * Situation + W_synergy - P_conflict."""
        tier_scores = self.cfg.get("tier_base_scores", {})
        w_base = float(tier_scores.get(card.tier.upper(), tier_scores.get("UNKNOWN", 10)))

        stat_key, category = self._detect_stat_key(card.description)
        w_stat = 0.0
        if stat_key:
            stat_cfg = self.cfg["stat_weights"][stat_key]
            base_stat = float(stat_cfg["base_score"])
            penalty = float(stat_cfg.get("stacking_penalty", 0.0))
            owned_same_count = sum(
                1 for b in owned_buffs if self._detect_stat_key(b.description)[0] == stat_key
            )
            w_stat = base_stat * ((1.0 - penalty) ** owned_same_count)

        # Situational multipliers on W_stat
        sit = self.cfg.get("situational_modifiers", {})
        low_hp_cfg = sit.get("low_squad_hp", {})
        if squad_hp_percent <= float(low_hp_cfg.get("hp_threshold_percent", 65)):
            w_stat *= float(low_hp_cfg.get("category_multipliers", {}).get(category, 1.0))

        pre_boss_cfg = sit.get("pre_boss_stage", {})
        if remaining_nodes_to_boss <= int(pre_boss_cfg.get("remaining_nodes_to_boss_lte", 2)):
            w_stat *= float(pre_boss_cfg.get("category_multipliers", {}).get(category, 1.0))

        # Squad synergy & incompatibility penalty
        w_synergy = 0.0
        p_conflict = 0.0
        weapons = [w.upper() for w in (squad_weapons or [])]
        desc_l = card.description.lower()
        for syn in self.cfg.get("squad_synergies", []):
            matches = sum(1 for w in weapons if w in syn.get("trigger_tags", []))
            if matches >= int(syn.get("min_matching_units", 2)):
                if stat_key and stat_key in syn.get("bonus_by_stat", {}):
                    w_synergy += float(syn["bonus_by_stat"][stat_key])
                for inc_kw in syn.get("incompatible_keywords", []):
                    if inc_kw.lower() in desc_l:
                        p_conflict += abs(float(sit.get("incompatible_penalty", -35)))
                        break

        return w_base + w_stat + w_synergy - p_conflict

    def choose_buff_action(
        self,
        offered: list[BuffCard],
        owned: list[BuffCard],
        squad_weapons: list[str] | None = None,
        squad_hp_percent: float = 100.0,
        remaining_nodes_to_boss: int = 5,
        ocr_min_conf: float = 0.6,
    ) -> tuple[str, int | None]:
        """
        Decide buff action:
        - Returns ("PICK", offered_index) when inventory < max_buff_slots.
        - Returns ("REPLACE", replace_owned_index) or ("SKIP", None) when inventory == max_buff_slots.
        """
        inv_cfg = self.cfg.get("inventory_management", {})
        max_slots = int(inv_cfg.get("max_buff_slots", 8))

        if not offered:
            return "SKIP", None

        # Fallback if OCR uncertain on offered cards
        if all(c.ocr_confidence < ocr_min_conf for c in offered):
            if len(owned) >= max_slots:
                return "SKIP", None
            tier_rank = {"SSR": 3, "SR": 2, "R": 1, "UNKNOWN": 0}
            best_visual = max(offered, key=lambda c: tier_rank.get(c.tier.upper(), 0))
            return "PICK", best_visual.index

        scored_offered = [
            (
                c,
                self.score_buff(c, owned, squad_weapons, squad_hp_percent, remaining_nodes_to_boss),
            )
            for c in offered
        ]
        best_new, best_new_score = max(scored_offered, key=lambda pair: pair[1])

        if len(owned) < max_slots:
            return "PICK", best_new.index

        # Full inventory (8/8): evaluate Replace vs Skip
        rep_rules = inv_cfg.get("replace_rules", {})
        protected_keys = set(rep_rules.get("never_replace_stat_keys", []))
        min_delta = float(rep_rules.get("min_score_delta_to_replace", 12.0))

        replaceable = [
            o for o in owned if self._detect_stat_key(o.description)[0] not in protected_keys
        ]
        if not replaceable:
            return "SKIP", None

        scored_owned = [
            (
                o,
                self.score_buff(o, owned, squad_weapons, squad_hp_percent, remaining_nodes_to_boss),
            )
            for o in replaceable
        ]
        worst_owned, worst_owned_score = min(scored_owned, key=lambda pair: pair[1])

        if (best_new_score - worst_owned_score) >= min_delta:
            return "REPLACE", worst_owned.index
        return "SKIP", None


@dataclass(frozen=True)
class SimRoomSnapshot:
    phase: str  # "DIFFICULTY_SELECT", "NODE_SELECTION", "COMBAT", "BUFF_REWARD_PICK", "SIM_COMPLETED"
    nodes: tuple[SimNode, ...] = ()
    offered_buffs: tuple[BuffCard, ...] = ()
    owned_buffs: tuple[BuffCard, ...] = ()
    squad_hp_percent: float = 100.0
    missing_burst_unit: bool = False
    remaining_nodes_to_boss: int = 4
    difficulty_start_xy: tuple[int, int] = (960, 620)
    quick_battle_xy: tuple[int, int] = (760, 620)
    skip_buff_xy: tuple[int, int] = (640, 650)
    end_sim_xy: tuple[int, int] = (180, 650)


class SimulationRoomFSM(BaseStateMachine):
    """Automates Simulation Room node routing, Quick Battle, Cure/Revive & Buff scoring."""

    mode_name = "simulation_room"

    def __init__(
        self,
        ctx: BotContext,
        scorer: BuffScorer,
        screen_reader: Callable[[np.ndarray], SimRoomSnapshot],
        squad_weapons: list[str] | None = None,
        prefer_quick_battle: bool = True,
    ) -> None:
        super().__init__(ctx, initial_state="DIFFICULTY_SELECT")
        self.scorer = scorer
        self.screen_reader = screen_reader
        self.squad_weapons = squad_weapons or []
        self.prefer_quick_battle = prefer_quick_battle

    @staticmethod
    def choose_node(
        nodes: list[SimNode],
        squad_hp_percent: float,
        missing_burst_unit: bool,
    ) -> SimNode | None:
        if not nodes:
            return None
        if missing_burst_unit or squad_hp_percent < 65.0:
            cures = [n for n in nodes if n.node_type == "cure"]
            if cures:
                return cures[0]
        priority = {"normal": 0, "non_combat": 1, "cure": 2, "hard": 3, "boss": 4}
        return min(nodes, key=lambda n: priority.get(n.node_type, 9))

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)

        if snap.phase == "SIM_COMPLETED":
            return StateStepResult("SIM_COMPLETED", MachineStatus.COMPLETED, "sim_completed")

        if state == "DIFFICULTY_SELECT":
            self.ctx.input_ctrl.click(
                *snap.difficulty_start_xy,
                target="sim_start_highest_difficulty",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("NODE_SELECTION", MachineStatus.CONTINUE, "start_sim_sector")

        if state == "NODE_SELECTION":
            if snap.missing_burst_unit and not any(n.node_type == "cure" for n in snap.nodes):
                self.ctx.input_ctrl.click(
                    *snap.end_sim_xy,
                    target="sim_end_due_to_wipe",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("SIM_COMPLETED", MachineStatus.DEFERRED, "end_sim_wipe")

            chosen = self.choose_node(list(snap.nodes), snap.squad_hp_percent, snap.missing_burst_unit)
            if chosen is None:
                return StateStepResult("NODE_SELECTION", MachineStatus.CONTINUE, "wait_nodes")

            self.ctx.input_ctrl.click(
                *chosen.click_xy,
                target=f"sim_node_{chosen.node_type}",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            if self.prefer_quick_battle and chosen.quick_battle_available:
                self.ctx.input_ctrl.click(
                    *snap.quick_battle_xy,
                    target="sim_quick_battle",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
                return StateStepResult("BUFF_REWARD_PICK", MachineStatus.CONTINUE, "sim_quick_battle")

            next_st = "BOSS_STAGE" if chosen.node_type == "boss" else "COMBAT"
            return StateStepResult(next_st, MachineStatus.CONTINUE, f"enter_node:{chosen.node_type}")

        if state in ("COMBAT", "BOSS_STAGE"):
            if snap.phase == "BUFF_REWARD_PICK":
                return StateStepResult("BUFF_REWARD_PICK", MachineStatus.CONTINUE, "combat_to_buff_pick")
            return StateStepResult(state, MachineStatus.CONTINUE, "wait_sim_combat")

        if state == "BUFF_REWARD_PICK":
            action, target_idx = self.scorer.choose_buff_action(
                offered=list(snap.offered_buffs),
                owned=list(snap.owned_buffs),
                squad_weapons=self.squad_weapons,
                squad_hp_percent=snap.squad_hp_percent,
                remaining_nodes_to_boss=snap.remaining_nodes_to_boss,
            )
            if action == "PICK" and target_idx is not None:
                card = next(c for c in snap.offered_buffs if c.index == target_idx)
                self.ctx.input_ctrl.click(
                    *card.click_xy,
                    target=f"sim_pick_buff_{target_idx}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            elif action == "REPLACE" and target_idx is not None:
                owned_card = next(c for c in snap.owned_buffs if c.index == target_idx)
                self.ctx.input_ctrl.click(
                    *owned_card.click_xy,
                    target=f"sim_replace_buff_{target_idx}",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            else:
                self.ctx.input_ctrl.click(
                    *snap.skip_buff_xy,
                    target="sim_skip_buff",
                    hwnd=self.ctx.hwnd,
                    client_origin=self.ctx.client_origin,
                    client_size=self.ctx.client_size,
                )
            return StateStepResult("NODE_SELECTION", MachineStatus.CONTINUE, f"buff_{action.lower()}:{target_idx}")

        return StateStepResult("SIM_COMPLETED", MachineStatus.COMPLETED, "sim_done")

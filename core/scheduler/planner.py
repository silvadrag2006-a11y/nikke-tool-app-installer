"""Priority Task Queue, Red-Dot Triage & DAG Dependency Yield Planner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class RedDotCategory(str, Enum):
    URGENT_YIELD = "URGENT_YIELD"  # Outpost, Special Arena, Mail, Dispatch
    POWER_SPIKE = "POWER_SPIKE"    # Nikke level up, Recycling Room, Academy, Inventory
    BATCH_CLAIM = "BATCH_CLAIM"    # Missions, Event Pass
    IGNORE_RED_DOT = "IGNORE_RED_DOT"  # Cash Shop, Gacha


RED_DOT_CLASSIFICATION: dict[str, RedDotCategory] = {
    "outpost": RedDotCategory.URGENT_YIELD,
    "special_arena": RedDotCategory.URGENT_YIELD,
    "mail": RedDotCategory.URGENT_YIELD,
    "dispatch": RedDotCategory.URGENT_YIELD,
    "nikke": RedDotCategory.POWER_SPIKE,
    "academy": RedDotCategory.POWER_SPIKE,
    "inventory": RedDotCategory.POWER_SPIKE,
    "claims": RedDotCategory.BATCH_CLAIM,
    "missions": RedDotCategory.BATCH_CLAIM,
    "cash_shop": RedDotCategory.IGNORE_RED_DOT,
    "gacha": RedDotCategory.IGNORE_RED_DOT,
}


def classify_red_dot(location: str) -> RedDotCategory:
    return RED_DOT_CLASSIFICATION.get(location.lower(), RedDotCategory.IGNORE_RED_DOT)


@dataclass(frozen=True)
class NodeRuntimeState:
    """Dynamic runtime metrics for a node in the dependency graph."""

    status: str = "PENDING"  # PENDING, COMPLETED, DEFERRED, BLOCKED_PROGRESSION, DEFERRED_UNLOCK
    is_locked: bool = False
    efficiency_eta: float = 1.0  # < 1.0 when running at sub-optimal unlocked tier
    fail_risk: float = 0.0       # 0.0 to 1.0
    storage_fill_ratio: float = 0.0
    has_urgent_red_dot: bool = False
    hours_to_reset: float = 12.0


@dataclass(frozen=True)
class PlannedTask:
    mode: str
    score: float
    is_unlock_prerequisite: bool = False
    unlock_budget_minutes: float | None = None
    reason: str = ""


class DependencyPlanner:
    """Computes dynamic priority scores and resolves locked nodes via backward prerequisite tracing."""

    def __init__(self, graph_data: dict[str, Any], beta: float = 1.5, gamma: float = 0.8) -> None:
        self.nodes: dict[str, dict[str, Any]] = graph_data.get("nodes", {})
        self.beta = beta
        self.gamma = gamma

    @classmethod
    def from_file(cls, path: Path) -> "DependencyPlanner":
        with path.open("r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def _urgency(self, node_cfg: dict[str, Any], rt: NodeRuntimeState) -> float:
        urg = 1.0
        if node_cfg.get("daily_reset") and rt.hours_to_reset <= 2.0:
            urg *= 1.75
        if rt.storage_fill_ratio >= 0.85:
            urg *= 1.6
        if rt.has_urgent_red_dot:
            urg *= 1.4
        return urg

    def score_node(
        self,
        mode: str,
        runtime_map: dict[str, NodeRuntimeState],
        feasibility_map: dict[tuple[str, str], float] | None = None,
    ) -> float:
        """
        Score(u) = (DirectYield(u) + UnlockBonus(u)) * Urgency(u) / (EstTime(u) * (1 + beta * FailRisk(u)))
        """
        node_cfg = self.nodes.get(mode)
        if not node_cfg:
            return 0.0
        rt = runtime_map.get(mode, NodeRuntimeState())

        base_yield = float(node_cfg.get("base_yield_value", 10.0))
        direct_yield = base_yield * rt.efficiency_eta

        unlock_bonus = 0.0
        f_map = feasibility_map or {}
        for child in node_cfg.get("unlocks", []):
            child_cfg = self.nodes.get(child)
            if not child_cfg:
                continue
            child_rt = runtime_map.get(child, NodeRuntimeState())
            if child_rt.is_locked or child_rt.efficiency_eta < 1.0:
                delta_yield = float(child_cfg.get("base_yield_value", 0.0)) * (1.0 - child_rt.efficiency_eta if not child_rt.is_locked else 1.0)
                feas = float(f_map.get((mode, child), max(0.0, 1.0 - rt.fail_risk)))
                unlock_bonus += self.gamma * delta_yield * feas

        urgency = self._urgency(node_cfg, rt)
        est_time = max(0.25, float(node_cfg.get("estimated_duration_min", 1.0)))
        denom = est_time * (1.0 + self.beta * max(0.0, min(1.0, rt.fail_risk)))
        return ((direct_yield + unlock_bonus) * urgency) / denom

    def select_next_task(
        self,
        enabled_modes: list[str],
        runtime_map: dict[str, NodeRuntimeState],
        feasibility_map: dict[tuple[str, str], float] | None = None,
        unlock_budget_minutes: float = 15.0,
    ) -> PlannedTask | None:
        """Pick the highest-scoring eligible task, or backtrack to a feasible prerequisite."""
        candidates: list[PlannedTask] = []
        f_map = feasibility_map or {}

        for mode in enabled_modes:
            rt = runtime_map.get(mode, NodeRuntimeState())
            if rt.status in ("COMPLETED", "BLOCKED_PROGRESSION", "FAILED_ERROR", "SAFE_HALTED"):
                continue

            node_cfg = self.nodes.get(mode, {})
            # Backward Prerequisite Resolution when locked or running at sub-optimal tier
            if rt.is_locked or rt.efficiency_eta < 1.0:
                for pre in node_cfg.get("prerequisites", []):
                    parent = pre["node"]
                    parent_rt = runtime_map.get(parent, NodeRuntimeState())
                    feas = float(f_map.get((parent, mode), max(0.0, 1.0 - parent_rt.fail_risk)))
                    if feas >= 0.6 and parent_rt.status not in ("BLOCKED_PROGRESSION", "FAILED_ERROR"):
                        parent_score = self.score_node(parent, runtime_map, f_map)
                        candidates.append(
                            PlannedTask(
                                mode=parent,
                                score=parent_score,
                                is_unlock_prerequisite=True,
                                unlock_budget_minutes=unlock_budget_minutes,
                                reason=f"Unlock/upgrade prerequisite for {mode}",
                            )
                        )
                if rt.is_locked:
                    continue

            score = self.score_node(mode, runtime_map, f_map)
            candidates.append(PlannedTask(mode=mode, score=score, reason="Direct yield"))

        if not candidates:
            return None
        return max(candidates, key=lambda t: t.score)

"""Economy & Priority Planner: Input->Output budgeting & daily farming schedule."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ui_graph import UIGraph


@dataclass(frozen=True)
class ActivitySpec:
    activity_id: str
    display_name: str
    mode_type: str  # auto_farm | semi_auto | manual_or_guided | forbidden
    priority: int
    daily_limit: int  # 0 means unlimited while stamina allows
    cost: dict[str, Any]
    reward: list[str]
    supports_replay: bool = False
    target_screen_id: str = ""

    @property
    def stamina_cost(self) -> int:
        return int(self.cost.get("cellular_activity", 0) or 0)


@dataclass
class PlanStep:
    activity_id: str
    display_name: str
    action_kind: str  # execute_auto | execute_semi_auto | notify_manual
    runs: int
    stamina_spent: int
    score: float
    expected_rewards: list[str]
    reason: str
    navigation_path: list[str] = field(default_factory=list)


@dataclass
class DailyPlan:
    initial_stamina: int
    remaining_stamina: int
    steps: list[PlanStep] = field(default_factory=list)
    reminders: list[PlanStep] = field(default_factory=list)
    blocked_forbidden: list[str] = field(default_factory=list)


class EconomyPlanner:
    """Scores activities by base priority + resource deficits and budgets cellular activity."""

    def __init__(self, activities: dict[str, ActivitySpec]) -> None:
        self.activities = dict(activities)

    @classmethod
    def from_file(cls, path: Path) -> EconomyPlanner:
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        activities: dict[str, ActivitySpec] = {}
        for aid, data in raw.get("activities", {}).items():
            activities[aid] = ActivitySpec(
                activity_id=aid,
                display_name=str(data.get("display_name", aid)),
                mode_type=str(data.get("mode_type", "unknown")),
                priority=int(data.get("priority", 0)),
                daily_limit=int(data.get("daily_limit", 0)),
                cost=dict(data.get("cost", {})),
                reward=[str(r) for r in data.get("reward", [])],
                supports_replay=bool(data.get("supports_replay", False)),
                target_screen_id=str(data.get("target_screen_id", "")),
            )
        return cls(activities)

    def score_activity(
        self,
        spec: ActivitySpec,
        deficits: set[str],
        deficit_bonus: float = 35.0,
    ) -> float:
        score = float(spec.priority)
        matched = [r for r in spec.reward if r.lower() in deficits]
        if matched:
            score += deficit_bonus * len(matched)
        if spec.stamina_cost == 0 and spec.daily_limit > 0:
            score += 20.0
        if spec.supports_replay:
            score += 5.0
        return score

    def _nav_path(self, graph: UIGraph | None, current_screen_id: str, target_screen_id: str) -> list[str]:
        if graph is None or not current_screen_id or not target_screen_id:
            return []
        edges = graph.find_shortest_path(current_screen_id, target_screen_id)
        return [e.target_id for e in edges]

    def build_plan(
        self,
        stamina: int,
        deficits: list[str] | None = None,
        completed_today: dict[str, int] | None = None,
        event_active: bool = False,
        graph: UIGraph | None = None,
        current_screen_id: str = "",
        max_runs_per_farm_task: int = 8,
    ) -> DailyPlan:
        """Build a safe, stamina-budgeted daily execution plan."""
        remaining = max(0, int(stamina))
        deficit_set = {d.strip().lower() for d in (deficits or []) if d.strip()}
        completed = dict(completed_today or {})

        plan = DailyPlan(initial_stamina=remaining, remaining_stamina=remaining)

        scored: list[tuple[float, ActivitySpec]] = []
        for spec in self.activities.values():
            if spec.mode_type == "forbidden":
                plan.blocked_forbidden.append(spec.activity_id)
                continue
            if spec.activity_id == "event_farm_stage" and not event_active:
                continue
            score = self.score_activity(spec, deficit_set)
            scored.append((score, spec))

        # Schedule highest-priority free / semi-auto tasks first, then stamina-consuming farms.
        scored.sort(key=lambda item: (item[1].stamina_cost > 0, -item[0], item[1].activity_id))

        for score, spec in scored:
            done_runs = int(completed.get(spec.activity_id, 0))
            if spec.daily_limit > 0 and done_runs >= spec.daily_limit:
                continue

            if spec.mode_type == "manual_or_guided":
                plan.reminders.append(
                    PlanStep(
                        activity_id=spec.activity_id,
                        display_name=spec.display_name,
                        action_kind="notify_manual",
                        runs=0,
                        stamina_spent=0,
                        score=score,
                        expected_rewards=list(spec.reward),
                        reason="Requires human judgment / puzzle solving (not auto-clicked)",
                        navigation_path=self._nav_path(graph, current_screen_id, spec.target_screen_id),
                    )
                )
                continue

            cost = spec.stamina_cost
            if cost <= 0:
                runs = (spec.daily_limit - done_runs) if spec.daily_limit > 0 else 1
                if runs <= 0:
                    continue
                reason = "Free/daily task"
            else:
                affordable = remaining // cost
                if affordable <= 0:
                    continue
                if spec.daily_limit > 0:
                    runs = min(affordable, spec.daily_limit - done_runs)
                else:
                    runs = min(affordable, max_runs_per_farm_task)
                remaining -= runs * cost
                matched = [r for r in spec.reward if r.lower() in deficit_set]
                reason = (
                    f"Matches deficit ({', '.join(matched)})"
                    if matched
                    else f"Best value ({cost} stamina/run)"
                )

            kind = "execute_auto" if spec.mode_type == "auto_farm" else "execute_semi_auto"
            plan.steps.append(
                PlanStep(
                    activity_id=spec.activity_id,
                    display_name=spec.display_name,
                    action_kind=kind,
                    runs=runs,
                    stamina_spent=runs * max(0, cost),
                    score=score,
                    expected_rewards=list(spec.reward),
                    reason=reason,
                    navigation_path=self._nav_path(graph, current_screen_id, spec.target_screen_id),
                )
            )

        plan.remaining_stamina = remaining
        return plan

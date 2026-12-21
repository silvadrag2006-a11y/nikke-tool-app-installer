"""ML/Expected-Value Character Upgrade Farm Planner backed by Kornblume DB."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .kornblume_db import KornblumeDB

NON_STORY_ITEM_HINTS: dict[str, str] = {
    "sharpodonty": "Resource - Mintage Aesthetics",
    "dust": "Resource - The Poussiere",
    "page of": "Insight stages (Chapter-matched)",
    "scroll of": "Insight stages (Chapter-matched)",
    "tome of": "Insight stages (Chapter-matched)",
    "moment of dissonance": "Artificial Somnambulism / Event Shop",
    "brief cacophony": "Artificial Somnambulism / Event Shop",
    "sonorous knell": "Artificial Somnambulism / Event Shop",
    "casket": "Artificial Somnambulism / Event Shop",
    "key of reverie": "Reveries in the Rain",
    "sprout of reverie": "Reveries in the Rain",
    "seed of insight": "Reveries in the Rain",
}


def _classify_non_stage_source(item_name: str) -> str | None:
    low = item_name.strip().lower()
    for prefix, hint in NON_STORY_ITEM_HINTS.items():
        if prefix in low:
            return hint
    return None


@dataclass
class StageFarmStep:
    stage: str
    category: str
    runs: int
    stamina_per_run: int
    total_stamina: int
    utility_per_stamina: float
    expected_drops: dict[str, float] = field(default_factory=dict)


@dataclass
class CharacterUpgradePlan:
    character: str
    afflatus: str
    rarity: int
    goal_label: str
    materials_required: dict[str, int]
    farmable_deficits: dict[str, int]
    non_stage_items: dict[str, dict[str, Any]]
    craft_suggestions: list[dict[str, Any]]
    stage_plan: list[StageFarmStep]
    total_stamina_needed: int
    residual_deficits: dict[str, float] = field(default_factory=dict)


def compute_upgrade_materials(
    arcanist: dict[str, Any],
    from_insight: int = 0,
    to_insight: int = 3,
    from_resonance: int = 1,
    to_resonance: int = 10,
    include_euphoria: bool = False,
) -> dict[str, int]:
    """Sum exact material requirements for Insight, Resonance, and optional Euphoria."""
    totals: dict[str, int] = {}

    def _add(mats: list[str], qtys: list[int]) -> None:
        for m, q in zip(mats, qtys):
            if m and int(q) > 0:
                totals[str(m)] = totals.get(str(m), 0) + int(q)

    for ins in arcanist.get("Insight", []):
        tier = int(ins.get("Id", 0) or 0)
        if from_insight < tier <= to_insight:
            _add(ins.get("Material", []), ins.get("Quantity", []))

    for res in arcanist.get("Resonance", []):
        lvl = int(res.get("Id", 0) or 0)
        if from_resonance < lvl <= to_resonance:
            _add(res.get("Material", []), res.get("Quantity", []))

    if include_euphoria:
        for euph in arcanist.get("Euphoria", []):
            _add(euph.get("Material", []), euph.get("Quantity", []))

    return totals


def _expand_craft_suggestions(
    db: KornblumeDB,
    deficits: dict[str, float],
    max_depth: int = 2,
) -> list[dict[str, Any]]:
    suggestions: list[dict[str, Any]] = []
    visited: set[str] = set()

    def _walk(item: str, qty: float, depth: int) -> None:
        if depth > max_depth or item in visited or qty <= 0:
            return
        formula = db.get_formula(item)
        if not formula:
            return
        visited.add(item)
        mats = formula.get("Material", [])
        qtys = formula.get("Quantity", [])
        suggestions.append(
            {
                "craft": item,
                "count": int(math.ceil(qty)),
                "ingredients": {str(m): int(q) * int(math.ceil(qty)) for m, q in zip(mats, qtys)},
            }
        )
        for m, q in zip(mats, qtys):
            if str(m).lower() != "sharpodonty":
                _walk(str(m), float(q) * qty, depth + 1)

    for item, qty in list(deficits.items()):
        _walk(item, qty, 0)
    return suggestions


def optimize_stage_plan(
    db: KornblumeDB,
    deficits: dict[str, float],
    max_iterations: int = 40,
    side_drop_weight: float = 0.25,
) -> tuple[list[StageFarmStep], dict[str, float], int]:
    """Greedy Lagrangian / Expected-Value optimizer minimizing stamina across all drops.

    At each step, picks the stage maximizing:
      utility_per_stamina = sum_i(rate(stage, i) * weight(i)) / cost(stage)
    where active deficit items get weight=1.0 and useful secondary crafting drops get
    `side_drop_weight`, mirroring ArkPlanner / Prydwen side-drop efficiency.
    """
    all_stages = db.stage_drop_rates()
    stages = dict(all_stages)
    remaining = {k: float(v) for k, v in deficits.items() if float(v) > 0}
    if not stages or not remaining:
        return ([], remaining, 0)

    # Identify lower-tier crafting ingredients that are valuable side-drops.
    side_items: set[str] = set()
    for item in remaining:
        f = db.get_formula(item)
        if f:
            for m in f.get("Material", []):
                if str(m).lower() != "sharpodonty":
                    side_items.add(str(m))

    runs_by_stage: dict[str, int] = {}
    utility_by_stage: dict[str, float] = {}

    for _ in range(max_iterations):
        active = {k: v for k, v in remaining.items() if v > 0.05}
        if not active:
            break

        best_stage = ""
        best_util = 0.0
        best_primary = ""
        for sname, sinfo in stages.items():
            rates = sinfo["rates"]
            cost = sinfo["cost"]
            util = 0.0
            top_item = ""
            top_contrib = 0.0
            for item, rate in rates.items():
                if item in active:
                    # Cap credit at remaining need so we don't over-farm a nearly-finished item.
                    contrib = min(rate, active[item]) * 1.0
                    util += contrib
                    if contrib > top_contrib:
                        top_contrib = contrib
                        top_item = item
                elif item in side_items:
                    util += rate * side_drop_weight
            util_per_stam = util / max(1, cost)
            if util_per_stam > best_util and top_item:
                best_util = util_per_stam
                best_stage = sname
                best_primary = top_item

        if not best_stage or best_util <= 0:
            break

        sinfo = stages[best_stage]
        # Prefer a real primary drop (highest rate among active deficits) rather than a 2% side drop.
        primary_candidates = [
            (item, rate) for item, rate in sinfo["rates"].items() if item in active and rate >= 0.10
        ]
        if not primary_candidates:
            # Skip stages with only tiny side-drop rates to avoid absurd run counts.
            remaining_stage_skip = best_stage
            stages = {k: v for k, v in stages.items() if k != remaining_stage_skip}
            continue
        best_primary, primary_rate = max(primary_candidates, key=lambda kv: kv[1])
        needed_runs = max(1, min(12, int(math.ceil(remaining[best_primary] / primary_rate))))

        runs_by_stage[best_stage] = runs_by_stage.get(best_stage, 0) + needed_runs
        utility_by_stage[best_stage] = round(best_util, 4)

        for item, rate in sinfo["rates"].items():
            if item in remaining:
                remaining[item] = max(0.0, remaining[item] - rate * needed_runs)

    steps: list[StageFarmStep] = []
    total_stamina = 0
    for sname, runs in runs_by_stage.items():
        sinfo = all_stages[sname]
        cost = sinfo["cost"]
        stam = runs * cost
        total_stamina += stam
        exp_drops = {
            item: round(rate * runs, 2)
            for item, rate in sinfo["rates"].items()
            if item in deficits or item in side_items
        }
        steps.append(
            StageFarmStep(
                stage=sname,
                category=sinfo["category"],
                runs=runs,
                stamina_per_run=cost,
                total_stamina=stam,
                utility_per_stamina=utility_by_stage[sname],
                expected_drops=exp_drops,
            )
        )

    steps.sort(key=lambda s: s.total_stamina, reverse=True)
    residual = {k: round(v, 2) for k, v in remaining.items() if v > 0.05}
    return (steps, residual, total_stamina)


def plan_character_upgrade(
    db: KornblumeDB,
    character_name: str,
    from_insight: int = 0,
    to_insight: int = 3,
    from_resonance: int = 1,
    to_resonance: int = 10,
    include_euphoria: bool = False,
    inventory: dict[str, int] | None = None,
) -> CharacterUpgradePlan:
    """End-to-end upgrade plan for ANY released Reverse: 1999 character."""
    arc = db.get_arcanist(character_name)
    if arc is None:
        raise KeyError(f"Character '{character_name}' not found in Kornblume DB.")

    raw_req = compute_upgrade_materials(
        arc,
        from_insight=from_insight,
        to_insight=to_insight,
        from_resonance=from_resonance,
        to_resonance=to_resonance,
        include_euphoria=include_euphoria,
    )
    inv = inventory or {}

    farmable_deficits: dict[str, int] = {}
    non_stage_items: dict[str, dict[str, Any]] = {}
    for item, qty in raw_req.items():
        need = max(0, int(qty) - int(inv.get(item, 0) or 0))
        if need <= 0:
            continue
        non_stage_hint = _classify_non_stage_source(item)
        if non_stage_hint is not None:
            non_stage_items[item] = {"quantity": need, "source": non_stage_hint}
        else:
            farmable_deficits[item] = need

    craft_suggestions = _expand_craft_suggestions(db, {k: float(v) for k, v in farmable_deficits.items()})
    stage_plan, residual, total_stam = optimize_stage_plan(
        db, {k: float(v) for k, v in farmable_deficits.items()}
    )

    goal_parts = []
    if to_insight > from_insight:
        goal_parts.append(f"I{from_insight}->I{to_insight}")
    if to_resonance > from_resonance:
        goal_parts.append(f"Res {from_resonance}->{to_resonance}")
    if include_euphoria:
        goal_parts.append("Euphoria")

    return CharacterUpgradePlan(
        character=str(arc["Name"]),
        afflatus=str(arc.get("Afflatus", "")),
        rarity=int(arc.get("Rarity", 0) or 0),
        goal_label=" | ".join(goal_parts) or "None",
        materials_required=raw_req,
        farmable_deficits=farmable_deficits,
        non_stage_items=non_stage_items,
        craft_suggestions=craft_suggestions,
        stage_plan=stage_plan,
        total_stamina_needed=total_stam,
        residual_deficits=residual,
    )

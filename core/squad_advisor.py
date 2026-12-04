"""Squad Advisor: normalizes community comps, analyzes roster gaps, and validates Burst rotation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class MatchTier(str, Enum):
    FULL_MATCH = "FULL_MATCH"
    SUBSTITUTABLE_MATCH = "SUBSTITUTABLE_MATCH"
    MISSING_CORE = "MISSING_CORE"


@dataclass(frozen=True)
class SquadRecommendation:
    comp_id: str
    title: str
    match_tier: MatchTier
    resolved_nikkes: tuple[str, ...]
    substitutions_used: dict[str, str]
    missing_slots: tuple[str, ...]
    burst_valid: bool
    score: float


class SquadAdvisor:
    """Recommends optimal squads for the user's owned Nikke roster (Suggest-Only by default)."""

    def __init__(
        self,
        alias_map_data: dict[str, Any],
        comps_data: dict[str, Any],
        custom_comps_data: dict[str, Any] | None = None,
        suggest_only: bool = True,
    ) -> None:
        self.nikkes: dict[str, dict[str, Any]] = alias_map_data.get("nikkes", {})
        self.suggest_only = suggest_only
        self._alias_lookup: dict[str, str] = {}
        for nid, info in self.nikkes.items():
            self._alias_lookup[nid.lower()] = nid
            self._alias_lookup[info.get("display_name", nid).lower()] = nid
            for alias in info.get("aliases", []):
                self._alias_lookup[alias.lower().strip()] = nid

        # User custom comps always take priority before community comps
        self.comps: list[dict[str, Any]] = []
        if custom_comps_data:
            self.comps.extend(custom_comps_data.get("comps", []))
        self.comps.extend(comps_data.get("comps", []))

    @classmethod
    def from_files(
        cls,
        alias_path: Path,
        comps_path: Path,
        custom_comps_path: Path | None = None,
    ) -> "SquadAdvisor":
        with alias_path.open("r", encoding="utf-8") as fh:
            alias_data = json.load(fh)
        with comps_path.open("r", encoding="utf-8") as fh:
            comps_data = json.load(fh)
        custom_data = None
        if custom_comps_path and custom_comps_path.exists():
            with custom_comps_path.open("r", encoding="utf-8") as fh:
                custom_data = json.load(fh)
        return cls(alias_data, comps_data, custom_data)

    def normalize_name(self, name_or_alias: str) -> str | None:
        return self._alias_lookup.get(name_or_alias.strip().lower())

    def validate_burst_rotation(self, nikke_ids: list[str]) -> bool:
        """Ensure squad has at least 1 B1, 1 B2, and 1 B3 (FLEX counts toward missing stages)."""
        stages = [self.nikkes.get(nid, {}).get("burst_stage", "") for nid in nikke_ids]
        has_b1 = "B1" in stages
        has_b2 = "B2" in stages
        has_b3 = "B3" in stages
        flex_count = stages.count("FLEX")
        missing = int(not has_b1) + int(not has_b2) + int(not has_b3)
        return missing <= flex_count

    def recommend(
        self,
        owned_nikkes: set[str],
        mode: str = "campaign",
        investment_scores: dict[str, float] | None = None,
    ) -> list[SquadRecommendation]:
        """Rank matching squads for the given mode and user roster."""
        normalized_owned = {self.normalize_name(n) or n.lower() for n in owned_nikkes}
        inv = investment_scores or {}
        results: list[SquadRecommendation] = []

        for comp in self.comps:
            if comp.get("context", {}).get("mode") not in (mode, None):
                continue
            resolved: list[str] = []
            subs_used: dict[str, str] = {}
            missing: list[str] = []
            core_broken = False

            for slot in comp.get("slots", []):
                primary = slot["primary_nikke_id"]
                if primary in normalized_owned and primary not in resolved:
                    resolved.append(primary)
                    continue

                # Try explicit substitutes first, then role/burst match in owned roster
                sub_found: str | None = None
                for sub_id in slot.get("substitutes", []):
                    if sub_id in normalized_owned and sub_id not in resolved:
                        sub_found = sub_id
                        break

                if not sub_found and not slot.get("core_required", False):
                    target_role = slot.get("functional_role", "")
                    primary_burst = self.nikkes.get(primary, {}).get("burst_stage")
                    candidates = [
                        nid
                        for nid in normalized_owned
                        if nid not in resolved
                        and (
                            target_role in self.nikkes.get(nid, {}).get("role_tags", [])
                            or self.nikkes.get(nid, {}).get("burst_stage") == primary_burst
                        )
                    ]
                    if candidates:
                        sub_found = max(candidates, key=lambda nid: inv.get(nid, 1.0))

                if sub_found:
                    resolved.append(sub_found)
                    subs_used[primary] = sub_found
                else:
                    missing.append(primary)
                    if slot.get("core_required", False):
                        core_broken = True

            burst_ok = len(resolved) == 5 and self.validate_burst_rotation(resolved)
            if core_broken or missing:
                tier = MatchTier.MISSING_CORE
                base_score = 30.0
            elif subs_used:
                tier = MatchTier.SUBSTITUTABLE_MATCH
                base_score = 80.0 - 5.0 * len(subs_used)
            else:
                tier = MatchTier.FULL_MATCH
                base_score = 100.0

            if not burst_ok:
                base_score -= 40.0

            results.append(
                SquadRecommendation(
                    comp_id=comp["comp_id"],
                    title=comp["title"],
                    match_tier=tier,
                    resolved_nikkes=tuple(resolved),
                    substitutions_used=subs_used,
                    missing_slots=tuple(missing),
                    burst_valid=burst_ok,
                    score=base_score,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def allocate_special_arena_teams(
        self, owned_nikkes: set[str], num_teams: int = 3
    ) -> list[list[str]]:
        """Allocate non-overlapping Nikkes across Special Arena BO3 teams."""
        pool = sorted(self.normalize_name(n) or n.lower() for n in owned_nikkes)
        teams: list[list[str]] = [[] for _ in range(num_teams)]
        used: set[str] = set()

        for t_idx in range(num_teams):
            for stage in ("B1", "B2", "B3", "B3"):
                for nid in pool:
                    if nid in used:
                        continue
                    if self.nikkes.get(nid, {}).get("burst_stage") in (stage, "FLEX"):
                        teams[t_idx].append(nid)
                        used.add(nid)
                        break
            for nid in pool:
                if len(teams[t_idx]) >= 5:
                    break
                if nid not in used:
                    teams[t_idx].append(nid)
                    used.add(nid)
        return teams

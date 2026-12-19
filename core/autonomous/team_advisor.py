"""Team Advisor for Reverse: 1999: matches owned roster against meta archetypes & afflatus."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Standard Reverse: 1999 Afflatus advantage cycle:
# Mineral -> Beast -> Plant -> Star -> Mineral; Spirit <-> Intellect.
AFFLATUS_ADVANTAGE: dict[str, set[str]] = {
    "mineral": {"beast"},
    "beast": {"plant"},
    "plant": {"star"},
    "star": {"mineral"},
    "spirit": {"intellect"},
    "intellect": {"spirit"},
}

ROLE_ALIASES: dict[str, set[str]] = {
    "sustain": {"healer", "shield", "sustain"},
    "healer": {"healer", "sustain"},
    "support": {"support", "buff", "debuff"},
    "dps": {"dps", "sub_dps"},
}


@dataclass(frozen=True)
class CharacterEntry:
    name: str
    afflatus: str
    insight: int = 0
    level: int = 1
    portray: int = 0
    roles: tuple[str, ...] = ()

    @property
    def power_score(self) -> float:
        return self.insight * 40.0 + self.level * 1.0 + self.portray * 6.0


@dataclass(frozen=True)
class TeamComp:
    comp_id: str
    name: str
    content_tags: tuple[str, ...]
    core: tuple[str, ...]
    required_roles: tuple[str, ...]
    preferred_afflatus: tuple[str, ...]
    synergy_bonus: float = 15.0
    notes: str = ""


@dataclass
class TeamRecommendation:
    comp_id: str
    name: str
    match_status: str  # FULL_MATCH | PARTIAL_MATCH | MISSING_CORE
    members: list[str]
    missing_core: list[str]
    missing_roles: list[str]
    score: float
    afflatus_bonus: float
    notes: str = ""
    reasons: list[str] = field(default_factory=list)


def _has_role(char: CharacterEntry, required_role: str) -> bool:
    accepted = ROLE_ALIASES.get(required_role.lower(), {required_role.lower()})
    char_roles = {r.lower() for r in char.roles}
    return bool(char_roles & accepted)


class TeamAdvisor:
    """Recommends Reverse: 1999 teams from the user's owned roster and community templates."""

    def __init__(self, roster: list[CharacterEntry], comps: list[TeamComp]) -> None:
        self.roster = list(roster)
        self.roster_by_name = {c.name.strip().lower(): c for c in self.roster}
        self.comps = list(comps)

    @classmethod
    def from_files(cls, roster_path: Path, meta_path: Path) -> TeamAdvisor:
        roster_raw = json.loads(Path(roster_path).read_text(encoding="utf-8-sig"))
        meta_raw = json.loads(Path(meta_path).read_text(encoding="utf-8-sig"))
        roster = [
            CharacterEntry(
                name=str(item["name"]),
                afflatus=str(item.get("afflatus", "")).lower(),
                insight=int(item.get("insight", 0)),
                level=int(item.get("level", 1)),
                portray=int(item.get("portray", 0)),
                roles=tuple(str(r).lower() for r in item.get("roles", [])),
            )
            for item in roster_raw.get("characters", [])
        ]
        comps = [
            TeamComp(
                comp_id=str(item["comp_id"]),
                name=str(item.get("name", item["comp_id"])),
                content_tags=tuple(str(t).lower() for t in item.get("content_tags", [])),
                core=tuple(str(n) for n in item.get("core", [])),
                required_roles=tuple(str(r).lower() for r in item.get("required_roles", [])),
                preferred_afflatus=tuple(str(a).lower() for a in item.get("preferred_afflatus", [])),
                synergy_bonus=float(item.get("synergy_bonus", 15.0)),
                notes=str(item.get("notes", "")),
            )
            for item in meta_raw.get("teams", [])
        ]
        return cls(roster=roster, comps=comps)

    def recommend(
        self,
        team_size: int = 3,
        content_tag: str = "general",
        enemy_afflatus: str = "",
    ) -> list[TeamRecommendation]:
        target_tag = content_tag.strip().lower()
        enemy = enemy_afflatus.strip().lower()
        recs: list[TeamRecommendation] = []

        for comp in self.comps:
            selected: list[CharacterEntry] = []
            used_names: set[str] = set()
            missing_core: list[str] = []
            reasons: list[str] = []

            for core_name in comp.core:
                entry = self.roster_by_name.get(core_name.strip().lower())
                if entry is not None:
                    selected.append(entry)
                    used_names.add(entry.name.lower())
                else:
                    missing_core.append(core_name)

            # Fill required roles with strongest remaining characters.
            missing_roles: list[str] = []
            for req_role in comp.required_roles:
                if any(_has_role(c, req_role) for c in selected):
                    continue
                if len(selected) >= team_size:
                    missing_roles.append(req_role)
                    continue
                candidates = [
                    c for c in self.roster
                    if c.name.lower() not in used_names and _has_role(c, req_role)
                ]
                if not candidates:
                    missing_roles.append(req_role)
                    continue
                candidates.sort(
                    key=lambda c: (
                        enemy in AFFLATUS_ADVANTAGE.get(c.afflatus, set()),
                        c.afflatus in comp.preferred_afflatus,
                        c.power_score,
                    ),
                    reverse=True,
                )
                pick = candidates[0]
                selected.append(pick)
                used_names.add(pick.name.lower())

            # Fill any open slot up to team_size with strongest remaining character.
            while len(selected) < team_size:
                remaining = [c for c in self.roster if c.name.lower() not in used_names]
                if not remaining:
                    break
                remaining.sort(
                    key=lambda c: (
                        enemy in AFFLATUS_ADVANTAGE.get(c.afflatus, set()),
                        c.power_score,
                    ),
                    reverse=True,
                )
                pick = remaining[0]
                selected.append(pick)
                used_names.add(pick.name.lower())

            power = sum(c.power_score for c in selected) / max(1, len(selected))
            afflatus_bonus = 0.0
            if enemy:
                adv_count = sum(1 for c in selected if enemy in AFFLATUS_ADVANTAGE.get(c.afflatus, set()))
                afflatus_bonus = adv_count * 25.0
                if adv_count:
                    reasons.append(f"{adv_count} member(s) have afflatus advantage vs {enemy}")

            content_bonus = 10.0 if (not target_tag or target_tag in comp.content_tags) else 0.0
            penalty = len(missing_core) * 50.0 + len(missing_roles) * 20.0
            score = power + comp.synergy_bonus + afflatus_bonus + content_bonus - penalty

            if missing_core:
                status = "MISSING_CORE"
            elif missing_roles:
                status = "PARTIAL_MATCH"
            else:
                status = "FULL_MATCH"

            recs.append(
                TeamRecommendation(
                    comp_id=comp.comp_id,
                    name=comp.name,
                    match_status=status,
                    members=[c.name for c in selected],
                    missing_core=missing_core,
                    missing_roles=missing_roles,
                    score=round(score, 2),
                    afflatus_bonus=afflatus_bonus,
                    notes=comp.notes,
                    reasons=reasons,
                )
            )

        recs.sort(key=lambda r: (r.match_status == "FULL_MATCH", r.score), reverse=True)
        return recs

"""Client & local cache for the public Reverse: 1999 Kornblume JSON database."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

KORNBLUME_RAW_BASE = "https://raw.githubusercontent.com/windbow27/kornblume/main/public/data"
DEFAULT_FILES: tuple[str, ...] = (
    "arcanists.json",
    "items.json",
    "formulas.json",
    "psychubes.json",
    "stages3_3_greedy.json",
)


def sync_kornblume_db(
    target_dir: Path,
    files: tuple[str, ...] = DEFAULT_FILES,
    timeout_sec: float = 25.0,
) -> dict[str, int]:
    """Download public Kornblume JSON files atomically into target_dir."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}

    for filename in files:
        url = f"{KORNBLUME_RAW_BASE}/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "r1999-studio"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        out = target_dir / filename
        tmp = out.with_suffix(".json.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, out)
        summary[filename] = len(data)
    return summary


class KornblumeDB:
    """In-memory query wrapper over locally cached Kornblume JSON datasets."""

    def __init__(self, db_dir: Path) -> None:
        self.db_dir = Path(db_dir)
        self.arcanists: list[dict[str, Any]] = self._load_json("arcanists.json", default=[])
        self.items: list[dict[str, Any]] = self._load_json("items.json", default=[])
        self.formulas: list[dict[str, Any]] = self._load_json("formulas.json", default=[])
        self.psychubes: list[dict[str, Any]] = self._load_json("psychubes.json", default=[])
        self.stages: dict[str, dict[str, Any]] = self._load_json("stages3_3_greedy.json", default={})

        self._arcanist_by_name = {
            str(a.get("Name", "")).strip().lower(): a for a in self.arcanists if a.get("Name")
        }
        self._formula_by_name = {
            str(f.get("Name", "")).strip().lower(): f for f in self.formulas if f.get("Name")
        }
        self._item_by_name = {
            str(it.get("Name", "")).strip().lower(): it for it in self.items if it.get("Name")
        }

    def _load_json(self, filename: str, default: Any) -> Any:
        p = self.db_dir / filename
        if not p.exists():
            return default
        return json.loads(p.read_text(encoding="utf-8-sig"))

    def list_arcanist_names(self, released_only: bool = True) -> list[str]:
        names = [
            str(a["Name"])
            for a in self.arcanists
            if a.get("Name") and (not released_only or a.get("IsReleased", True))
        ]
        return sorted(names, key=lambda s: s.lower())

    def get_arcanist(self, name: str) -> dict[str, Any] | None:
        return self._arcanist_by_name.get(name.strip().lower())

    def get_formula(self, item_name: str) -> dict[str, Any] | None:
        return self._formula_by_name.get(item_name.strip().lower())

    def get_item(self, item_name: str) -> dict[str, Any] | None:
        return self._item_by_name.get(item_name.strip().lower())

    def stage_drop_rates(self) -> dict[str, dict[str, Any]]:
        """Return normalized per-stage stamina cost and empirical drop rate map."""
        out: dict[str, dict[str, Any]] = {}
        for sname, sdata in self.stages.items():
            count = int(sdata.get("count", 0) or 0)
            cost = int(sdata.get("cost", 0) or 0)
            if count <= 0 or cost <= 0:
                continue
            rates: dict[str, float] = {}
            for item, qty in (sdata.get("drops") or {}).items():
                if qty and float(qty) > 0:
                    rates[str(item)] = float(qty) / float(count)
            if rates:
                out[sname] = {
                    "name": str(sdata.get("name", sname)),
                    "category": str(sdata.get("category", "Story")),
                    "cost": cost,
                    "samples": count,
                    "rates": rates,
                }
        return out

    def reconcile_roster(self, roster_path: Path) -> tuple[int, int, list[str]]:
        """Filter & canonicalize roster.json against the official arcanists.json catalog."""
        roster_path = Path(roster_path)
        if not roster_path.exists():
            return (0, 0, [])
        raw = json.loads(roster_path.read_text(encoding="utf-8-sig"))
        before = list(raw.get("characters", []))
        kept: list[dict[str, Any]] = []
        removed: list[str] = []
        seen: set[str] = set()

        for entry in before:
            raw_name = str(entry.get("name", "")).strip()
            match = self.get_arcanist(raw_name)
            if match is None:
                removed.append(raw_name)
                continue
            canon_name = str(match["Name"])
            key = canon_name.lower()
            if key in seen:
                removed.append(raw_name)
                continue
            seen.add(key)
            updated = dict(entry)
            updated["name"] = canon_name
            updated["rarity"] = int(match.get("Rarity", updated.get("rarity", 0)) or 0)
            updated["afflatus"] = str(match.get("Afflatus", updated.get("afflatus", "unknown"))).lower()
            kept.append(updated)

        raw["characters"] = kept
        tmp = roster_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, roster_path)
        return (len(before), len(kept), removed)

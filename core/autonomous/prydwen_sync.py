"""Dynamic Prydwen.gg Reverse: 1999 character & skill knowledge store."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", txt).strip()


def _extract_rich_text(node: Any) -> str:
    """Recursively extract plain text from Contentful rich-text JSON or plain HTML/str."""
    if node is None:
        return ""
    if isinstance(node, str):
        return _strip_html(node)
    if isinstance(node, dict):
        if "raw" in node and isinstance(node["raw"], str):
            try:
                return _extract_rich_text(json.loads(node["raw"]))
            except Exception:
                return _strip_html(node["raw"])
        parts: list[str] = []
        if "value" in node and isinstance(node["value"], str):
            parts.append(node["value"])
        for ch in node.get("content") or []:
            t = _extract_rich_text(ch)
            if t:
                parts.append(t)
        return re.sub(r"\s+", " ", " ".join(parts)).strip()
    if isinstance(node, list):
        return re.sub(r"\s+", " ", " ".join(_extract_rich_text(x) for x in node)).strip()
    return str(node)


def parse_prydwen_characters_page_data(page_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Prydwen `/page-data/re1999/characters/page-data.json` (or DOM fallback) into normalized entries."""
    result = page_data.get("result") or {}
    data = result.get("data") or {}
    nodes: list[dict[str, Any]] = []
    for _key, val in data.items():
        if not isinstance(val, dict):
            continue
        cand: list[dict[str, Any]] = []
        if isinstance(val.get("nodes"), list):
            cand = [x for x in val["nodes"] if isinstance(x, dict)]
        elif isinstance(val.get("edges"), list):
            cand = [e["node"] for e in val["edges"] if isinstance(e, dict) and isinstance(e.get("node"), dict)]
        if cand and any(c.get("name") or c.get("Name") or c.get("slug") for c in cand):
            nodes = cand
            if len(cand) >= 10:
                break

    if not nodes and isinstance(page_data.get("dom_characters"), list):
        nodes = [x for x in page_data["dom_characters"] if isinstance(x, dict)]

    parsed: list[dict[str, Any]] = []
    for n in nodes:
        name = str(n.get("name") or n.get("Name") or "").strip()
        if not name:
            continue
        slug = str(n.get("slug") or re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"))
        roles = n.get("role") or n.get("roles") or []
        if isinstance(roles, str):
            roles = [roles]
        skills: list[dict[str, str]] = []
        for sk_key in ("skill1", "skill2", "ultimate", "skills"):
            sk_val = n.get(sk_key)
            if isinstance(sk_val, dict):
                skills.append(
                    {
                        "slot": sk_key,
                        "name": str(sk_val.get("name", sk_key)),
                        "type": str(sk_val.get("type", "")),
                        "desc": _extract_rich_text(sk_val.get("description") or sk_val.get("desc") or sk_val),
                    }
                )
            elif isinstance(sk_val, list):
                for idx, item in enumerate(sk_val):
                    if isinstance(item, dict):
                        skills.append(
                            {
                                "slot": str(item.get("slot", f"s{idx+1}")),
                                "name": str(item.get("name", f"Skill {idx+1}")),
                                "type": str(item.get("type", "")),
                                "desc": _extract_rich_text(item.get("description") or item.get("desc") or item),
                            }
                        )
        parsed.append(
            {
                "name": name,
                "slug": slug,
                "rarity": n.get("rarity"),
                "afflatus": str(n.get("afflatus", "")),
                "dmg_type": str(n.get("dmgType") or n.get("damageType") or ""),
                "roles": [str(r) for r in roles if r],
                "tier": str(n.get("tier") or ""),
                "skills": skills,
                "inheritance": _extract_rich_text(n.get("inheritance") or n.get("passive")),
            }
        )
    return parsed


class PrydwenKnowledgeStore:
    """JSON-backed local mirror of Prydwen.gg Reverse: 1999 character & skill data."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict) and isinstance(raw.get("characters"), dict):
                    return raw
            except Exception:
                pass
        return {"source": "https://www.prydwen.gg/re1999", "characters": {}}

    def save_characters(self, entries: list[dict[str, Any]]) -> int:
        chars = self._data.setdefault("characters", {})
        count = 0
        for e in entries:
            name = str(e.get("name", "")).strip()
            if not name:
                continue
            chars[name.lower()] = e
            count += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        return count

    def get_character(self, name: str) -> dict[str, Any] | None:
        return (self._data.get("characters") or {}).get((name or "").strip().lower())

    def format_for_prompt(self, name: str) -> str:
        c = self.get_character(name)
        if not c:
            return ""
        roles = ", ".join(c.get("roles") or [])
        head = f"[Prydwen] {c.get('name')} ({c.get('rarity', '?')}★ {c.get('afflatus', '')}, {roles})"
        parts = [head]
        for sk in c.get("skills") or []:
            desc = str(sk.get("desc", ""))[:220]
            parts.append(f"  - {sk.get('slot', '')}: {sk.get('name', '')} ({sk.get('type', '')}) — {desc}")
        if c.get("inheritance"):
            parts.append(f"  - Inheritance: {str(c['inheritance'])[:220]}")
        return "\n".join(parts)

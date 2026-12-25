"""Dynamic Prydwen.gg Reverse: 1999 character & skill knowledge store."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any


_IMG_EXT_RE = re.compile(r"\.(png|jpe?g|webp|gif|avif)(?:\?|$)", re.IGNORECASE)


def _looks_like_image_url(url: str) -> bool:
    low = (url or "").lower()
    if not low or low.startswith("data:image/svg"):
        return False
    if _IMG_EXT_RE.search(low):
        return True
    return "ctfassets.net" in low or "/static/" in low


def _extract_image_url(obj: Any, base_url: str = "https://www.prydwen.gg") -> str:
    """Extract an image URL from Gatsby/Contentful image nodes or direct image strings."""
    if not obj:
        return ""
    if isinstance(obj, str):
        u = obj.strip()
        if not _looks_like_image_url(u):
            return ""
    elif isinstance(obj, dict):
        u = (
            ((obj.get("localFile") or {}).get("childImageSharp") or {})
            .get("gatsbyImageData", {})
            .get("images", {})
            .get("fallback", {})
            .get("src")
            or ((obj.get("gatsbyImageData") or {}).get("images", {}).get("fallback", {}).get("src"))
            or (obj.get("file") or {}).get("url")
            or obj.get("src")
            or (obj.get("url") if _looks_like_image_url(str(obj.get("url") or "")) else "")
            or ""
        )
        u = str(u).strip()
        if not u:
            for k in ("image", "icon", "cardImage", "avatar", "smallImage", "portrait"):
                if k in obj and obj[k]:
                    u = _extract_image_url(obj[k], base_url=base_url)
                    if u:
                        return u
    else:
        return ""
    if not u or not _looks_like_image_url(u):
        return ""
    if u.startswith("//"):
        return f"https:{u}"
    if u.startswith("/"):
        return f"{base_url.rstrip('/')}{u}"
    return u


def save_prydwen_image_bytes(raw: bytes, dest_path: Path) -> Path | None:
    """Normalize raw image bytes (WebP/PNG/JPG) and write as PNG to dest_path."""
    if not raw:
        return None
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import io
        from PIL import Image

        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        out = dest_path.with_suffix(".png")
        im.save(out, format="PNG")
        return out
    except Exception:
        dest_path.write_bytes(raw)
        return dest_path


def download_prydwen_image(url: str, dest_path: Path, timeout_sec: float = 15.0) -> Path | None:
    """Download a public Prydwen/Contentful CDN image directly via Python and save as PNG."""
    if not url or not _looks_like_image_url(url):
        return None
    try:
        import urllib.request

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if getattr(resp, "status", 200) >= 400:
                return None
            return save_prydwen_image_bytes(resp.read(), dest_path)
    except Exception:
        return None


def save_prydwen_image_data_url(data_url: str, dest_path: Path) -> Path | None:
    """Decode a base64 DataURL from WebEngine and write it to dest_path (PNG)."""
    if not data_url or "," not in data_url:
        return None
    try:
        _header, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        return save_prydwen_image_bytes(raw, dest_path)
    except Exception:
        return None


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
                "portrait_url": _extract_image_url(n),
                "skills": skills,
                "inheritance": _extract_rich_text(n.get("inheritance") or n.get("passive")),
            }
        )
    return parsed


def parse_prydwen_character_detail(page_data: dict[str, Any], fallback_slug: str = "") -> dict[str, Any] | None:
    """Parse a single Prydwen character `/page-data/re1999/characters/<slug>/page-data.json`."""
    data = (page_data.get("result") or {}).get("data") or {}
    node: dict[str, Any] | None = None
    for val in data.values():
        if isinstance(val, dict) and (val.get("name") or val.get("Name")) and any(
            k in val for k in ("skills", "skill1", "skill2", "ultimate", "afflatus", "rarity")
        ):
            node = val
            break
    if node is None:
        return None

    name = str(node.get("name") or node.get("Name") or fallback_slug).strip()
    if not name:
        return None
    slug = str(node.get("slug") or fallback_slug or re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"))
    roles = node.get("role") or node.get("roles") or []
    if isinstance(roles, str):
        roles = [roles]

    skills: list[dict[str, Any]] = []
    for sk_key in ("skill1", "skill2", "ultimate", "skills"):
        sk_val = node.get(sk_key)
        items = sk_val if isinstance(sk_val, list) else ([sk_val] if isinstance(sk_val, dict) else [])
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            slot = str(item.get("slot") or (sk_key if sk_key != "skills" else f"skill{idx + 1}"))
            skills.append(
                {
                    "slot": slot,
                    "name": str(item.get("name") or slot),
                    "type": str(item.get("type") or item.get("cardType") or ""),
                    "desc": _extract_rich_text(item.get("description") or item.get("desc") or item.get("ranks") or item),
                    "image_url": _extract_image_url(item),
                }
            )

    return {
        "name": name,
        "slug": slug,
        "rarity": node.get("rarity"),
        "afflatus": str(node.get("afflatus", "")),
        "dmg_type": str(node.get("dmgType") or node.get("damageType") or ""),
        "roles": [str(r) for r in roles if r],
        "tier": str(node.get("tier") or ""),
        "portrait_url": _extract_image_url(node),
        "skills": skills,
        "inheritance": _extract_rich_text(node.get("inheritance") or node.get("passive")),
    }


def parse_prydwen_dom_character(dom_obj: dict[str, Any], fallback_slug: str = "") -> dict[str, Any] | None:
    """Normalize character & skill data scraped via DOMParser from /re1999/characters/<slug>."""
    raw_name = str(dom_obj.get("name") or fallback_slug).strip()
    name = re.sub(r"\s*build\s+and\s+guide\s*$", "", raw_name, flags=re.IGNORECASE).strip()
    if not name:
        return None
    slug = str(dom_obj.get("slug") or fallback_slug).strip()
    skills: list[dict[str, Any]] = []
    for idx, sk in enumerate(dom_obj.get("skills") or []):
        if not isinstance(sk, dict):
            continue
        desc = re.sub(r"\s+", " ", str(sk.get("desc", ""))).strip()
        sk_name = str(sk.get("name") or f"Skill {idx + 1}").strip()
        if not desc and not sk.get("image_url"):
            continue
        skills.append(
            {
                "slot": str(sk.get("slot") or f"skill{idx + 1}"),
                "name": sk_name,
                "type": str(sk.get("type") or ""),
                "desc": desc,
                "image_url": _extract_image_url(sk.get("image_url") or ""),
            }
        )
    return {
        "name": name,
        "slug": slug,
        "rarity": dom_obj.get("rarity"),
        "afflatus": str(dom_obj.get("afflatus") or ""),
        "dmg_type": str(dom_obj.get("dmg_type") or ""),
        "roles": [str(r) for r in (dom_obj.get("roles") or []) if r],
        "tier": str(dom_obj.get("tier") or ""),
        "portrait_url": _extract_image_url(dom_obj.get("portrait_url") or ""),
        "skills": skills,
        "inheritance": re.sub(r"\s+", " ", str(dom_obj.get("inheritance") or "")).strip(),
    }


def parse_prydwen_guide_dom(dom_obj: dict[str, Any], fallback_slug: str = "") -> dict[str, Any] | None:
    """Normalize a Prydwen `/re1999/guides/<slug>` page into structured sections and image URLs."""
    title = re.sub(r"\s+", " ", str(dom_obj.get("title") or fallback_slug)).strip()
    if not title:
        return None
    slug = str(dom_obj.get("slug") or fallback_slug or re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-"))
    sections: list[dict[str, str]] = []
    for sec in dom_obj.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        heading = re.sub(r"\s+", " ", str(sec.get("heading") or "")).strip()
        text = re.sub(r"\s+", " ", str(sec.get("text") or "")).strip()
        if text or heading:
            sections.append({"heading": heading, "text": text})
    img_urls: list[str] = []
    seen_u: set[str] = set()
    for raw_u in dom_obj.get("image_urls") or []:
        u = _extract_image_url(raw_u)
        if u and u not in seen_u:
            seen_u.add(u)
            img_urls.append(u)
    return {
        "slug": slug,
        "title": title,
        "url": str(dom_obj.get("url") or f"https://www.prydwen.gg/re1999/guides/{slug}"),
        "sections": sections,
        "image_urls": img_urls,
        "local_images": [str(x) for x in (dom_obj.get("local_images") or [])],
    }


class PrydwenGuidesStore:
    """JSON-backed local mirror of Prydwen.gg Reverse: 1999 gameplay guides & images."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict) and isinstance(raw.get("guides"), dict):
                    return raw
            except Exception:
                pass
        return {"source": "https://www.prydwen.gg/re1999/guides", "guides": {}}

    def save_guides(self, entries: list[dict[str, Any]]) -> int:
        guides = self._data.setdefault("guides", {})
        count = 0
        for e in entries:
            slug = str(e.get("slug", "")).strip()
            if not slug:
                continue
            guides[slug] = e
            count += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        return count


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
        # Remove legacy keys accidentally suffixed with 'build and guide'
        for bad_k in [k for k in list(chars.keys()) if k.endswith("build and guide")]:
            chars.pop(bad_k, None)
        count = 0
        for e in entries:
            name = re.sub(r"\s*build\s+and\s+guide\s*$", "", str(e.get("name", "")), flags=re.IGNORECASE).strip()
            if not name:
                continue
            e["name"] = name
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

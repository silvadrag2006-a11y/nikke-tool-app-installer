"""Clean and normalize downloaded Prydwen character, skill, and guide datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
MIN_IMAGE_BYTES = 5120  # Filter out <5 KB Insight/UI mini-icons
MIN_IMAGE_DIM = 48      # Filter out tiny <48px badges


def _is_valid_clean_image(path: Path, min_bytes: int = MIN_IMAGE_BYTES, min_dim: int = MIN_IMAGE_DIM) -> bool:
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    try:
        with Image.open(path) as im:
            w, h = im.size
            im.verify()
        return w >= min_dim and h >= min_dim
    except Exception:
        return False


def _file_sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def clean_prydwen_images(
    assets_dir: Path,
    guides_dir: Path,
    cleaned_root: Path,
    min_bytes: int = MIN_IMAGE_BYTES,
) -> dict[str, int]:
    """Filter valid >=5KB images, deduplicate, and organize into cleaned/{portraits,skills,guides}."""
    if cleaned_root.exists():
        shutil.rmtree(cleaned_root)

    portraits_out = cleaned_root / "portraits"
    skills_out = cleaned_root / "skills"
    guides_out = cleaned_root / "guides"
    for d in (portraits_out, skills_out, guides_out):
        d.mkdir(parents=True, exist_ok=True)

    stats = {
        "assets_scanned": 0,
        "portraits_kept": 0,
        "skills_kept": 0,
        "assets_filtered_small_or_dup": 0,
        "guides_scanned": 0,
        "guides_kept": 0,
        "guides_filtered_small_or_dup": 0,
    }

    if assets_dir.exists():
        for char_dir in sorted(d for d in assets_dir.iterdir() if d.is_dir()):
            slug = char_dir.name
            seen_char_hashes: set[str] = set()
            for img_path in sorted(char_dir.glob("*.png")):
                stats["assets_scanned"] += 1
                if not _is_valid_clean_image(img_path, min_bytes=min_bytes):
                    stats["assets_filtered_small_or_dup"] += 1
                    continue
                sha = _file_sha1(img_path)
                if sha in seen_char_hashes:
                    stats["assets_filtered_small_or_dup"] += 1
                    continue
                seen_char_hashes.add(sha)

                if img_path.stem == "portrait":
                    shutil.copy2(img_path, portraits_out / f"{slug}.png")
                    stats["portraits_kept"] += 1
                else:
                    dest_dir = skills_out / slug
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(img_path, dest_dir / img_path.name)
                    stats["skills_kept"] += 1

    if guides_dir.exists():
        for g_dir in sorted(d for d in guides_dir.iterdir() if d.is_dir()):
            slug = g_dir.name
            seen_g_hashes: set[str] = set()
            kept_idx = 0
            for img_path in sorted(g_dir.glob("*.png")):
                stats["guides_scanned"] += 1
                if not _is_valid_clean_image(img_path, min_bytes=min_bytes):
                    stats["guides_filtered_small_or_dup"] += 1
                    continue
                sha = _file_sha1(img_path)
                if sha in seen_g_hashes:
                    stats["guides_filtered_small_or_dup"] += 1
                    continue
                seen_g_hashes.add(sha)
                kept_idx += 1
                dest_dir = guides_out / slug
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, dest_dir / f"img_{kept_idx:02d}.png")
                stats["guides_kept"] += 1

    return stats


def _clean_skill_list(raw_skills: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove empty, fragment, or substring-duplicate skill entries."""
    cleaned: list[dict[str, Any]] = []
    # Sort longest desc first when checking substring containment, then restore order
    valid = []
    for sk in raw_skills:
        if not isinstance(sk, dict):
            continue
        desc = re.sub(r"\s+", " ", str(sk.get("desc") or "")).strip()
        if len(desc) < 15:
            continue
        name = re.sub(r"\s+", " ", str(sk.get("name") or "")).strip()
        valid.append({**sk, "name": name, "desc": desc})

    for i, sk in enumerate(valid):
        d_low = sk["desc"].lower()
        is_sub = any(
            j != i and len(other["desc"]) > len(sk["desc"]) and d_low in other["desc"].lower()
            for j, other in enumerate(valid)
        )
        if is_sub:
            continue
        # Fix numeric-only placeholder names (e.g. "20%") if desc has a clearer title
        if re.fullmatch(r"[\d.%+\-\s]+", sk["name"]):
            sk["name"] = f"Skill {len(cleaned) + 1}"
        sk["slot"] = f"skill{len(cleaned) + 1}"
        cleaned.append(sk)
    return cleaned


def clean_prydwen_json(skills_json: Path, guides_json: Path, cleaned_guides_dir: Path | None = None) -> dict[str, int]:
    """Clean duplicate/fragment entries in prydwen_skills.json and prydwen_guides.json."""
    out = {"chars_before": 0, "chars_after": 0, "skills_before": 0, "skills_after": 0, "guides_after": 0}

    if skills_json.exists():
        raw = json.loads(skills_json.read_text(encoding="utf-8-sig"))
        chars = raw.get("characters") or {}
        out["chars_before"] = len(chars)
        by_slug: dict[str, dict[str, Any]] = {}
        for _k, entry in chars.items():
            if not isinstance(entry, dict):
                continue
            slug = str(entry.get("slug") or "").strip().lower()
            if not slug:
                continue
            raw_sk = entry.get("skills") or []
            out["skills_before"] += len(raw_sk)
            clean_sk = _clean_skill_list(raw_sk)
            entry_clean = {
                **entry,
                "name": re.sub(r"\s*build\s+and\s+guide\s*$", "", str(entry.get("name") or slug), flags=re.IGNORECASE).strip(),
                "skills": clean_sk,
                "inheritance": re.sub(r"\s+", " ", str(entry.get("inheritance") or "")).strip(),
            }
            prev = by_slug.get(slug)
            if prev is None or len(entry_clean["skills"]) > len(prev.get("skills") or []):
                by_slug[slug] = entry_clean

        new_chars = {v["name"].lower(): v for v in sorted(by_slug.values(), key=lambda x: x["slug"])}
        out["chars_after"] = len(new_chars)
        out["skills_after"] = sum(len(v.get("skills") or []) for v in new_chars.values())
        raw["characters"] = new_chars
        tmp = skills_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, skills_json)

    if guides_json.exists():
        raw_g = json.loads(guides_json.read_text(encoding="utf-8-sig"))
        guides = raw_g.get("guides") or {}
        for slug, g in guides.items():
            if not isinstance(g, dict):
                continue
            secs = []
            seen_txt: set[str] = set()
            for sec in g.get("sections") or []:
                txt = re.sub(r"\s+", " ", str(sec.get("text") or "")).strip()
                if len(txt) < 10 or txt in seen_txt:
                    continue
                seen_txt.add(txt)
                secs.append({"heading": str(sec.get("heading") or "Overview").strip(), "text": txt})
            g["sections"] = secs
            if cleaned_guides_dir is not None and (cleaned_guides_dir / slug).exists():
                g["local_images"] = [str(p) for p in sorted((cleaned_guides_dir / slug).glob("*.png"))]
        out["guides_after"] = len(guides)
        tmp_g = guides_json.with_suffix(".tmp")
        tmp_g.write_text(json.dumps(raw_g, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_g, guides_json)

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean Prydwen character, skill, and guide datasets")
    parser.add_argument("--min-bytes", type=int, default=MIN_IMAGE_BYTES)
    args = parser.parse_args()

    cv_root = ROOT_DIR / "datasets" / "cv_classifier"
    cleaned_root = cv_root / "cleaned"
    img_stats = clean_prydwen_images(
        assets_dir=cv_root / "prydwen_assets",
        guides_dir=cv_root / "prydwen_guides",
        cleaned_root=cleaned_root,
        min_bytes=args.min_bytes,
    )
    json_stats = clean_prydwen_json(
        skills_json=ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "prydwen_skills.json",
        guides_json=ROOT_DIR / "games" / "reverse_1999" / "knowledge" / "prydwen_guides.json",
        cleaned_guides_dir=cleaned_root / "guides",
    )
    report = {"images": img_stats, "json": json_stats}
    (cleaned_root / "clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

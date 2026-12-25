"""Prefilter & rapidfuzz N-gram transcript cleaner for Reverse: 1999 datasets."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

csv.field_size_limit(min(sys.maxsize, 10_000_000))

from rapidfuzz import fuzz, process

GAME_GLOSSARY: tuple[str, ...] = (
    "Afflatus",
    "Psychube",
    "Resonance",
    "Insight",
    "Incantation",
    "Moxie",
    "Eureka",
    "Euphoria",
    "Limbo",
    "Mane's Bulletin",
    "UTTU",
    "Somnambulism",
    "Reveries in the Rain",
    "Arcanist",
    "Portray",
    "Ultimate",
    "Follow-up",
    "Reality DMG",
    "Mental DMG",
    "Genesis DMG",
    "Critical Technique",
    "Riposte",
    "Sturdiness",
    "Bloodtithe",
    "Blood Chalice",
    "Retribution",
    "Versatile",
    "Channel",
    "Poison",
    "Burn",
    "Freeze",
    "Petrify",
    "Daze",
    "Seal",
    "Disarm",
)

STOP_WORDS: set[str] = {
    "the", "and", "for", "that", "with", "this", "you", "not", "are",
    "from", "have", "can", "will", "just", "all", "one", "out", "use",
    "turn", "card", "team", "skill", "hit", "get", "big", "new", "good",
    "also", "they", "them", "when", "what", "into", "more", "some", "very",
    "better", "lucky", "doors", "sailing", "raising", "failing", "wailing",
    "steal", "breed", "vigor", "opera", "creed", "apples", "ultimately", "psyche",
}

NOISE_ONLY_RE = re.compile(
    r"^[\s\[\]().,!?-]*(\[?(music|applause|laughter|silence)\]?[\s\[\]().,!?-]*)+$",
    re.IGNORECASE,
)
INLINE_NOISE_RE = re.compile(
    r"(?:>>+|<<+|\[(?:music|applause|laughter|silence|inaudible|cheering)\])",
    re.IGNORECASE,
)


def strip_caption_noise(text: str) -> str:
    """Unescape HTML entities and remove >> / [music] caption markers."""
    unescaped = html.unescape(text or "")
    cleaned = INLINE_NOISE_RE.sub(" ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()

_WORKER_VOCAB_MAP: dict[str, str] = {}
_WORKER_VOCAB_LOWER: list[str] = []
_WORKER_THRESHOLD: int = 85


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def text_fingerprint(text: str) -> str:
    return hashlib.md5(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def build_vocabulary(
    prydwen_json: Path | None = None,
    kornblume_arcanists_json: Path | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build normalized {lower: canonical} vocabulary from glossary, Prydwen, and Kornblume."""
    vocab: set[str] = set(GAME_GLOSSARY)

    if prydwen_json and Path(prydwen_json).exists():
        try:
            raw = json.loads(Path(prydwen_json).read_text(encoding="utf-8-sig"))
            chars = raw.get("characters", {}) if isinstance(raw, dict) else raw
            items = chars.values() if isinstance(chars, dict) else chars
            for c in items:
                name = str(c.get("name") or c.get("Name") or "").strip()
                if len(name) >= 3:
                    vocab.add(name)
        except Exception:
            pass

    if kornblume_arcanists_json and Path(kornblume_arcanists_json).exists():
        try:
            data = json.loads(Path(kornblume_arcanists_json).read_text(encoding="utf-8-sig"))
            for c in data:
                name = str(c.get("Name") or c.get("name") or "").strip()
                if len(name) >= 3:
                    vocab.add(name)
        except Exception:
            pass

    vocab_map = {term.lower(): term for term in vocab}
    return vocab_map, list(vocab_map.keys())


def prefilter_rows(
    rows: list[dict[str, Any]],
    transcript_col: str = "transcript",
    id_col: str = "url",
    min_chars: int = 80,
    min_words: int = 15,
    dedup_by_text: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Filter out empty/noise, too-short, and duplicate-ID/duplicate-text rows."""
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    kept_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        raw_text = strip_caption_noise(row.get(transcript_col) or "")
        video_id = (row.get(id_col) or "").strip()
        row_ref = video_id or str(row.get("title") or f"row_{idx}")
        reason: str | None = None
        matched_ref = ""

        if not raw_text or NOISE_ONLY_RE.match(raw_text):
            reason = "empty_or_noise"
        else:
            norm = normalize_for_dedup(raw_text)
            word_count = len(re.findall(r"\b\w+\b", norm))
            if len(norm) < min_chars or word_count < min_words:
                reason = f"too_short(chars={len(norm)},words={word_count})"
            elif video_id and video_id in seen_ids:
                reason = "duplicate_id"
                matched_ref = seen_ids[video_id]
            elif dedup_by_text:
                digest = text_fingerprint(norm)
                if digest in seen_hashes:
                    reason = "duplicate_text"
                    matched_ref = seen_hashes[digest]
                else:
                    seen_hashes[digest] = row_ref

        if video_id and video_id not in seen_ids and reason is None:
            seen_ids[video_id] = row_ref

        if reason:
            rej = dict(row)
            rej["source_row_index"] = idx
            rej["reject_reason"] = reason
            rej["matched_ref"] = matched_ref
            rejected_rows.append(rej)
            stats[reason.split("(")[0]] += 1
        else:
            kept = dict(row)
            kept["source_row_index"] = idx
            kept_rows.append(kept)

    return kept_rows, rejected_rows, dict(stats)


def fix_transcript_text(
    text: str,
    vocab_map: dict[str, str],
    vocab_lower: list[str],
    threshold: int = 85,
) -> tuple[str, list[dict[str, Any]]]:
    """Fix misspelled Reverse: 1999 terms & character names via n-gram sliding window."""
    if not text:
        return "", []
    tokens = re.findall(r"[A-Za-z0-9'-]+|[^A-Za-z0-9'-]+", text)
    word_indices = [i for i, tok in enumerate(tokens) if re.match(r"^[A-Za-z0-9'-]+$", tok)]
    max_n = min(4, max((len(v.split()) for v in vocab_lower), default=1))

    replacements: list[dict[str, Any]] = []
    skip_until_pos = -1

    for pos in range(len(word_indices)):
        if pos <= skip_until_pos:
            continue
        for n in range(max_n, 0, -1):
            if pos + n > len(word_indices):
                continue
            start_idx = word_indices[pos]
            end_idx = word_indices[pos + n - 1]
            phrase_tokens = tokens[start_idx : end_idx + 1]
            if any("\n" in t for t in phrase_tokens):
                continue
            phrase = "".join(phrase_tokens)
            phrase_low = phrase.lower()
            if n == 1 and (len(phrase_low) < 4 or phrase_low in STOP_WORDS):
                continue
            if phrase_low in vocab_map:
                skip_until_pos = pos + n - 1
                break
            best = process.extractOne(
                phrase_low,
                vocab_lower,
                scorer=fuzz.ratio,
                score_cutoff=threshold,
            )
            if best:
                match_low, score, _ = best
                if abs(len(match_low) - len(phrase_low)) <= 3:
                    correct_term = vocab_map[match_low]
                    replacements.append(
                        {
                            "old": phrase,
                            "new": correct_term,
                            "score": round(float(score), 2),
                            "ngram": n,
                        }
                    )
                    tokens[start_idx] = correct_term
                    for k in range(start_idx + 1, end_idx + 1):
                        tokens[k] = ""
                    skip_until_pos = pos + n - 1
                    break
    return "".join(tokens), replacements


def _init_worker(vocab_map: dict[str, str], vocab_lower: list[str], threshold: int) -> None:
    global _WORKER_VOCAB_MAP, _WORKER_VOCAB_LOWER, _WORKER_THRESHOLD
    _WORKER_VOCAB_MAP = vocab_map
    _WORKER_VOCAB_LOWER = vocab_lower
    _WORKER_THRESHOLD = threshold


def _worker_clean(text: str) -> tuple[str, list[dict[str, Any]]]:
    return fix_transcript_text(text, _WORKER_VOCAB_MAP, _WORKER_VOCAB_LOWER, _WORKER_THRESHOLD)


def process_csv_batch(
    input_csv: Path,
    output_dir: Path,
    prydwen_json: Path | None = None,
    kornblume_arcanists_json: Path | None = None,
    transcript_col: str = "transcript",
    id_col: str = "url",
    min_chars: int = 80,
    min_words: int = 15,
    threshold: int = 85,
    workers: int = 1,
) -> dict[str, Any]:
    """Run prefilter + fuzzy transcript cleaning on a CSV and write audit logs & summary."""
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_csv.open(mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if transcript_col not in fieldnames:
        raise ValueError(f"Không tìm thấy cột '{transcript_col}' trong {input_csv}. Cột hiện có: {fieldnames}")

    kept_rows, rejected_rows, filter_stats = prefilter_rows(
        rows,
        transcript_col=transcript_col,
        id_col=id_col,
        min_chars=min_chars,
        min_words=min_words,
    )

    rejected_csv = output_dir / "prefilter_rejected.csv"
    rej_fields = fieldnames + ["source_row_index", "reject_reason", "matched_ref"]
    with rejected_csv.open(mode="w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rej_fields)
        w.writeheader()
        w.writerows(rejected_rows)

    vocab_map, vocab_lower = build_vocabulary(prydwen_json, kornblume_arcanists_json)
    texts = [strip_caption_noise(r.get(transcript_col, "") or "") for r in kept_rows]
    if workers > 1 and len(texts) >= 20:
        with Pool(processes=workers, initializer=_init_worker, initargs=(vocab_map, vocab_lower, threshold)) as pool:
            cleaned_results = list(pool.imap(_worker_clean, texts, chunksize=8))
    else:
        cleaned_results = [fix_transcript_text(t, vocab_map, vocab_lower, threshold=threshold) for t in texts]

    log_entries: list[dict[str, Any]] = []
    pair_counter: Counter[tuple[str, str]] = Counter()
    rows_modified = 0

    for row, (cleaned_text, reps) in zip(kept_rows, cleaned_results):
        row["transcript_cleaned"] = cleaned_text
        row["replacements_count"] = len(reps)
        if reps:
            rows_modified += 1
        video_ref = row.get(id_col) or row.get("title") or f"row_{row['source_row_index']}"
        for r in reps:
            pair_counter[(r["old"], r["new"])] += 1
            log_entries.append(
                {
                    "row_index": row["source_row_index"],
                    "video_ref": video_ref,
                    "old_phrase": r["old"],
                    "new_term": r["new"],
                    "score": r["score"],
                    "ngram": r["ngram"],
                }
            )

    output_csv = output_dir / "re1999_videos_cleaned.csv"
    out_fields = fieldnames + [
        c for c in ["source_row_index", "transcript_cleaned", "replacements_count"] if c not in fieldnames
    ]
    with output_csv.open(mode="w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        w.writerows(kept_rows)

    log_csv = output_dir / "replacement_log.csv"
    with log_csv.open(mode="w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_index", "video_ref", "old_phrase", "new_term", "score", "ngram"])
        w.writeheader()
        w.writerows(log_entries)

    summary = {
        "input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "rejected_rows": len(rejected_rows),
        "filter_stats": filter_stats,
        "rows_modified_in_fuzzy": rows_modified,
        "total_replacements": len(log_entries),
        "top_replacements": [
            {"old": old, "new": new, "count": count}
            for (old, new), count in pair_counter.most_common(100)
        ],
    }
    summary_json = output_dir / "replacement_summary.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary

"""CLI helper to search, validate, and add entries in data/advise_answers.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "advise_answers.json"


def load_advise_db(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    if not db_path.exists():
        return {"version": "1.0", "nikkes": {}}
    with db_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_advise_db(data: dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def add_dialogue(
    db_path: Path,
    nikke_id: str,
    display_name: str,
    question: str,
    best_answer: str,
    variant_of: str | None = None,
    verified_local: bool = True,
) -> dict[str, Any]:
    """Insert or update an Advise dialogue entry for a Nikke."""
    db = load_advise_db(db_path)
    nikkes = db.setdefault("nikkes", {})
    entry = nikkes.setdefault(
        nikke_id.lower().strip(),
        {"display_name": display_name, "variant_of": variant_of, "dialogues": []},
    )
    entry["dialogues"].append(
        {
            "question": question.strip(),
            "best_answer": best_answer.strip(),
            "points": 120,
            "aliases": [],
            "verified_local": verified_local,
        }
    )
    save_advise_db(db, db_path)
    return db


def search_dialogue(db: dict[str, Any], query: str, limit: int = 5) -> list[tuple[str, str, str, float]]:
    """Fuzzy search across all Nikke questions in the database."""
    hits: list[tuple[str, str, str, float]] = []
    for nikke_id, info in db.get("nikkes", {}).items():
        for dlg in info.get("dialogues", []):
            score = fuzz.token_set_ratio(query.lower(), dlg["question"].lower())
            hits.append((nikke_id, dlg["question"], dlg["best_answer"], float(score)))
    hits.sort(key=lambda item: item[3], reverse=True)
    return hits[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Advise Knowledge Base Helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Search questions by fuzzy text")
    p_search.add_argument("query")

    p_add = sub.add_parser("add", help="Add a +120 dialogue to advise_answers.json")
    p_add.add_argument("--nikke-id", required=True)
    p_add.add_argument("--display-name", required=True)
    p_add.add_argument("--question", required=True)
    p_add.add_argument("--best-answer", required=True)
    p_add.add_argument("--variant-of", default=None)

    args = parser.parse_args()
    if args.cmd == "search":
        db = load_advise_db()
        for nid, q, ans, score in search_dialogue(db, args.query):
            print(f"[{score:5.1f}] ({nid}) Q: {q} -> A: {ans}")
        return 0

    if args.cmd == "add":
        add_dialogue(
            DEFAULT_DB_PATH,
            nikke_id=args.nikke_id,
            display_name=args.display_name,
            question=args.question,
            best_answer=args.best_answer,
            variant_of=args.variant_of,
        )
        print(f"Added dialogue for '{args.nikke_id}'.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

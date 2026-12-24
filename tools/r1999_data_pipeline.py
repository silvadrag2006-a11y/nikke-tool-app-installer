"""CLI pipeline for Reverse: 1999 dataset collection, transcript cleaning, and SFT export."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.transcript_cleaner import process_csv_batch

DEFAULT_SEARCH_QUERIES: tuple[str, ...] = (
    "Reverse 1999 gameplay",
    "Reverse 1999 Limbo gameplay",
    "Reverse 1999 Mane's Bulletin",
    "Reverse 1999 Reveries in the Rain",
    "Reverse 1999 Uttu gameplay",
    "Reverse 1999 boss fight",
    "Reverse 1999 showcase",
    "Reverse 1999 walkthrough",
)


def search_youtube_links(
    queries: tuple[str, ...] = DEFAULT_SEARCH_QUERIES,
    max_total: int = 1000,
    max_per_query: int = 200,
) -> list[dict[str, Any]]:
    """Collect unique YouTube gameplay URLs using yt-dlp (metadata only, no download)."""
    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Thiếu thư viện yt-dlp. Chạy: pip install yt-dlp") from exc

    ydl_opts = {"extract_flat": True, "quiet": True, "no_warnings": True}
    unique: dict[str, dict[str, Any]] = {}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query in queries:
            res = ydl.extract_info(f"ytsearch{max_per_query}:{query}", download=False)
            for entry in (res or {}).get("entries") or []:
                if not entry or "id" not in entry:
                    continue
                vid = str(entry["id"])
                if vid not in unique:
                    unique[vid] = {
                        "title": entry.get("title", "No Title"),
                        "url": f"https://www.youtube.com/watch?v={vid}",
                        "channel": entry.get("uploader", "Unknown"),
                        "duration": entry.get("duration", 0),
                        "transcript": "",
                    }
                    if len(unique) >= max_total:
                        return list(unique.values())
    return list(unique.values())


def export_sft_jsonl(
    knowledge_dir: Path,
    output_jsonl: Path,
) -> int:
    """Export Prydwen skills, Kornblume arcanists, and cleaned transcripts to SFT JSONL."""
    records: list[dict[str, Any]] = []
    sys_msg = "Bạn là trợ lý chiến thuật chuyên sâu về game Reverse: 1999."

    prydwen_path = knowledge_dir / "prydwen_skills.json"
    if prydwen_path.exists():
        raw = json.loads(prydwen_path.read_text(encoding="utf-8-sig"))
        for c in (raw.get("characters") or {}).values():
            name = c.get("name", "Unknown")
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Tổng hợp thông tin, vai trò và bộ kỹ năng của nhân vật {name}."},
                        {"role": "assistant", "content": json.dumps(c, ensure_ascii=False)},
                    ]
                }
            )

    cleaned_csv = knowledge_dir / "re1999_videos_cleaned.csv"
    if cleaned_csv.exists():
        with cleaned_csv.open(mode="r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                txt = (row.get("transcript_cleaned") or "").strip()
                if not txt:
                    continue
                title = row.get("title") or "Gameplay"
                records.append(
                    {
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": f"Phân tích chiến thuật trong video: {title}"},
                            {"role": "assistant", "content": txt},
                        ]
                    }
                )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as out:
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reverse: 1999 Data Collection & Cleaning Pipeline")
    parser.add_argument("--game-id", default="reverse_1999")
    parser.add_argument("--search-youtube", action="store_true", help="Tìm tối đa 1000 link gameplay YouTube")
    parser.add_argument("--max-videos", type=int, default=1000)
    parser.add_argument("--clean-csv", default="", help="Đường dẫn CSV cần tiền lọc + fuzzy clean")
    parser.add_argument("--threshold", type=int, default=85)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--export-sft", action="store_true", help="Xuất train_re1999.jsonl từ dữ liệu đã sạch")
    args = parser.parse_args(argv)

    kb_dir = ROOT_DIR / "games" / args.game_id / "knowledge"

    if args.search_youtube:
        videos = search_youtube_links(max_total=args.max_videos)
        out_csv = kb_dir / "re1999_1000_videos.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open(mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["title", "url", "channel", "duration", "transcript"])
            w.writeheader()
            w.writerows(videos)
        print(f"Đã lưu {len(videos)} video -> {out_csv}")

    if args.clean_csv:
        summary = process_csv_batch(
            input_csv=Path(args.clean_csv),
            output_dir=kb_dir,
            prydwen_json=kb_dir / "prydwen_skills.json",
            kornblume_arcanists_json=kb_dir / "kornblume" / "arcanists.json",
            threshold=args.threshold,
            workers=args.workers,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.export_sft:
        out_jsonl = kb_dir / "train_re1999.jsonl"
        cnt = export_sft_jsonl(kb_dir, out_jsonl)
        print(f"Đã xuất {cnt} mẫu SFT -> {out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI pipeline for Reverse: 1999 dataset collection, transcript cleaning, and SFT export."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

csv.field_size_limit(min(sys.maxsize, 10_000_000))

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


def _parse_vtt_text(raw_vtt: str) -> str:
    """Convert WebVTT subtitle content into clean single-paragraph plain text."""
    lines: list[str] = []
    seen_last = ""
    for raw in (raw_vtt or "").splitlines():
        s = raw.strip()
        if not s or s.startswith("WEBVTT") or s.startswith("Kind:") or s.startswith("Language:"):
            continue
        if "-->" in s or re.fullmatch(r"\d+", s):
            continue
        clean = re.sub(r"<[^>]+>", "", s)
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean and clean != seen_last:
            lines.append(clean)
            seen_last = clean
    return " ".join(lines)


def fetch_youtube_transcripts(
    csv_path: Path,
    limit: int = 100,
    cookies_from_browser: str = "",
    sleep_sec: float = 1.5,
) -> tuple[int, int]:
    """Download English subtitles/auto-captions via yt-dlp into the CSV `transcript` column."""
    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Thiếu thư viện yt-dlp. Chạy: pip install yt-dlp") from exc

    csv_path = Path(csv_path)
    with csv_path.open(mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or ["title", "url", "channel", "duration", "transcript"])
        rows = list(reader)
    if "transcript" not in fieldnames:
        fieldnames.append("transcript")

    fetched = 0
    attempted = 0
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        ydl_opts: dict[str, Any] = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en", "en-US", "en-GB"],
            "subtitlesformat": "vtt",
            "outtmpl": str(tmp / "%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
        }
        if cookies_from_browser.strip():
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser.strip(),)
        else:
            ydl_opts["extractor_args"] = {"youtube": {"player_client": ["android_vr", "web"]}}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            for row in rows:
                if (row.get("transcript") or "").strip():
                    continue
                if attempted >= limit:
                    break
                url = (row.get("url") or "").strip()
                if not url:
                    continue
                attempted += 1
                try:
                    info = ydl.extract_info(url, download=True)
                    vid = str((info or {}).get("id", "")).strip()
                    vtts = sorted(tmp.glob(f"{vid}*.vtt")) if vid else []
                    if vtts:
                        txt = _parse_vtt_text(vtts[0].read_text(encoding="utf-8", errors="ignore"))
                        if txt:
                            row["transcript"] = txt
                            fetched += 1
                except Exception:
                    continue
                time.sleep(max(0.2, sleep_sec))

    with csv_path.open(mode="w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return fetched, attempted


def export_sft_jsonl(
    knowledge_dir: Path,
    output_jsonl: Path,
) -> int:
    """Export clean Vietnamese Q&A (Kornblume, Bloodtithe, Prydwen) + cleaned transcripts to SFT JSONL."""
    from core.autonomous.transcript_cleaner import strip_caption_noise

    records: list[dict[str, Any]] = []
    sys_msg = "Bạn là trợ lý chiến thuật chuyên sâu về game Reverse: 1999. Trả lời tiếng Việt rõ ràng, chính xác."

    # 1. Kornblume Arcanists -> clean Vietnamese Insight & Afflatus Q&A
    korn_path = knowledge_dir / "kornblume" / "arcanists.json"
    if korn_path.exists():
        for a in json.loads(korn_path.read_text(encoding="utf-8-sig")):
            name = str(a.get("Name", "")).strip()
            if not name:
                continue
            rarity = a.get("Rarity", "?")
            aff = a.get("Afflatus", "?")
            ins_lines = []
            for ins in a.get("Insight", []) or []:
                mats = ", ".join(f"{m} x{q}" for m, q in zip(ins.get("Material", []), ins.get("Quantity", [])))
                ins_lines.append(f"- **Insight {ins.get('Id')}:** {mats}")
            ans = f"**{name}** là Arcanist **{rarity}★** hệ **{aff}**.\n" + ("\n".join(ins_lines) if ins_lines else "")
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"Cho biết hệ (Afflatus), độ hiếm và nguyên liệu nâng Insight của {name}."},
                        {"role": "assistant", "content": ans.strip()},
                    ]
                }
            )

    # 2. Bloodtithe archetype & team rotation Q&A
    bt_path = knowledge_dir / "bloodtithe_skills.json"
    if bt_path.exists():
        bt_ans = (
            "**Đội hình Bloodtithe chuẩn (Nautika – Semmelweis – Sentinel – Rubuska):**\n"
            "- **Cơ chế chung:** Tự rút HP chủ động để nạp thanh **Blood Chalice** (tối đa 64 điểm), giữ Ulti của **Nautika** đến thời điểm vàng (`>= 54/64` điểm + có Buff/Array) mới xả.\n"
            "- **Nautika (6★ Spirit - Carry):** Sát thương scale theo Max HP; S2 (`Blood Channel`) tự rút HP nạp Huyết Tế; Ulti xả nuke cực lớn theo điểm Bloodtithe.\n"
            "- **Semmelweis (6★ Mineral - Enabler):** S2 (`Blood Pact Buff`) trừ HP đội để buff & nạp +12 Huyết Tế; Ulti bật Array `Bloody Field`.\n"
            "- **Sentinel (6★ Mineral - Sub-DPS/Enabler):** S1 `[Retribution]` & S2 `[Fresh Wound]` nạp Huyết Tế và hưởng lợi khi đồng đội mất HP.\n"
            "- **Rubuska (6★ Mineral - Sustain/Healer):** Hồi máu theo % Max HP mà không tạo khiên dày cản nạp Bloodtithe; chỉ ưu tiên heal khi HP < 45% hoặc giữ nhịp sống an toàn."
        )
        for q in (
            "Giải thích ngắn gọn rotation team Bloodtithe (Nautika, Semmelweis, Sentinel, Rubuska).",
            "Cơ chế Bloodtithe và cách căn thời điểm xả Ultimate của Nautika?",
            "Vai trò của Semmelweis, Sentinel và Rubuska trong đội hình Bloodtithe là gì?",
        ):
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": bt_ans},
                    ]
                }
            )

    # 3. Meta teams seed
    meta_path = knowledge_dir / "meta_teams_seed.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            for t in meta.get("teams", []) if isinstance(meta, dict) else meta:
                tname = t.get("name", "Team")
                core = ", ".join(t.get("core", []))
                notes = t.get("notes", "")
                records.append(
                    {
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": f"Gợi ý đội hình {tname} trong Reverse: 1999."},
                            {"role": "assistant", "content": f"**{tname}**: Khung chính gồm **{core}**. {notes}".strip()},
                        ]
                    }
                )
        except Exception:
            pass

    # 4. Cleaned YouTube commentary (stripped of >> and [music])
    cleaned_csv = knowledge_dir / "datasets" / "re1999_videos_cleaned.csv"
    if not cleaned_csv.exists():
        cleaned_csv = knowledge_dir / "re1999_videos_cleaned.csv"
    if cleaned_csv.exists():
        with cleaned_csv.open(mode="r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                txt = strip_caption_noise(row.get("transcript_cleaned") or "")
                if len(txt) < 180:
                    continue
                title = row.get("title") or "Gameplay"
                records.append(
                    {
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": f"Tóm tắt nội dung gameplay Reverse: 1999 từ video: {title}"},
                            {"role": "assistant", "content": txt[:2200]},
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
    parser.add_argument("--fetch-transcripts", action="store_true", help="Tải phụ đề tiếng Anh từ CSV YouTube bằng yt-dlp")
    parser.add_argument("--limit", type=int, default=100, help="Số video tối đa tải phụ đề mỗi lượt")
    parser.add_argument("--cookies-from-browser", default="", help="Tên trình duyệt lấy cookie cho yt-dlp (vd: chrome, edge)")
    parser.add_argument("--clean-csv", default="", help="Đường dẫn CSV cần tiền lọc + fuzzy clean")
    parser.add_argument("--threshold", type=int, default=85)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--export-sft", action="store_true", help="Xuất train_re1999.jsonl từ dữ liệu đã sạch")
    args = parser.parse_args(argv)

    kb_dir = ROOT_DIR / "games" / args.game_id / "knowledge"
    ds_dir = kb_dir / "datasets"

    if args.search_youtube:
        videos = search_youtube_links(max_total=args.max_videos)
        out_csv = ds_dir / "re1999_1000_videos.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open(mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["title", "url", "channel", "duration", "transcript"])
            w.writeheader()
            w.writerows(videos)
        print(f"Đã lưu {len(videos)} video -> {out_csv}")

    if args.fetch_transcripts:
        target_csv = Path(args.clean_csv) if args.clean_csv else (ds_dir / "re1999_1000_videos.csv")
        fetched, attempted = fetch_youtube_transcripts(
            target_csv,
            limit=args.limit,
            cookies_from_browser=args.cookies_from_browser,
        )
        print(f"Đã tải transcript cho {fetched}/{attempted} video -> {target_csv}")

    if args.clean_csv:
        summary = process_csv_batch(
            input_csv=Path(args.clean_csv),
            output_dir=ds_dir,
            prydwen_json=kb_dir / "prydwen_skills.json",
            kornblume_arcanists_json=kb_dir / "kornblume" / "arcanists.json",
            threshold=args.threshold,
            workers=args.workers,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.export_sft:
        ds_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = ds_dir / "train_re1999.jsonl"
        cnt = export_sft_jsonl(kb_dir, out_jsonl)
        print(f"Đã xuất {cnt} mẫu SFT -> {out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

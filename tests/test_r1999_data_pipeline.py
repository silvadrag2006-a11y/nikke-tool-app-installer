from __future__ import annotations

import csv
import json
from pathlib import Path

from core.autonomous.transcript_cleaner import (
    build_vocabulary,
    fix_transcript_text,
    prefilter_rows,
    process_csv_batch,
)
from tools.r1999_data_pipeline import export_sft_jsonl


def test_build_vocabulary_and_fuzzy_fix_pdf_sample() -> None:
    arcanists_path = Path(__file__).resolve().parents[1] / "games" / "reverse_1999" / "knowledge" / "kornblume" / "arcanists.json"
    vocab_map, vocab_lower = build_vocabulary(kornblume_arcanists_json=arcanists_path)
    assert "kaalaa baunaa" in vocab_map
    assert "tooth fairy" in vocab_map
    assert "bloodtithe" in vocab_map

    sample = (
        "In this Limbow run, I am using Kalaa Baunaa with Toth Fairy and Isold. "
        "Make sure to equip the right Psychub and upgrade her Resonan to level 10."
    )
    fixed, reps = fix_transcript_text(sample, vocab_map, vocab_lower, threshold=82)
    assert "Limbo" in fixed
    assert "Kaalaa Baunaa" in fixed
    assert "Tooth Fairy" in fixed
    assert "Isolde" in fixed
    assert "Psychube" in fixed
    assert "Resonance" in fixed
    assert len(reps) >= 6


def test_prefilter_and_batch_clean_and_sft_export(tmp_path: Path) -> None:
    long_ok = (
        "In this Limbow showcase we use Nautika and Semmelweis in a Bloodtithe team "
        "to clear Reveries in the Rain with high Moxie and Psychub optimization and full rotation analysis for every turn."
    )
    rows = [
        {"title": "Empty", "url": "u1", "transcript": "   [Music]  "},
        {"title": "Short", "url": "u2", "transcript": "hello guys"},
        {"title": "Good1", "url": "u3", "transcript": long_ok},
        {"title": "DupID", "url": "u3", "transcript": long_ok + " extra words"},
        {"title": "DupTxt", "url": "u4", "transcript": long_ok},
    ]
    kept, rej, stats = prefilter_rows(rows)
    assert len(kept) == 1
    assert len(rej) == 4
    assert stats["empty_or_noise"] == 1
    assert stats["too_short"] == 1
    assert stats["duplicate_id"] == 1
    assert stats["duplicate_text"] == 1

    in_csv = tmp_path / "videos.csv"
    with in_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["title", "url", "transcript"])
        w.writeheader()
        w.writerows(rows)

    kb_dir = tmp_path / "kb"
    arcanists_path = Path(__file__).resolve().parents[1] / "games" / "reverse_1999" / "knowledge" / "kornblume" / "arcanists.json"
    summary = process_csv_batch(
        input_csv=in_csv,
        output_dir=kb_dir,
        kornblume_arcanists_json=arcanists_path,
        threshold=82,
        workers=1,
    )
    assert summary["input_rows"] == 5
    assert summary["kept_rows"] == 1
    assert summary["rejected_rows"] == 4
    assert (kb_dir / "re1999_videos_cleaned.csv").exists()
    assert (kb_dir / "prefilter_rejected.csv").exists()
    assert (kb_dir / "replacement_log.csv").exists()
    assert (kb_dir / "replacement_summary.json").exists()

    sft_path = kb_dir / "train_re1999.jsonl"
    cnt = export_sft_jsonl(kb_dir, sft_path)
    assert cnt == 1
    line = json.loads(sft_path.read_text(encoding="utf-8").splitlines()[0])
    assert len(line["messages"]) == 3
    assert "Limbo" in line["messages"][2]["content"]


def test_parse_vtt_text_strips_timestamps_and_duplicates() -> None:
    from tools.r1999_data_pipeline import _parse_vtt_text

    raw_vtt = (
        "WEBVTT\nKind: captions\nLanguage: en\n\n"
        "1\n00:00:01.000 --> 00:00:03.000\n"
        "<c>In this Limbo run</c>\n"
        "00:00:03.000 --> 00:00:05.000\n"
        "In this Limbo run\n"
        "00:00:05.000 --> 00:00:08.000\n"
        "we use Nautika Bloodtithe.\n"
    )
    assert _parse_vtt_text(raw_vtt) == "In this Limbo run we use Nautika Bloodtithe."

from __future__ import annotations

import json
from pathlib import Path

from core.autonomous.gemini_chat import (
    GeminiChatStore,
    build_r1999_context,
    send_gemini_chat,
)
from core.autonomous.passive_observer import (
    _extract_character_from_ocr,
    upsert_roster_entry,
)


def _setup_mock_game_dir(tmp_path: Path) -> Path:
    game_dir = tmp_path / "reverse_1999"
    kb_dir = game_dir / "knowledge" / "kornblume"
    kb_dir.mkdir(parents=True)

    (kb_dir / "arcanists.json").write_text(
        json.dumps(
            [
                {
                    "Name": "6",
                    "Rarity": 6,
                    "Afflatus": "Intellect",
                    "Insight": [
                        {"Id": 1, "Material": ["Sharpodonty", "Page of Star"], "Quantity": [18000, 6]}
                    ],
                },
                {
                    "Name": "Tooth Fairy",
                    "Rarity": 6,
                    "Afflatus": "Star",
                    "Insight": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    (kb_dir / "psychubes.json").write_text(
        json.dumps([{"Name": "Balance, Please", "Rarity": 6}]),
        encoding="utf-8",
    )
    (kb_dir / "items.json").write_text(
        json.dumps([{"Name": "Page of Star", "Rarity": 3, "Category": "Insight"}]),
        encoding="utf-8",
    )
    (game_dir / "knowledge" / "roster.json").write_text(
        json.dumps(
            {
                "characters": [
                    {"name": "6", "insight": 3, "level": 30, "resonance_lv": 10},
                    {"name": "Tooth Fairy", "insight": 2, "level": 50, "resonance_lv": 7},
                ]
            }
        ),
        encoding="utf-8",
    )
    return game_dir


def test_gemini_chat_store_crud_and_persistence(tmp_path: Path) -> None:
    store_path = tmp_path / "gemini_chats.json"
    store = GeminiChatStore(store_path)
    assert store.list_sessions() == []

    s1 = store.create_session(model="3.5-flash-lite")
    assert s1["title"] == "Cuộc trò chuyện mới"

    msg = store.append_message(
        s1["id"],
        "user",
        "Build nhân vật 6 như thế nào cho tối ưu?",
    )
    assert msg is not None
    # Auto-title from first user message
    assert store.get_session(s1["id"])["title"].startswith("Build nhân vật 6")

    store.append_message(
        s1["id"],
        "model",
        "Dùng Balance, Please và Resonance 10.",
        usage={"prompt_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        sources=[("Prydwen", "https://www.prydwen.gg/re1999/")],
    )
    assert store.get_session(s1["id"])["usage"]["total_tokens"] == 165

    assert store.rename_session(s1["id"], "  Hướng dẫn 6  ") is True
    assert store.get_session(s1["id"])["title"] == "Hướng dẫn 6"
    assert store.rename_session(s1["id"], "   ") is False

    s2 = store.create_session(title="Team Limbo", model="hydrogen")
    sessions = store.list_sessions()
    assert [s["id"] for s in sessions] == [s2["id"], s1["id"]]

    # Reload from disk
    reloaded = GeminiChatStore(store_path)
    assert len(reloaded.list_sessions()) == 2
    assert reloaded.delete_session(s1["id"]) is True
    assert reloaded.delete_session("nonexistent") is False
    assert len(reloaded.list_sessions()) == 1


def test_build_r1999_context_grounding(tmp_path: Path) -> None:
    game_dir = _setup_mock_game_dir(tmp_path)

    # Single-char name '6' should match standalone '6', not '60'
    ctx_60 = build_r1999_context("Level 60 cần gì?", game_dir)
    assert "[Arcanist] 6" not in ctx_60

    ctx = build_r1999_context("Build 6 với Balance, Please và Page of Star?", game_dir)
    assert "[LOCAL KORNBLUME DB & ROSTER]" in ctx
    assert "[Arcanist] 6 (6★ Intellect)" in ctx
    assert "[Psychube] Balance, Please (6★)" in ctx
    assert "[Item] Page of Star" in ctx
    assert "[My Roster] 6 (I3 Lv.30, Res.10)" in ctx

    ctx_team = build_r1999_context("Gợi ý team từ roster của tôi", game_dir)
    assert "[My Roster (2 chars, sample)]" in ctx_team


def test_send_gemini_chat_mocked(monkeypatch, tmp_path: Path) -> None:
    game_dir = _setup_mock_game_dir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")

    captured: dict = {}

    def fake_urlopen(req, timeout_sec=45.0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return {
            "candidates": [
                {
                    "content": {"parts": [{"text": "6 rất mạnh ở vai trò Support."}]},
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"title": "Prydwen 6", "uri": "https://www.prydwen.gg/re1999/characters/6"}}
                        ]
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 20,
                "totalTokenCount": 70,
            },
        }

    monkeypatch.setattr("core.autonomous.gemini_chat.urlopen_json_with_retry", fake_urlopen)

    reply = send_gemini_chat(
        [{"role": "user", "text": "Đánh giá 6"}],
        model="hydrogen",
        game_dir=game_dir,
        use_db_context=True,
        use_web_search=True,
    )
    assert "gemini-4-hydrogen" in captured["url"]
    assert captured["body"]["tools"] == [{"google_search": {}}]
    assert "[Arcanist] 6" in captured["body"]["contents"][-1]["parts"][0]["text"]
    assert reply.text == "6 rất mạnh ở vai trò Support."
    assert reply.total_tokens == 70
    assert reply.sources == [("Prydwen 6", "https://www.prydwen.gg/re1999/characters/6")]


def test_extract_character_from_ocr_and_upsert(tmp_path: Path) -> None:
    known = ["6", "Tooth Fairy", "Anjo Nala"]

    # Non-detail screen should return None
    assert _extract_character_from_ocr(["Home", "Crew", "Wilderness"], known) is None

    # Valid detail screen (even when Psychube Lv.50 appears before Resonance Lv.10)
    lines = [
        "6",
        "Insight III",
        "30/60",
        "Personal Stats",
        "Bond 100%",
        "Psychube Lv.50",
        "Resonance Lv.10",
        "Portrait",
    ]
    parsed = _extract_character_from_ocr(lines, known)
    assert parsed == {
        "name": "6",
        "insight": 3,
        "level": 30,
        "bond_pct": 100,
        "resonance_lv": 10,
        "psychube_lv": 50,
    }

    roster_path = tmp_path / "roster.json"
    changed, summary = upsert_roster_entry(roster_path, parsed)
    assert changed is True
    assert "6 (I3 Lv.30, Res.10)" in summary

    # Second upsert with identical values should be a no-op
    changed2, _ = upsert_roster_entry(roster_path, parsed)
    assert changed2 is False

    # Updating level preserves existing fields
    changed3, _ = upsert_roster_entry(roster_path, {"name": "6", "level": 40})
    assert changed3 is True
    data = json.loads(roster_path.read_text(encoding="utf-8"))
    assert data["characters"][0]["level"] == 40
    assert data["characters"][0]["resonance_lv"] == 10


def test_send_gemini_chat_attachments_and_429_fallback(monkeypatch, tmp_path: Path) -> None:
    import io
    import urllib.error

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Team Bloodtithe notes", encoding="utf-8")

    called_urls: list[str] = []
    captured_bodies: list[dict] = []

    def fake_urlopen(req, timeout_sec=60.0, max_retries=2, base_delay_sec=1.5):
        called_urls.append(req.full_url)
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        if "gemini-3.5-flash-lite" in req.full_url:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {},
                io.BytesIO(b'{"error":{"message":"Quota exceeded for 3.5-flash-lite"}}'),
            )
        return {
            "candidates": [{"content": {"parts": [{"text": "Đã nhận ảnh và ghi chú."}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18},
        }

    monkeypatch.setattr("core.autonomous.gemini_chat.urlopen_json_with_retry", fake_urlopen)

    reply = send_gemini_chat(
        [
            {
                "role": "user",
                "text": "Xem ảnh và file này",
                "attachments": [
                    {"path": str(img_path), "name": "shot.png", "mime": "image/png"},
                    {"path": str(txt_path), "name": "notes.txt", "mime": "text/plain"},
                ],
            }
        ],
        model="3.5-flash-lite",
        use_db_context=False,
        use_web_search=True,
    )
    assert len(called_urls) == 2
    assert "gemini-2.5-flash" in called_urls[1]
    assert reply.model_id == "gemini-2.5-flash"
    assert reply.text == "Đã nhận ảnh và ghi chú."
    parts = captured_bodies[1]["contents"][0]["parts"]
    assert any("inlineData" in p and p["inlineData"]["mimeType"] == "image/png" for p in parts)
    assert any("Team Bloodtithe notes" in p.get("text", "") for p in parts)


def test_model_catalog_normalization_and_list_models(monkeypatch) -> None:
    from core.autonomous.gemini_chat import list_available_gemini_models, normalize_chat_model_choice

    assert normalize_chat_model_choice("gemini-2.5-flash [Free/Paid]") == "gemini-2.5-flash"
    assert normalize_chat_model_choice("gemini-4-hydrogen [Paid Tier 1+]") == "gemini-4-hydrogen"
    assert normalize_chat_model_choice("hydrogen") == "gemini-4-hydrogen"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setattr(
        "core.autonomous.gemini_chat.urlopen_json_with_retry",
        lambda req, timeout_sec=15.0: {
            "models": [
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
            ]
        },
    )
    models = list_available_gemini_models()
    assert models == ["gemini-2.5-flash", "gemini-4-hydrogen"]


def test_markdown_to_html_rendering() -> None:
    from ui.qt_dashboard import Reverse1999StudioWindow

    md = (
        "## Đội hình Bloodtithe\n"
        "- **Nautika**: DPS chính\n"
        "> Lưu ý HP\n\n"
        "| Nhân vật | Vai trò |\n"
        "| --- | --- |\n"
        "| Semmelweis | Support |\n"
        "```python\nprint('ok')\n```"
    )
    out = Reverse1999StudioWindow._md_to_html(md)
    assert "Đội hình Bloodtithe" in out
    assert "<ul" in out and "<li" in out
    assert "<table" in out and "<th" in out and "<td" in out
    assert "<pre" in out and "print(&#x27;ok&#x27;)" in out


def test_send_ollama_chat_offline_mocked(monkeypatch, tmp_path: Path) -> None:
    game_dir = _setup_mock_game_dir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    captured: dict = {}

    def fake_urlopen(req, timeout_sec=90.0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return {
            "message": {"role": "assistant", "content": "6 dùng Balance, Please."},
            "prompt_eval_count": 40,
            "eval_count": 12,
        }

    monkeypatch.setattr("core.autonomous.gemini_chat.urlopen_json_with_retry", fake_urlopen)
    reply = send_gemini_chat(
        [{"role": "user", "text": "Build 6"}],
        model="ollama:r1999-bot [Local Offline]",
        game_dir=game_dir,
        use_db_context=True,
    )
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["body"]["model"] == "r1999-bot"
    assert "[Arcanist] 6" in captured["body"]["messages"][-1]["content"]
    assert reply.model_id == "ollama:r1999-bot"
    assert reply.total_tokens == 52

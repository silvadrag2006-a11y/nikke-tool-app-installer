"""Reverse: 1999 Gemini AI Chat backend with local Kornblume DB grounding,
Google Search grounding, session CRUD persistence, and token usage tracking.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .kornblume_db import KornblumeDB
from .vlm_providers import load_dotenv_if_present, resolve_gemini_model, urlopen_json_with_retry

R1999_SYSTEM_INSTRUCTION = (
    "Bạn là Trợ Lý Chiến Thuật Reverse: 1999 (St. Pavlov Foundation Assistant) "
    "tích hợp bên trong Reverse: 1999 Companion Studio.\n"
    "- Mọi câu trả lời mặc định đặt trong ngữ cảnh game Reverse: 1999 (trừ khi người dùng hỏi rõ chủ đề khác).\n"
    "- Am hiểu sâu hệ thống: Afflatus (Star, Mineral, Beast, Plant, Spirit, Intellect), Insight I/II/III, "
    "Resonance, Euphoria, Psychubes, Wilderness, Limbo / Artificial Somnambulism, Mane's Bulletin, Reveries in the Rain.\n"
    "- Nếu trong ngữ cảnh có [LOCAL KORNBLUME DB] hoặc [MY ROSTER], hãy ưu tiên dùng số liệu chính xác đó.\n"
    "- Khi cần thông tin meta/tier list/skill/patch mới (Global hoặc CN) mà DB cục bộ chưa có, "
    "hãy dùng công cụ Google Search (ưu tiên Prydwen.gg/re1999, Reverse: 1999 Wiki, Kornblume).\n"
    "- Trả lời bằng tiếng Việt rõ ràng, súc tích, có cấu trúc gạch đầu dòng dễ đọc."
)

CHAT_MODEL_OPTIONS: tuple[str, ...] = (
    "3.5-flash-lite",
    "3.6-flash",
    "3.8-flash",
    "hydrogen",
    "neon",
    "argon",
    "carbon",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)


@dataclass
class ChatReply:
    text: str
    model_id: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    sources: list[tuple[str, str]] = field(default_factory=list)


class GeminiChatStore:
    """JSON-backed CRUD store for multi-session Gemini chat history."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.store_path.exists():
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict) and isinstance(raw.get("sessions"), list):
                    return raw
            except Exception:
                pass
        return {"sessions": []}

    def _save(self) -> None:
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.store_path)

    def list_sessions(self) -> list[dict[str, Any]]:
        return sorted(
            self._data["sessions"],
            key=lambda s: float(s.get("updated_at", 0.0)),
            reverse=True,
        )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        for s in self._data["sessions"]:
            if s.get("id") == session_id:
                return s
        return None

    def create_session(self, title: str = "Cuộc trò chuyện mới", model: str = "3.5-flash-lite") -> dict[str, Any]:
        now = time.time()
        sess = {
            "id": uuid.uuid4().hex[:10],
            "title": title,
            "model": model,
            "created_at": now,
            "updated_at": now,
            "usage": {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "messages": [],
        }
        self._data["sessions"].append(sess)
        self._save()
        return sess

    def rename_session(self, session_id: str, new_title: str) -> bool:
        sess = self.get_session(session_id)
        if not sess:
            return False
        cleaned = new_title.strip()
        if not cleaned:
            return False
        sess["title"] = cleaned[:80]
        sess["updated_at"] = time.time()
        self._save()
        return True

    def delete_session(self, session_id: str) -> bool:
        before = len(self._data["sessions"])
        self._data["sessions"] = [s for s in self._data["sessions"] if s.get("id") != session_id]
        if len(self._data["sessions"]) == before:
            return False
        self._save()
        return True

    def set_model(self, session_id: str, model: str) -> None:
        sess = self.get_session(session_id)
        if sess:
            sess["model"] = model
            self._save()

    def append_message(
        self,
        session_id: str,
        role: str,
        text: str,
        usage: dict[str, int] | None = None,
        sources: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any] | None:
        sess = self.get_session(session_id)
        if not sess:
            return None
        msg: dict[str, Any] = {
            "role": role,
            "text": text,
            "time": datetime.now().strftime("%H:%M"),
        }
        if usage:
            msg["usage"] = usage
            u_tot = sess.setdefault("usage", {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0})
            u_tot["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
            u_tot["output_tokens"] += int(usage.get("output_tokens", 0))
            u_tot["total_tokens"] += int(usage.get("total_tokens", 0))
        if sources:
            msg["sources"] = [[t, u] for t, u in sources]

        sess["messages"].append(msg)
        if role == "user" and len(sess["messages"]) == 1 and sess.get("title") == "Cuộc trò chuyện mới":
            first_line = text.strip().splitlines()[0][:42]
            if first_line:
                sess["title"] = first_line + ("..." if len(text.strip()) > 42 else "")
        sess["updated_at"] = time.time()
        self._save()
        return msg


def build_r1999_context(prompt: str, game_dir: Path) -> str:
    """Extract matching Reverse: 1999 Arcanist/Item/Psychube/Roster facts for grounding."""
    low = (prompt or "").lower()
    if not low:
        return ""

    db_dir = game_dir / "knowledge" / "kornblume"
    roster_path = game_dir / "knowledge" / "roster.json"
    chunks: list[str] = []

    if db_dir.exists():
        try:
            db = KornblumeDB(db_dir)
            matched_arcs: list[dict[str, Any]] = []
            for a in db.arcanists:
                name = str(a.get("Name", "")).strip()
                if not name:
                    continue
                if len(name) == 1:
                    if re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", low):
                        matched_arcs.append(a)
                elif name.lower() in low:
                    matched_arcs.append(a)
                if len(matched_arcs) >= 4:
                    break

            for a in matched_arcs:
                ins_summary = []
                for ins in a.get("Insight", []) or []:
                    mats = ", ".join(
                        f"{m} x{q}" for m, q in zip(ins.get("Material", []), ins.get("Quantity", []))
                    )
                    ins_summary.append(f"I{ins.get('Id')}: {mats}")
                chunks.append(
                    f"[Arcanist] {a.get('Name')} ({a.get('Rarity')}★ {a.get('Afflatus')}) | "
                    + " ; ".join(ins_summary)
                )

            matched_psy = [
                p for p in db.psychubes if p.get("Name") and str(p["Name"]).lower() in low
            ][:3]
            for p in matched_psy:
                chunks.append(f"[Psychube] {p.get('Name')} ({p.get('Rarity')}★)")

            matched_items = [
                it for it in db.items if it.get("Name") and str(it["Name"]).lower() in low
            ][:4]
            for it in matched_items:
                chunks.append(f"[Item] {it.get('Name')} (Rarity {it.get('Rarity')}, {it.get('Category', '')})")
        except Exception:
            pass

    if roster_path.exists():
        try:
            rraw = json.loads(roster_path.read_text(encoding="utf-8-sig"))
            chars = rraw.get("characters", [])
            if chars:
                owned_hits = [
                    f"{c.get('name')} (I{c.get('insight', 0)} Lv.{c.get('level', 1)}, Res.{c.get('resonance_lv', 0)})"
                    for c in chars
                    if c.get("name") and str(c["name"]).lower() in low
                ]
                if owned_hits:
                    chunks.append("[My Roster] " + ", ".join(owned_hits[:6]))
                elif any(k in low for k in ("team", "đội hình", "đội", "roster", "tài khoản", "nhân vật tôi")):
                    top_chars = [
                        f"{c.get('name')}(I{c.get('insight', 0)} Lv.{c.get('level', 1)})"
                        for c in chars[:18]
                        if c.get("name")
                    ]
                    if top_chars:
                        chunks.append(f"[My Roster ({len(chars)} chars, sample)] " + ", ".join(top_chars))
        except Exception:
            pass

    if not chunks:
        return ""
    return "[LOCAL KORNBLUME DB & ROSTER]\n" + "\n".join(chunks)


def send_gemini_chat(
    messages: list[dict[str, Any]],
    model: str = "3.5-flash-lite",
    game_dir: Path | None = None,
    use_db_context: bool = True,
    use_web_search: bool = True,
    timeout_sec: float = 45.0,
) -> ChatReply:
    """Send multi-turn chat history to Gemini API and return text, usage & web sources."""
    load_dotenv_if_present()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thiếu GEMINI_API_KEY trong file .env")

    model_id = resolve_gemini_model(model)
    contents: list[dict[str, Any]] = []

    recent = messages[-16:]
    for idx, m in enumerate(recent):
        role = "model" if m.get("role") == "model" else "user"
        txt = str(m.get("text", ""))
        if idx == len(recent) - 1 and role == "user" and use_db_context and game_dir is not None:
            ctx = build_r1999_context(txt, game_dir)
            if ctx:
                txt = f"{ctx}\n\n[CÂU HỎI]\n{txt}"
        contents.append({"role": role, "parts": [{"text": txt}]})

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": R1999_SYSTEM_INSTRUCTION}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.6},
    }
    if use_web_search:
        payload["tools"] = [{"google_search": {}}]

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urlopen_json_with_retry(req, timeout_sec=timeout_sec)

    candidates = resp.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini không trả về nội dung: {json.dumps(resp, ensure_ascii=False)[:300]}")

    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    reply_text = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
    if not reply_text:
        reply_text = "(Không có nội dung phản hồi)"

    um = resp.get("usageMetadata") or {}
    sources: list[tuple[str, str]] = []
    gm = cand.get("groundingMetadata") or {}
    for ch in gm.get("groundingChunks") or []:
        web = ch.get("web") or {}
        u = str(web.get("uri", "")).strip()
        t = str(web.get("title", "")).strip() or u
        if u and (t, u) not in sources:
            sources.append((t, u))

    return ChatReply(
        text=reply_text,
        model_id=model_id,
        prompt_tokens=int(um.get("promptTokenCount", 0) or 0),
        output_tokens=int(um.get("candidatesTokenCount", 0) or 0),
        total_tokens=int(um.get("totalTokenCount", 0) or 0),
        sources=sources[:6],
    )

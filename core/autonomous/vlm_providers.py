"""Pluggable Vision LLM adapters (Gemini API & local Ollama) for HybridAnalyzer."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def urlopen_json_with_retry(
    req: urllib.request.Request,
    timeout_sec: float = 30.0,
    max_retries: int = 4,
    base_delay_sec: float = 2.0,
) -> dict[str, Any]:
    """Execute an HTTP JSON request with exponential backoff on transient 429/5xx errors."""
    retryable_codes = {429, 500, 502, 503, 504}
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in retryable_codes or attempt == max_retries - 1:
                raise
            wait = base_delay_sec * (2 ** attempt)
            print(f"  [retry {attempt + 1}/{max_retries - 1}] HTTP {exc.code}, waiting {wait:.1f}s...")
            time.sleep(wait)
        except urllib.error.URLError as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            wait = base_delay_sec * (2 ** attempt)
            print(f"  [retry {attempt + 1}/{max_retries - 1}] network error, waiting {wait:.1f}s...")
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc

import cv2
import numpy as np

from .screen_prober import HotspotCandidate

GEMINI_MODEL_PRESETS: dict[str, str] = {
    "3.5-flash-lite": "gemini-3.5-flash-lite",
    "flash-lite": "gemini-3.5-flash-lite",
    "3.6-flash": "gemini-3.6-flash",
    "3.8-flash": "gemini-3.8-flash",
    "hydrogen": "gemini-4-hydrogen",
    "neon": "gemini-4-neon",
    "argon": "gemini-4-argon",
    "carbon": "gemini-4-carbon",
}


def resolve_gemini_model(model: str) -> str:
    """Resolve a short preset alias (e.g. 'hydrogen') or return the model code verbatim."""
    raw = (model or "").strip()
    if not raw:
        return "gemini-3.5-flash-lite"
    return GEMINI_MODEL_PRESETS.get(raw.lower(), raw)


def load_dotenv_if_present(env_path: Path | None = None) -> list[str]:
    """Load simple KEY=VALUE lines from .env into os.environ without overriding existing vars."""
    if env_path is None:
        env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        return []
    loaded: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.lower().startswith("$env:"):
            key = key[5:].strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
            loaded.append(key)
    return loaded


def encode_frame_jpeg_base64(
    frame: np.ndarray,
    max_width: int = 960,
    jpeg_quality: int = 75,
) -> str:
    """Downscale and JPEG-compress a frame before base64 encoding to minimize VLM tokens."""
    h, w = frame.shape[:2]
    if w > max_width and max_width > 0:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for Vision LLM.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_ui_analysis_prompt(ocr_lines: list[str], candidates: list[HotspotCandidate]) -> str:
    """Build a compact structured-JSON prompt for Reverse: 1999 screen analysis."""
    cand_preview = [
        {"box_norm": [round(v, 3) for v in c.box_norm], "ocr": c.ocr_text, "src": c.source}
        for c in candidates[:25]
    ]
    ocr_preview = ocr_lines[:25]
    return (
        "Analyze this Reverse: 1999 game screenshot. Return ONLY a single valid JSON object "
        "with no markdown fences, matching this schema:\n"
        "{\n"
        '  "screen_id": "short_snake_case_id",\n'
        '  "screen_type": "lobby|stage_select|combat|event_map|wilderness|puzzle|popup|gacha|shop|unknown",\n'
        '  "display_name": "Short readable name",\n'
        '  "mode_type": "auto_farm|semi_auto|manual_or_guided|forbidden|unknown",\n'
        '  "scrollable_hints": ["left"|"right"|"up"|"down"],\n'
        '  "input_cost": {"cellular_activity": 25},\n'
        '  "output_rewards": ["dust"],\n'
        '  "hotspots": [\n'
        '    {"box_norm": [x1,y1,x2,y2], "label": "text", '
        '"semantic_role": "nav|back|close|farm|replay|battle|gacha|shop|unknown", '
        '"risk_level": "safe|caution|forbidden"}\n'
        "  ]\n"
        "}\n"
        "Mark any Summon/Gacha/Shop/Bank/Clear Drop/Purchase/Reset/Delete button as risk_level='forbidden'.\n"
        "Set mode_type='semi_auto' for main lobby / menu navigation screens, 'manual_or_guided' ONLY for puzzles or creative building.\n"
        "Every box_norm MUST be 4 floats strictly in [0.0, 1.0] as [left, top, right, bottom] with left < right and top < bottom.\n"
        f"OCR lines: {json.dumps(ocr_preview, ensure_ascii=False)}\n"
        f"Probed candidates: {json.dumps(cand_preview, ensure_ascii=False)}"
    )


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM text response (strips optional code fences)."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Vision LLM response JSON must be an object.")
    return data


class GeminiVisionProvider:
    """Gemini API Vision provider reading GEMINI_API_KEY from environment variables."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        max_width: int = 960,
        jpeg_quality: int = 75,
        timeout_sec: float = 30.0,
    ) -> None:
        if api_key is None:
            load_dotenv_if_present()
        self.api_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError(
                "Missing GEMINI_API_KEY environment variable. "
                "Set it in your shell or pass api_key explicitly (never commit keys to git)."
            )
        self.model = resolve_gemini_model(model)
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.timeout_sec = timeout_sec

    def analyze_screen(
        self,
        frame: np.ndarray,
        ocr_lines: list[str],
        candidates: list[HotspotCandidate],
    ) -> dict[str, Any]:
        b64_img = encode_frame_jpeg_base64(frame, max_width=self.max_width, jpeg_quality=self.jpeg_quality)
        prompt = build_ui_analysis_prompt(ocr_lines, candidates)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            raw_resp = urlopen_json_with_retry(req, timeout_sec=self.timeout_sec)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

        parts = raw_resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts)
        return parse_json_object(text)


class OllamaVisionProvider:
    """Local Vision LLM adapter using Ollama's /api/chat endpoint (0 API token cost)."""

    def __init__(
        self,
        model: str = "qwen2.5vl:7b",
        base_url: str = "http://localhost:11434",
        max_width: int = 896,
        jpeg_quality: int = 72,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.timeout_sec = timeout_sec

    def analyze_screen(
        self,
        frame: np.ndarray,
        ocr_lines: list[str],
        candidates: list[HotspotCandidate],
    ) -> dict[str, Any]:
        b64_img = encode_frame_jpeg_base64(frame, max_width=self.max_width, jpeg_quality=self.jpeg_quality)
        prompt = build_ui_analysis_prompt(ocr_lines, candidates)
        url = f"{self.base_url}/api/chat"
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [b64_img],
                }
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw_resp = json.loads(resp.read().decode("utf-8"))
        content = str(raw_resp.get("message", {}).get("content", ""))
        return parse_json_object(content)

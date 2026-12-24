"""Gameplay video & YouTube analyzer for building Reverse: 1999 combat datasets and training ActionPolicyNN."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.vision.matcher import frame_diff_ratio

from .action_policy_nn import ActionPolicyNN, extract_hotspot_features
from .auto_player import AutoPlayConfig, classify_screen_and_decide
from .card_vision import detect_hand_cards
from .ui_graph import Hotspot, ScreenNode
from .vlm_providers import load_dotenv_if_present, resolve_gemini_model, urlopen_json_with_retry


def analyze_local_video(
    video_path: Path,
    output_jsonl: Path,
    max_frames: int = 30,
    diff_threshold: float = 0.10,
) -> int:
    """Extract distinct combat key-frames from a local MP4/WebM clip into a JSONL dataset."""
    from core.ocr.ocr_engine import OcrEngine

    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {vp}")

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {vp}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * 0.8)))
    ocr = OcrEngine()
    cfg = AutoPlayConfig(mode="bloodtithe")
    prev_small: np.ndarray | None = None
    samples: list[dict[str, Any]] = []

    frame_idx = 0
    try:
        while len(samples) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            if prev_small is not None and frame_diff_ratio(prev_small, small) < diff_threshold:
                continue
            prev_small = small

            norm = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
            boxes = ocr.read_boxes(norm)
            hand = detect_hand_cards(norm)
            dec = classify_screen_and_decide(boxes, cfg, runs_done=0, norm_bgr=norm)
            samples.append(
                {
                    "source": vp.name,
                    "frame_idx": frame_idx,
                    "screen_state": dec.screen_state,
                    "hand_count": len(hand),
                    "action": dec.action,
                    "target_xy": list(dec.target_xy) if dec.target_xy else None,
                    "label": dec.label,
                    "reason": dec.reason,
                    "reward": 1.0 if dec.action in ("click", "drag") else 0.0,
                }
            )
    finally:
        cap.release()

    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("a", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    return len(samples)


def analyze_youtube_url_with_gemini(
    youtube_url: str,
    output_jsonl: Path,
    model: str = "gemini-2.5-flash",
    timeout_sec: float = 90.0,
) -> int:
    """Ask Gemini to extract turn-by-turn Reverse: 1999 gameplay decisions from a YouTube URL."""
    load_dotenv_if_present()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thiếu GEMINI_API_KEY trong file .env")

    prompt = (
        "Watch this Reverse: 1999 combat gameplay video. Extract up to 20 key player combat decisions "
        "(including card plays, merges, target selection modals, versatile/choice modals, and Bloodtithe Ultimate timing). "
        "Return ONLY a JSON array of objects, each with keys: "
        '{"screen_state": "combat|combat_target|combat_choice|victory", '
        '"action": "click|drag", "target_xy": [x_1280, y_720], "label": "short_label", "reason": "tactical_reason"}.'
    )
    mid = resolve_gemini_model(model)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"fileData": {"fileUri": youtube_url.strip()}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.2},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mid}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urlopen_json_with_retry(req, timeout_sec=timeout_sec)
    parts = ((resp.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    raw_txt = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
    m = re.search(r"\[.*\]", raw_txt, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Gemini không trả về mảng JSON hợp lệ từ video YouTube.")
    items = json.loads(m.group(0))
    if not isinstance(items, list):
        return 0

    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with output_jsonl.open("a", encoding="utf-8") as fh:
        for it in items:
            if not isinstance(it, dict):
                continue
            it["source"] = youtube_url.strip()
            it["reward"] = 1.0
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
            added += 1
    return added


def train_policy_from_dataset(
    dataset_path: Path,
    model_path: Path,
    epochs: int = 3,
) -> tuple[int, Path]:
    """Train/update `ActionPolicyNN` from collected combat JSONL samples and save weights."""
    dp = Path(dataset_path)
    if not dp.exists():
        raise FileNotFoundError(f"Chưa có dataset: {dp}")

    policy = ActionPolicyNN.load(model_path) if Path(model_path).exists() else ActionPolicyNN()
    samples: list[dict[str, Any]] = []
    for line in dp.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            samples.append(json.loads(line))
        except Exception:
            pass

    trained = 0
    for _ in range(max(1, epochs)):
        for s in samples:
            xy = s.get("target_xy")
            if not isinstance(xy, list) or len(xy) != 2:
                continue
            nx = max(0.0, min(1.0, float(xy[0]) / 1280.0))
            ny = max(0.0, min(1.0, float(xy[1]) / 720.0))
            hs = Hotspot(
                hotspot_id=f"ds_{trained}",
                box_norm=(max(0.0, nx - 0.04), max(0.0, ny - 0.04), min(1.0, nx + 0.04), min(1.0, ny + 0.04)),
                label=str(s.get("label", "action")),
                semantic_role="battle",
                risk_level="safe",
                source="manual",
            )
            node = ScreenNode(
                screen_id=str(s.get("screen_state", "combat")),
                screen_type=str(s.get("screen_state", "combat")),
                display_name="Combat",
                mode_type="auto_farm",
                dhash=0,
            )
            feats = extract_hotspot_features(hs, node, in_whitelist=True, cross_screen_count=1)
            reward = float(s.get("reward", 1.0))
            policy.update(feats, reward)
            trained += 1

    policy.save(model_path)
    return trained, Path(model_path)

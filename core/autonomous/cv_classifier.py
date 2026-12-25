"""Lightweight ONNX CPU inference for Reverse: 1999 screen and card classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_DIR = ROOT_DIR / "models" / "cv_classifier"

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_CACHE: dict[str, tuple[Any, list[str]]] = {}


def _load_onnx_model(model_name: str, models_dir: Path = DEFAULT_MODELS_DIR) -> tuple[Any, list[str]] | None:
    key = f"{models_dir}:{model_name}"
    if key in _CACHE:
        return _CACHE[key]
    onnx_path = models_dir / f"{model_name}_classifier.onnx"
    labels_path = models_dir / f"{model_name}_labels.json"
    if not onnx_path.exists() or not labels_path.exists():
        return None
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if not isinstance(labels, list) or not labels:
            return None
        _CACHE[key] = (sess, [str(x) for x in labels])
        return _CACHE[key]
    except Exception:
        return None


def _preprocess_bgr(bgr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Resize BGR image to (W, H), convert to RGB, normalize ImageNet stats, return NCHW float32."""
    resized = cv2.resize(bgr, size_wh, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - _MEAN) / _STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def _softmax_top1(logits: np.ndarray) -> tuple[int, float]:
    vec = logits.reshape(-1).astype(np.float64)
    vec -= np.max(vec)
    exp = np.exp(vec)
    probs = exp / np.sum(exp)
    idx = int(np.argmax(probs))
    return idx, float(probs[idx])


def predict_screen(
    frame_bgr: np.ndarray,
    min_conf: float = 0.70,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[str, float] | None:
    """Predict screen state ('combat', 'lobby', 'defeat', ...) from a BGR frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    loaded = _load_onnx_model("screens", models_dir=models_dir)
    if loaded is None:
        return None
    sess, labels = loaded
    inp = _preprocess_bgr(frame_bgr, (224, 224))
    logits = sess.run(None, {"input": inp})[0]
    idx, conf = _softmax_top1(logits)
    if conf < min_conf or idx >= len(labels):
        return None
    return labels[idx], round(conf, 4)


def predict_card(
    card_bgr: np.ndarray,
    min_conf: float = 0.55,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[str, float] | None:
    """Predict card label (e.g. 'semmelweis_skill1') from a cropped BGR card image."""
    if card_bgr is None or card_bgr.size == 0:
        return None
    loaded = _load_onnx_model("cards", models_dir=models_dir)
    if loaded is None:
        return None
    sess, labels = loaded
    inp = _preprocess_bgr(card_bgr, (128, 192))
    logits = sess.run(None, {"input": inp})[0]
    idx, conf = _softmax_top1(logits)
    if conf < min_conf or idx >= len(labels):
        return None
    return labels[idx], round(conf, 4)


def parse_card_label(label: str) -> tuple[str, str]:
    """Split 'semmelweis_skill1' -> ('Semmelweis', 'skill1')."""
    if "_" in label:
        slug, slot = label.rsplit("_", 1)
    else:
        slug, slot = label, "skill1"
    char_name = " ".join(part.capitalize() for part in slug.split("-") if part)
    return char_name or "Unknown", slot

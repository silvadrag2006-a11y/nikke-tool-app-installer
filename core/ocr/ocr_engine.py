"""OCR engine with NIKKE UI preprocessing, post-processing, and On-Demand ROI caching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.vision.matcher import frame_diff_ratio


@dataclass(frozen=True)
class OcrResult:
    """Normalized OCR output for a single ROI."""

    text: str
    confidence: float
    from_cache: bool = False


def preprocess_for_ocr(
    roi_bgr: np.ndarray,
    upscale: float = 2.5,
    mode: str = "light_text",
    border_px: int = 10,
) -> np.ndarray:
    """
    Preprocess a NIKKE UI crop for OCR:
    1. Upscale (cubic) so small digits/text separate cleanly.
    2. Extract bright/colored text against semi-transparent backgrounds.
    3. Threshold to black text on white background + morphology + white border padding.
    """
    if roi_bgr.size == 0:
        return roi_bgr

    if upscale > 1.0:
        roi_bgr = cv2.resize(
            roi_bgr,
            dsize=None,
            fx=upscale,
            fy=upscale,
            interpolation=cv2.INTER_CUBIC,
        )

    if mode == "light_text":
        # NIKKE text is typically bright white, gold, or cyan over translucent dark panels.
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        _, binary = cv2.threshold(v_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Invert so text becomes black (0) on white background (255).
        text_black = cv2.bitwise_not(binary)
    elif mode == "adaptive":
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, -5
        )
        text_black = cv2.bitwise_not(binary)
    else:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        _, text_black = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(text_black, cv2.MORPH_OPEN, kernel)

    if border_px > 0:
        cleaned = cv2.copyMakeBorder(
            cleaned,
            border_px,
            border_px,
            border_px,
            border_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )
    return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)


def postprocess_number(raw_text: str) -> str:
    """Fix common OCR digit confusions and keep only numeric/slash/dot characters."""
    fixed = (
        raw_text.replace("O", "0")
        .replace("o", "0")
        .replace("I", "1")
        .replace("l", "1")
        .replace("S", "5")
        .replace("s", "5")
    )
    return re.sub(r"[^0-9/.,]", "", fixed)


def postprocess_text(raw_text: str) -> str:
    """Normalize whitespace in dialogue/label OCR output."""
    return re.sub(r"\s+", " ", raw_text).strip()


def _parse_rapidocr_output(raw_output: Any) -> tuple[str, float]:
    """Handle RapidOCR v3 object output and legacy list-of-tuples output uniformly."""
    if raw_output is None:
        return "", 0.0

    # RapidOCR v3+ returns a RapidOCROutput dataclass with .txts and .scores
    txts = getattr(raw_output, "txts", None)
    scores = getattr(raw_output, "scores", None)
    if txts is not None:
        txt_list = [str(t) for t in txts if t]
        if not txt_list:
            return "", 0.0
        score_list = [float(s) for s in scores] if scores else [1.0] * len(txt_list)
        avg_conf = sum(score_list) / len(score_list)
        return " ".join(txt_list), avg_conf

    # Legacy tuple/list format: ([[box, text, score], ...], elapse)
    items = raw_output[0] if isinstance(raw_output, tuple) else raw_output
    if not items:
        return "", 0.0
    parts: list[str] = []
    confs: list[float] = []
    for item in items:
        if len(item) >= 3:
            parts.append(str(item[1]))
            confs.append(float(item[2]))
    if not parts:
        return "", 0.0
    return " ".join(parts), sum(confs) / len(confs)


class OcrEngine:
    """Lazy-loaded RapidOCR wrapper with preprocessing and pixel-diff ROI caching."""

    def __init__(self, diff_cache_threshold: float = 0.01) -> None:
        self._engine: Any = None
        self._diff_cache_threshold = diff_cache_threshold
        self._cache: dict[str, tuple[np.ndarray, OcrResult]] = {}

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def read_roi(
        self,
        roi_bgr: np.ndarray,
        cache_key: str | None = None,
        preprocess_mode: str = "light_text",
        is_number: bool = False,
    ) -> OcrResult:
        """Read text or numbers from an ROI, returning cached result if pixels did not change."""
        if roi_bgr.size == 0:
            return OcrResult("", 0.0, False)

        if cache_key and cache_key in self._cache:
            prev_roi, prev_res = self._cache[cache_key]
            if frame_diff_ratio(prev_roi, roi_bgr) < self._diff_cache_threshold:
                return OcrResult(prev_res.text, prev_res.confidence, from_cache=True)

        processed = preprocess_for_ocr(roi_bgr, mode=preprocess_mode)
        raw_out = self._get_engine()(processed)
        text, conf = _parse_rapidocr_output(raw_out)
        cleaned = postprocess_number(text) if is_number else postprocess_text(text)

        result = OcrResult(text=cleaned, confidence=conf, from_cache=False)
        if cache_key:
            self._cache[cache_key] = (roi_bgr.copy(), result)
        return result

    def read_boxes(self, bgr: np.ndarray) -> list[tuple[tuple[int, int, int, int], str, float]]:
        """Read full-frame OCR returning bounding boxes ``((x1, y1, x2, y2), text, score)``."""
        if bgr.size == 0:
            return []
        raw_out = self._get_engine()(bgr)
        if raw_out is None:
            return []

        results: list[tuple[tuple[int, int, int, int], str, float]] = []
        txts = getattr(raw_out, "txts", None)
        scores = getattr(raw_out, "scores", None)
        boxes = getattr(raw_out, "boxes", None)
        if txts is not None:
            score_list = list(scores) if scores is not None else [1.0] * len(txts)
            box_list = list(boxes) if boxes is not None else [None] * len(txts)
            for box, txt, sc in zip(box_list, txts, score_list):
                if not txt:
                    continue
                if box is not None and len(box) >= 4:
                    xs = [int(p[0]) for p in box]
                    ys = [int(p[1]) for p in box]
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                else:
                    bbox = (0, 0, 0, 0)
                results.append((bbox, str(txt), float(sc)))
            return results

        items = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        if not items:
            return []
        for item in items:
            if len(item) < 3:
                continue
            box, txt, sc = item[0], item[1], item[2]
            if not txt:
                continue
            if box and len(box) >= 4:
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                bbox = (min(xs), min(ys), max(xs), max(ys))
            else:
                bbox = (0, 0, 0, 0)
            results.append((bbox, str(txt), float(sc)))
        return results

    def read_text(self, bgr: np.ndarray) -> OcrResult:
        """Read full-frame OCR and join detected lines with newlines."""
        boxes = self.read_boxes(bgr)
        if not boxes:
            return OcrResult("", 0.0, False)
        texts = [t for _, t, _ in boxes]
        avg_conf = sum(s for _, _, s in boxes) / len(boxes)
        return OcrResult(text="\n".join(texts), confidence=avg_conf, from_cache=False)

    def clear_cache(self, cache_key: str | None = None) -> None:
        """Clear one or all cached ROI results."""
        if cache_key is None:
            self._cache.clear()
        else:
            self._cache.pop(cache_key, None)

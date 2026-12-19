"""Interactive UI hotspot detection and swipe/scroll probing for stylized game screens."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np


@dataclass
class HotspotCandidate:
    """A candidate clickable region before semantic risk/role assignment."""

    box_norm: list[float]  # [x1, y1, x2, y2] normalized 0..1
    ocr_text: str = ""
    source: str = "contour"  # ocr | contour | red_dot
    score: float = 0.5
    scroll_offset: list[float] = field(default_factory=lambda: [0.0, 0.0])


@dataclass
class ScrollProbeResult:
    """Outcome of testing whether a screen scrolls/pans in a given direction."""

    direction: str  # left | right | up | down
    moved: bool
    diff_ratio: float
    scroll_delta: list[float]  # normalized delta applied
    after_frame: np.ndarray | None = None


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def compute_frame_diff(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Compute normalized mean absolute difference between two frames in [0.0, 1.0]."""
    if frame_a is None or frame_b is None or frame_a.size == 0 or frame_b.size == 0:
        return 0.0
    h, w = frame_a.shape[:2]
    if frame_b.shape[:2] != (h, w):
        frame_b = cv2.resize(frame_b, (w, h), interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY) if frame_a.ndim == 3 else frame_a
    gb = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY) if frame_b.ndim == 3 else frame_b
    diff = cv2.absdiff(ga, gb)
    return float(np.mean(diff) / 255.0)


class ScreenProber:
    """Discovers clickable hotspots and probes scroll/swipe directions on a screen."""

    def __init__(
        self,
        min_box_area_ratio: float = 0.0012,
        max_box_area_ratio: float = 0.28,
        dedup_iou: float = 0.45,
        scroll_min_diff: float = 0.04,
    ) -> None:
        self.min_box_area_ratio = min_box_area_ratio
        self.max_box_area_ratio = max_box_area_ratio
        self.dedup_iou = dedup_iou
        self.scroll_min_diff = scroll_min_diff

    def detect_hotspots(
        self,
        frame: np.ndarray,
        ocr_items: list[dict] | None = None,
        scroll_offset: list[float] | None = None,
        max_candidates: int = 40,
    ) -> list[HotspotCandidate]:
        """Combine OCR text boxes, red-dot badges, and edge contours into candidate hotspots."""
        h, w = frame.shape[:2]
        offset = list(scroll_offset) if scroll_offset is not None else [0.0, 0.0]
        candidates: list[HotspotCandidate] = []

        # 1. OCR items (highest priority because they carry semantic labels).
        for item in ocr_items or []:
            box = item.get("box")
            text = str(item.get("text", "")).strip()
            conf = float(item.get("confidence", 0.8))
            if not box or len(box) != 4 or not text:
                continue
            x1, y1, x2, y2 = box
            norm = [
                max(0.0, min(1.0, x1 / w)),
                max(0.0, min(1.0, y1 / h)),
                max(0.0, min(1.0, x2 / w)),
                max(0.0, min(1.0, y2 / h)),
            ]
            if norm[2] > norm[0] and norm[3] > norm[1]:
                candidates.append(
                    HotspotCandidate(
                        box_norm=norm,
                        ocr_text=text,
                        source="ocr",
                        score=min(1.0, 0.6 + 0.4 * conf),
                        scroll_offset=list(offset),
                    )
                )

        # 2. Red-dot notification indicators (HSV red hue wrap-around).
        if frame.ndim == 3:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, np.array([0, 140, 140]), np.array([10, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([170, 140, 140]), np.array([180, 255, 255]))
            red_mask = cv2.bitwise_or(m1, m2)
            contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 20 or area > (w * h * 0.01):
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                pad = 8
                norm = [
                    max(0.0, (x - pad) / w),
                    max(0.0, (y - pad) / h),
                    min(1.0, (x + bw + pad) / w),
                    min(1.0, (y + bh + pad) / h),
                ]
                candidates.append(
                    HotspotCandidate(
                        box_norm=norm,
                        ocr_text="",
                        source="red_dot",
                        score=0.75,
                        scroll_offset=list(offset),
                    )
                )

        # 3. Edge/contour regions (catches stylized art buttons with no OCR text).
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        edges = cv2.Canny(gray, 60, 160)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(w * h)
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            ratio = (bw * bh) / frame_area
            if ratio < self.min_box_area_ratio or ratio > self.max_box_area_ratio:
                continue
            aspect = bw / max(1.0, float(bh))
            if aspect > 9.0 or aspect < 0.15:
                continue
            norm = [x / w, y / h, (x + bw) / w, (y + bh) / h]
            candidates.append(
                HotspotCandidate(
                    box_norm=norm,
                    ocr_text="",
                    source="contour",
                    score=0.45,
                    scroll_offset=list(offset),
                )
            )

        # Deduplicate keeping highest-scoring candidates first (OCR > red_dot > contour).
        candidates.sort(key=lambda c: c.score, reverse=True)
        selected: list[HotspotCandidate] = []
        for cand in candidates:
            if any(_iou(cand.box_norm, s.box_norm) > self.dedup_iou for s in selected):
                continue
            selected.append(cand)
            if len(selected) >= max_candidates:
                break
        return selected

    @staticmethod
    def swipe_vector_for_direction(direction: str) -> tuple[list[float], list[float], list[float]]:
        """Return (start_norm, end_norm, scroll_delta) for a controlled probe swipe."""
        vectors = {
            "right": ([0.78, 0.50], [0.24, 0.50], [0.54, 0.0]),
            "left": ([0.24, 0.50], [0.78, 0.50], [-0.54, 0.0]),
            "down": ([0.50, 0.76], [0.50, 0.28], [0.0, 0.48]),
            "up": ([0.50, 0.28], [0.50, 0.76], [0.0, -0.48]),
        }
        if direction not in vectors:
            raise ValueError(f"Unsupported swipe direction: {direction}")
        return vectors[direction]

    def probe_scroll(
        self,
        direction: str,
        before_frame: np.ndarray,
        capture_fn: Callable[[], np.ndarray],
        swipe_fn: Callable[[list[float], list[float]], None],
        settle_sec: float = 0.35,
    ) -> ScrollProbeResult:
        """Execute a single directional swipe and check whether the screen actually scrolled."""
        start_norm, end_norm, scroll_delta = self.swipe_vector_for_direction(direction)
        swipe_fn(start_norm, end_norm)
        if settle_sec > 0:
            time.sleep(settle_sec)
        after_frame = capture_fn()
        diff_ratio = compute_frame_diff(before_frame, after_frame)
        return ScrollProbeResult(
            direction=direction,
            moved=diff_ratio >= self.scroll_min_diff,
            diff_ratio=diff_ratio,
            scroll_delta=scroll_delta,
            after_frame=after_frame,
        )

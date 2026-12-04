"""Computer vision helpers: template matching, red-dot detection, button state, frame diff."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchResult:
    """Result of a template matching lookup."""

    found: bool
    score: float
    center_x: int
    center_y: int
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2) relative to the searched image


def match_template(
    search_img: np.ndarray,
    template_img: np.ndarray,
    threshold: float = 0.85,
    offset_xy: tuple[int, int] = (0, 0),
) -> MatchResult:
    """Run normalized cross-correlation template matching on BGR images."""
    if search_img.size == 0 or template_img.size == 0:
        return MatchResult(False, 0.0, 0, 0, (0, 0, 0, 0))

    sh, sw = search_img.shape[:2]
    th, tw = template_img.shape[:2]
    if th > sh or tw > sw:
        return MatchResult(False, 0.0, 0, 0, (0, 0, 0, 0))

    if float(np.std(template_img)) < 1.0 and float(np.std(search_img)) < 1.0:
        # Both images are flat solid colors; compare mean color directly to avoid 0/0 artifacts.
        color_diff = float(np.mean(np.abs(search_img.astype(np.float32) - template_img.mean(axis=(0, 1)))))
        if color_diff > 10.0:
            return MatchResult(False, 0.0, 0, 0, (0, 0, 0, 0))

    res = cv2.matchTemplate(search_img, template_img, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    score = float(max_val)

    ox, oy = offset_xy
    x1 = int(max_loc[0]) + ox
    y1 = int(max_loc[1]) + oy
    x2 = x1 + tw
    y2 = y1 + th
    cx = x1 + tw // 2
    cy = y1 + th // 2
    return MatchResult(
        found=score >= threshold,
        score=score,
        center_x=cx,
        center_y=cy,
        box=(x1, y1, x2, y2),
    )


def check_red_dot(roi_bgr: np.ndarray, min_pixel_ratio: float = 0.03) -> tuple[bool, float]:
    """Detect red/orange notification dots or 'N' badges in HSV space."""
    if roi_bgr.size == 0:
        return False, 0.0

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    # Red wraps around H=0 and H=180 in OpenCV HSV; include orange-red NIKKE 'N' badges.
    mask1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([15, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([165, 120, 120]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)

    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return ratio >= min_pixel_ratio, ratio


def check_button_active(roi_bgr: np.ndarray, min_mean_saturation: float = 35.0) -> tuple[bool, float]:
    """Return True if a button ROI is colorful/active rather than grayed-out/disabled."""
    if roi_bgr.size == 0:
        return False, 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    return mean_sat >= min_mean_saturation, mean_sat


def frame_diff_ratio(img_a: np.ndarray, img_b: np.ndarray, pixel_delta_threshold: int = 12) -> float:
    """Compute fraction of pixels that differ between two same-sized images (0.0 to 1.0)."""
    if img_a.size == 0 or img_b.size == 0 or img_a.shape != img_b.shape:
        return 1.0
    diff = cv2.absdiff(img_a, img_b)
    if diff.ndim == 3:
        diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    changed = np.count_nonzero(diff > pixel_delta_threshold)
    return float(changed) / float(diff.size)

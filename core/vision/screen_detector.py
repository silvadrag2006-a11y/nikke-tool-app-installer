"""Screen Detector: identifies active screens using calibrated anchors in selectors_roi.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.capture.window_capture import slice_roi
from core.vision.matcher import match_template


class ScreenDetector:
    """Identifies the current game screen by matching anchor templates from selectors_roi.json."""

    def __init__(
        self,
        selectors: dict[str, Any],
        assets_root: Path,
        threshold: float = 0.85,
    ) -> None:
        self.selectors = selectors
        self.assets_root = assets_root
        self.threshold = threshold
        self._templates: dict[str, np.ndarray] = {}

    def _get_template(self, asset_key: str) -> np.ndarray | None:
        if asset_key not in self._templates:
            path = self.assets_root / asset_key
            if not path.exists():
                return None
            img = cv2.imread(str(path))
            if img is None:
                return None
            self._templates[asset_key] = img
        return self._templates[asset_key]

    def detect_screen(self, frame_bgr: np.ndarray) -> str:
        """Return matching screen_name from selectors_roi.json, or 'unknown'."""
        best_screen = "unknown"
        best_score = 0.0
        for scr_name, scr_cfg in self.selectors.get("screens", {}).items():
            for anc in scr_cfg.get("anchors", []):
                tmpl = self._get_template(anc["asset_key"])
                if tmpl is None:
                    continue
                res = match_template(slice_roi(frame_bgr, anc["box"]), tmpl, threshold=self.threshold)
                if res.found and res.score > best_score:
                    best_score = res.score
                    best_screen = scr_name
        return best_screen

    def roi_center(self, screen: str, roi_name: str, default: tuple[int, int]) -> tuple[int, int]:
        box = self.selectors.get("screens", {}).get(screen, {}).get("rois", {}).get(roi_name, {}).get("box")
        if not box or len(box) != 4:
            return default
        return (int(box[0]) + int(box[2])) // 2, (int(box[1]) + int(box[3])) // 2

    def roi_box(self, screen: str, roi_name: str, default: list[int]) -> list[int]:
        return self.selectors.get("screens", {}).get(screen, {}).get("rois", {}).get(roi_name, {}).get("box", default)

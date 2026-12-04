"""Structured incident logger with annotated screenshots, ROI crops, rate limit & retention."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.capture.window_capture import slice_roi


class IncidentLogger:
    """Writes diagnostic incident bundles to logs/incidents/ with rate-limiting and retention."""

    def __init__(
        self,
        incidents_dir: Path | str,
        rate_limit_sec: float = 30.0,
        keep_days: int = 14,
        enabled: bool = True,
    ) -> None:
        self.incidents_dir = Path(incidents_dir)
        self.incidents_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limit_sec = rate_limit_sec
        self.keep_days = keep_days
        self.enabled = enabled
        self._last_logged: dict[tuple[str, str, str], float] = {}

    def should_log(self, mode: str, state: str, error_code: str, now: float | None = None) -> bool:
        """Return True if this (mode, state, error_code) tuple is not rate-limited."""
        if not self.enabled:
            return False
        ts = now if now is not None else time.monotonic()
        key = (mode, state, error_code)
        prev = self._last_logged.get(key)
        if prev is not None and (ts - prev) < self.rate_limit_sec:
            return False
        self._last_logged[key] = ts
        return True

    def log_incident(
        self,
        mode: str,
        state: str,
        error_code: str,
        severity: str = "WARNING",
        frame_bgr: np.ndarray | None = None,
        rois: dict[str, list[int]] | None = None,
        click_xy: tuple[int, int] | None = None,
        context: dict[str, Any] | None = None,
        last_action: dict[str, Any] | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> Path | None:
        """Create an incident folder containing raw_frame, annotated_frame, roi_crops, and incident.json."""
        if not self.should_log(mode, state, error_code):
            return None

        now_dt = datetime.now(timezone.utc).astimezone()
        stamp = now_dt.strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        incident_id = f"inc_{stamp}_{short_id}"
        folder_name = f"inc_{stamp}_{mode}_{error_code.lower()}"
        inc_dir = self.incidents_dir / folder_name
        if inc_dir.exists():
            inc_dir = self.incidents_dir / f"{folder_name}_{short_id}"
        inc_dir.mkdir(parents=True, exist_ok=True)

        crops_dir = inc_dir / "roi_crops"
        crops_dir.mkdir(exist_ok=True)

        if frame_bgr is not None and frame_bgr.size > 0:
            cv2.imwrite(str(inc_dir / "raw_frame.png"), frame_bgr)

            annotated = frame_bgr.copy()
            if rois:
                for roi_name, box in rois.items():
                    x1, y1, x2, y2 = [int(v) for v in box]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 255), 2)
                    cv2.putText(
                        annotated,
                        roi_name,
                        (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 220, 255),
                        1,
                    )
                    crop = slice_roi(frame_bgr, box)
                    if crop.size > 0:
                        cv2.imwrite(str(crops_dir / f"{roi_name}.png"), crop)

            if click_xy is not None:
                cv2.circle(annotated, click_xy, 6, (0, 0, 255), -1)
                cv2.circle(annotated, click_xy, 12, (0, 0, 255), 2)

            cv2.putText(
                annotated,
                f"[{severity}] {mode}/{state}: {error_code}",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
            cv2.imwrite(str(inc_dir / "annotated_frame.png"), annotated)

        payload = {
            "incident_id": incident_id,
            "timestamp": now_dt.isoformat(timespec="seconds"),
            "severity": severity,
            "error_code": error_code,
            "context": {
                "mode": mode,
                "state": state,
                **(context or {}),
            },
            "last_action": last_action or {},
            "diagnostics": diagnostics or {},
            "artifacts": {
                "raw_frame": "raw_frame.png",
                "annotated_frame": "annotated_frame.png",
                "crops_dir": "roi_crops/",
            },
        }
        with (inc_dir / "incident.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

        return inc_dir

    def cleanup_old_incidents(self) -> int:
        """Delete incident directories older than keep_days. Returns count deleted."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.keep_days)
        removed = 0
        for child in self.incidents_dir.iterdir():
            if not child.is_dir() or not child.name.startswith("inc_"):
                continue
            mtime = datetime.fromtimestamp(child.stat().st_mtime, tz=timezone.utc)
            if mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed

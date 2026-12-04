"""Unit tests for Phase 1 Core Engine modules (capture, vision, ocr, input, incident_logger)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.window_capture import (
    WindowGeometry,
    crop_client_area,
    normalize_resolution,
    slice_roi,
)
from core.input.controller import InputController
from core.ocr.ocr_engine import OcrEngine, postprocess_number, postprocess_text, preprocess_for_ocr
from core.vision.matcher import (
    check_button_active,
    check_red_dot,
    frame_diff_ratio,
    match_template,
)
from core.watchdog.incident_logger import IncidentLogger


def test_capture_crop_and_normalize() -> None:
    geom = WindowGeometry(
        hwnd=123,
        title="NIKKE",
        window_left=100,
        window_top=0,
        window_width=1678,
        window_height=982,
        client_left=101,
        client_top=38,
        client_width=1676,
        client_height=943,
    )
    assert geom.client_offset_in_window == (1, 38)

    full_frame = np.zeros((982, 1678, 3), dtype=np.uint8)
    client = crop_client_area(full_frame, geom)
    assert client.shape == (943, 1676, 3)

    norm = normalize_resolution(client, 1280, 720)
    assert norm.shape == (720, 1280, 3)

    roi = slice_roi(norm, [10, 20, 110, 120])
    assert roi.shape == (100, 100, 3)


def test_vision_match_red_dot_button_and_diff() -> None:
    canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    # Draw a distinct bright green/blue patch as template
    cv2.rectangle(canvas, (50, 60), (90, 100), (255, 200, 40), -1)
    cv2.circle(canvas, (70, 80), 8, (0, 255, 0), -1)
    template = canvas[60:100, 50:90].copy()

    res = match_template(canvas, template, threshold=0.9)
    assert res.found is True
    assert res.score >= 0.99
    assert (res.center_x, res.center_y) == (70, 80)

    # Red dot in BGR (red = [0, 0, 255])
    red_roi = np.zeros((20, 20, 3), dtype=np.uint8)
    cv2.circle(red_roi, (10, 10), 6, (0, 0, 255), -1)
    has_dot, ratio = check_red_dot(red_roi, min_pixel_ratio=0.05)
    assert has_dot is True
    assert ratio > 0.1

    # Gray vs colorful button
    gray_btn = np.full((30, 80, 3), 120, dtype=np.uint8)
    active_btn = np.full((30, 80, 3), (255, 160, 20), dtype=np.uint8)
    assert check_button_active(gray_btn)[0] is False
    assert check_button_active(active_btn)[0] is True

    # Frame diff
    assert frame_diff_ratio(canvas, canvas.copy()) == 0.0
    assert frame_diff_ratio(canvas, np.zeros_like(canvas)) > 0.01


def test_ocr_preprocess_postprocess_and_cache() -> None:
    assert postprocess_number("CP: 12O,45l / S") == "120,451/5"
    assert postprocess_text("  Hello   Commander! \n ") == "Hello Commander!"

    roi = np.zeros((40, 120, 3), dtype=np.uint8)
    cv2.putText(roi, "12345", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    prep = preprocess_for_ocr(roi, upscale=2.0, border_px=8)
    assert prep.shape[0] > 40 * 2
    assert prep.shape[1] > 120 * 2

    # Test cache hit without loading real RapidOCR model
    calls = {"count": 0}

    class _FakeOcr:
        def __call__(self, img: np.ndarray):
            calls["count"] += 1
            return ([[None, "12345", 0.98]], 0.01)

    engine = OcrEngine()
    engine._engine = _FakeOcr()

    r1 = engine.read_roi(roi, cache_key="cp_box", is_number=True)
    r2 = engine.read_roi(roi.copy(), cache_key="cp_box", is_number=True)
    assert r1.text == "12345" and r1.from_cache is False
    assert r2.text == "12345" and r2.from_cache is True
    assert calls["count"] == 1


def test_input_controller_dry_run() -> None:
    ctrl = InputController(target_width=1280, target_height=720, dry_run=True)
    rec1 = ctrl.click(640, 360, target="lobby_ark", client_size=(1676, 943))
    rec2 = ctrl.press_key("t", target="next_stage")
    rec3 = ctrl.drag(640, 360, 440, 360)

    assert rec1.dry_run is True
    assert rec2.key == "t"
    assert rec3.action_type == "drag"
    assert len(ctrl.history) == 3


def test_incident_logger_creates_bundle_and_rate_limits(tmp_path: Path) -> None:
    logger = IncidentLogger(incidents_dir=tmp_path, rate_limit_sec=30.0, keep_days=14)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    inc_dir = logger.log_incident(
        mode="advise",
        state="ANSWER_SELECT",
        error_code="OCR_LOW_CONFIDENCE",
        frame_bgr=frame,
        rois={"question": [300, 400, 900, 500]},
        click_xy=(640, 450),
        diagnostics={"ocr_confidence": 0.42},
    )
    assert inc_dir is not None
    assert (inc_dir / "raw_frame.png").exists()
    assert (inc_dir / "annotated_frame.png").exists()
    assert (inc_dir / "roi_crops" / "question.png").exists()

    meta = json.loads((inc_dir / "incident.json").read_text(encoding="utf-8"))
    assert meta["error_code"] == "OCR_LOW_CONFIDENCE"
    assert meta["context"]["mode"] == "advise"

    # Second call within 30s with same (mode, state, error_code) is rate-limited
    inc_dir_2 = logger.log_incident(
        mode="advise",
        state="ANSWER_SELECT",
        error_code="OCR_LOW_CONFIDENCE",
        frame_bgr=frame,
    )
    assert inc_dir_2 is None

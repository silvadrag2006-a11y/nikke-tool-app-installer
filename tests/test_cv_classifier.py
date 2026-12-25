from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.cv_classifier import parse_card_label, predict_card, predict_screen


def test_parse_card_label() -> None:
    assert parse_card_label("semmelweis_skill1") == ("Semmelweis", "skill1")
    assert parse_card_label("anjo-nala_skill3") == ("Anjo Nala", "skill3")


def test_onnx_models_inference_if_present() -> None:
    models_dir = ROOT_DIR / "models" / "cv_classifier"
    if not (models_dir / "screens_classifier.onnx").exists():
        return
    dummy_screen = np.full((720, 1280, 3), 64, dtype=np.uint8)
    res_s = predict_screen(dummy_screen, min_conf=0.0, models_dir=models_dir)
    assert res_s is not None and res_s[0] in {"combat", "combat_choice", "defeat", "lobby", "popup"}

    dummy_card = np.full((192, 128, 3), 90, dtype=np.uint8)
    res_c = predict_card(dummy_card, min_conf=0.0, models_dir=models_dir)
    assert res_c is not None and "_" in res_c[0]

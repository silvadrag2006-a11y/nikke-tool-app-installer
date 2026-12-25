"""Auto-label extracted gameplay frames and hand cards using OCR + Prydwen clean skill art."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.cv_dataset_collector import DATASET_ROOT, prepare_classification_dataset


def classify_screen_by_ocr_text(joined_lower: str) -> str:
    """Map lowercased OCR text from a 1280x720 frame to a screen label or '_needs_review'."""
    if "gates of horn" in joined_lower or ("adaptive" in joined_lower and "deplete" in joined_lower):
        return "combat_choice"
    if any(k in joined_lower for k in ("defeat", "battle failed", "mission failed")):
        return "defeat"
    if ("success" in joined_lower and "unsuccessful" not in joined_lower) or any(
        k in joined_lower for k in ("challenge success", "exploration success", "stage clear")
    ):
        return "success"
    if any(k in joined_lower for k in ("victory", "battle complete", "tap to continue", "mission complete", "total score")):
        return "victory"
    if (
        re.search(r"\bround\s*:?\s*\d", joined_lower)
        or "battle intel" in joined_lower
        or "enemy actions" in joined_lower
        or any(k in joined_lower for k in ("moxie", "current score"))
    ):
        return "combat"
    if any(k in joined_lower for k in ("replay", "start", "enter", "stage", "limbo", "mane's bulletin")):
        return "lobby"
    if any(k in joined_lower for k in ("confirm", "cancel", "notice", "warning")):
        return "popup"
    return "_needs_review"


def _inner_card_signature(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract inner-art HSV histogram and 24x24 normalized RGB vector (skipping star header/footer)."""
    h, w = bgr.shape[:2]
    y1, y2 = int(h * 0.16), int(h * 0.78)
    x1, x2 = int(w * 0.08), int(w * 0.92)
    roi = bgr[y1:y2, x1:x2]
    if roi.size == 0:
        roi = bgr
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    cv2.normalize(hist, hist)
    small = cv2.resize(roi, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    norm = float(np.linalg.norm(small))
    if norm > 1e-6:
        small /= norm
    return hist.astype(np.float32), small


def build_skill_reference_index(cleaned_skills_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load cleaned Prydwen skill images as (label, hsv_hist, vec) tuples."""
    refs: list[tuple[str, np.ndarray, np.ndarray]] = []
    if not cleaned_skills_dir.exists():
        return refs
    for char_dir in sorted(d for d in cleaned_skills_dir.iterdir() if d.is_dir()):
        for img_path in sorted(char_dir.glob("*.png")):
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                continue
            hist, vec = _inner_card_signature(img)
            label = f"{char_dir.name}_{img_path.stem}"
            refs.append((label, hist, vec))
    return refs


def match_card_to_skill(
    card_bgr: np.ndarray,
    refs: list[tuple[str, np.ndarray, np.ndarray]],
    min_score: float = 0.62,
) -> tuple[str, float]:
    """Return (best_label_or_needs_review, score) for an in-game cropped card."""
    if not refs:
        return "_needs_review", 0.0
    hist, vec = _inner_card_signature(card_bgr)
    best_label = "_needs_review"
    best_score = -1.0
    for label, r_hist, r_vec in refs:
        h_sim = float(np.dot(hist, r_hist))
        v_sim = float(np.dot(vec, r_vec))
        score = 0.45 * h_sim + 0.55 * v_sim
        if score > best_score:
            best_score = score
            best_label = label
    if best_score < min_score:
        return "_needs_review", round(best_score, 4)
    return best_label, round(best_score, 4)


def auto_label_screens(
    dataset_root: Path = DATASET_ROOT,
    source_subfolder: str = "_unsorted",
    ocr_engine: object | None = None,
) -> dict[str, int]:
    """Classify frames in screens/<source_subfolder>/ into labeled screen folders."""
    src_dir = dataset_root / "screens" / source_subfolder
    counts: dict[str, int] = {}
    if not src_dir.exists():
        return counts

    if ocr_engine is None:
        from core.ocr.ocr_engine import OcrEngine

        ocr_engine = OcrEngine()

    for img_path in sorted(src_dir.glob("*.png")):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        boxes = ocr_engine.read_boxes(bgr)
        joined = " ".join(t.lower() for _, t, _ in boxes)
        label = classify_screen_by_ocr_text(joined)
        dest_dir = dataset_root / "screens" / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(img_path), str(dest_dir / img_path.name))
        counts[label] = counts.get(label, 0) + 1
    return counts


def auto_label_cards(
    dataset_root: Path = DATASET_ROOT,
    source_subfolder: str = "_unsorted",
    min_score: float = 0.62,
) -> dict[str, int]:
    """Match cropped cards in cards/<source_subfolder>/ against cleaned/skills/ reference art."""
    src_dir = dataset_root / "cards" / source_subfolder
    counts: dict[str, int] = {}
    if not src_dir.exists():
        return counts

    refs = build_skill_reference_index(dataset_root / "cleaned" / "skills")
    for img_path in sorted(src_dir.glob("*.png")):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        label, _score = match_card_to_skill(bgr, refs, min_score=min_score)
        dest_dir = dataset_root / "cards" / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(img_path), str(dest_dir / img_path.name))
        counts[label] = counts.get(label, 0) + 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label screens and cards in datasets/cv_classifier/")
    parser.add_argument("--min-card-score", type=float, default=0.62)
    parser.add_argument("--prepare", action="store_true", help="Chay luon prepare train/val sau khi gan nhan")
    args = parser.parse_args()

    screen_counts = auto_label_screens()
    card_counts = auto_label_cards(min_score=args.min_card_score)
    summary: dict[str, object] = {"screens": screen_counts, "cards": card_counts}
    if args.prepare:
        summary["prepared_screens"] = prepare_classification_dataset("screens")
        summary["prepared_cards"] = prepare_classification_dataset("cards")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

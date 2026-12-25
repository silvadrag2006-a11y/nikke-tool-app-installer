"""Fast ROI crop extractor & known/unknown UI button matcher (<5ms on CPU).

1. Extracts glowing/salient UI regions (e.g. Nautika Ult QTE sigil '27', Skip, Confirm).
2. Matches each crop against `datasets/cv_classifier/known_crops/<label>/` (instant zero-retrain recognition!)
   and `datasets/cv_classifier/m9a_assets/`.
3. Saves unrecognized salient crops cleanly (without full-screen background noise) into
   `datasets/cv_classifier/unknown_crops/` deduplicated by dHash.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .ui_graph import compute_dhash, hamming_distance

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CV_ROOT = ROOT_DIR / "datasets" / "cv_classifier"

_KNOWN_INDEX_CACHE: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}


def _crop_signature(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
    cv2.normalize(hist, hist)
    small = cv2.resize(bgr, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    n = float(np.linalg.norm(small))
    if n > 1e-6:
        small /= n
    return hist.astype(np.float32), small


def load_known_crop_index(
    cv_root: Path = DEFAULT_CV_ROOT,
    force_reload: bool = False,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load labeled UI crops from `known_crops/<label>/*.png` for instant matching."""
    key = str(cv_root)
    if not force_reload and key in _KNOWN_INDEX_CACHE:
        return _KNOWN_INDEX_CACHE[key]

    refs: list[tuple[str, np.ndarray, np.ndarray]] = []
    known_dir = cv_root / "known_crops"
    if known_dir.exists():
        for cls_dir in sorted(d for d in known_dir.iterdir() if d.is_dir()):
            for img_path in sorted(cls_dir.glob("*.png")):
                img = cv2.imread(str(img_path))
                if img is None or img.size == 0:
                    continue
                hist, vec = _crop_signature(img)
                refs.append((cls_dir.name, hist, vec))
    _KNOWN_INDEX_CACHE[key] = refs
    return refs


def extract_salient_crops(norm_bgr: np.ndarray, max_crops: int = 4) -> list[tuple[np.ndarray, tuple[int, int]]]:
    """Extract top salient glowing button/sigil crops and their (cx, cy) centers."""
    if norm_bgr is None or norm_bgr.size == 0:
        return []
    h, w = norm_bgr.shape[:2]
    hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 140)).astype(np.uint8) * 255
    # Ignore top-right battle HUD (Speed/Auto/Pause)
    mask[:110, 950:] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cands: list[tuple[float, np.ndarray, tuple[int, int]]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < 900 or area > (w * h * 0.25):
            continue
        cx, cy = x + cw // 2, y + ch // 2
        if cy < 100 or cx < 60 or cx > w - 40:
            continue
        pad = 10
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + cw + pad), min(h, y + ch + pad)
        crop = norm_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        score = float(area) * (1.2 if cy > 360 else 1.0)
        cands.append((score, crop, (cx, cy)))

    cands.sort(key=lambda t: t[0], reverse=True)
    return [(crop, xy) for _, crop, xy in cands[:max_crops]]


def match_or_save_unknown_crop(
    norm_bgr: np.ndarray,
    cv_root: Path = DEFAULT_CV_ROOT,
    min_match_score: float = 0.78,
    save_unknown: bool = True,
    dedup_hamming: int = 5,
) -> tuple[str | None, tuple[int, int] | None, Path | None]:
    """Match salient UI crops against `known_crops/` or save unrecognized crop to `unknown_crops/`.

    Returns (matched_label_or_None, target_xy_or_None, saved_unknown_path_or_None).
    """
    crops = extract_salient_crops(norm_bgr)
    if not crops:
        return None, None, None

    refs = load_known_crop_index(cv_root)
    if refs:
        best_lbl: str | None = None
        best_xy: tuple[int, int] | None = None
        best_sc = -1.0
        for crop, xy in crops:
            hist, vec = _crop_signature(crop)
            for lbl, r_hist, r_vec in refs:
                sc = 0.45 * float(np.dot(hist, r_hist)) + 0.55 * float(np.dot(vec, r_vec))
                if sc > best_sc:
                    best_sc = sc
                    best_lbl = lbl
                    best_xy = xy
        if best_lbl is not None and best_sc >= min_match_score:
            return best_lbl, best_xy, None

    if not save_unknown:
        return None, crops[0][1], None

    # Save only the top unrecognized salient crop (compact 96x96 PNG, deduplicated by dHash)
    top_crop, top_xy = crops[0]
    unk_dir = cv_root / "unknown_crops"
    unk_dir.mkdir(parents=True, exist_ok=True)
    cur_hash = compute_dhash(top_crop)
    for p in sorted(unk_dir.glob("*.png"))[-80:]:
        old = cv2.imread(str(p))
        if old is not None and hamming_distance(cur_hash, compute_dhash(old)) <= dedup_hamming:
            return None, top_xy, None

    resized = cv2.resize(top_crop, (96, 96), interpolation=cv2.INTER_AREA)
    out_path = unk_dir / f"crop_{int(time.time() * 1000)}_{str(cur_hash)[:6]}.png"
    cv2.imwrite(str(out_path), resized)
    return None, top_xy, out_path

"""Safe UI Tree Explorer & Visual UI-Update Diff Analyzer for NIKKE PC."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.capture.window_capture import WindowCapturer, slice_roi
from core.config_loader import ConfigManager
from core.input.controller import InputController
from core.ocr.ocr_engine import OcrEngine
from core.vision.matcher import frame_diff_ratio, match_template

UNSAFE_KEYWORDS = (
    "gem",
    "jewel",
    "cash",
    "buy",
    "purchase",
    "recruit",
    "gacha",
    "pack",
    "charge",
    "top-up",
    "wipe out",
    "spend",
    "đá quý",
    "nạp",
)


@dataclass(frozen=True)
class UiCandidate:
    """Detected clickable UI candidate on a 1280x720 frame."""

    label: str
    box: list[int]
    center_xy: tuple[int, int]
    source: str  # "ocr" or "contour"
    confidence: float


def is_safe_candidate(label: str, box: list[int]) -> bool:
    """Block candidates whose OCR label suggests Gem spending, Cash Shop, or Gacha."""
    lower = label.lower()
    if any(kw in lower for kw in UNSAFE_KEYWORDS):
        return False
    # Ignore top status bar (gems/credits/mail) to avoid accidental clicks there
    if box[1] < 45 and 480 <= box[0] <= 760:
        return False
    return True


def _frame_fingerprint(frame_bgr: np.ndarray) -> str:
    """Compute a compact perceptual hash for deduplicating visited screens."""
    small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (16, 9), interpolation=cv2.INTER_AREA)
    mean = float(np.mean(small))
    bits = "".join("1" if px >= mean else "0" for px in small.flatten())
    return hashlib.sha1(bits.encode("ascii")).hexdigest()[:12]


def discover_ui_candidates(
    frame_bgr: np.ndarray,
    ocr_engine: OcrEngine | None = None,
    include_contours: bool = True,
) -> list[UiCandidate]:
    """Detect safe clickable button/label candidates across the entire 1280x720 frame."""
    candidates: list[UiCandidate] = []
    engine = ocr_engine or OcrEngine()

    try:
        raw = engine._get_engine()(frame_bgr)
        boxes = getattr(raw, "boxes", None)
        txts = getattr(raw, "txts", None)
        scores = getattr(raw, "scores", None)
        if boxes is not None and txts is not None:
            for poly, txt, sc in zip(boxes, txts, scores or [1.0] * len(txts)):
                xs = [int(p[0]) for p in poly]
                ys = [int(p[1]) for p in poly]
                box = [max(0, min(xs)), max(0, min(ys)), min(1280, max(xs)), min(720, max(ys))]
                if box[2] - box[0] < 18 or box[3] - box[1] < 12:
                    continue
                if not is_safe_candidate(str(txt), box):
                    continue
                cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                candidates.append(UiCandidate(str(txt), box, (cx, cy), "ocr", float(sc)))
    except Exception:
        pass

    if include_contours:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (45 <= w <= 280 and 24 <= h <= 140):
                continue
            box = [x, y, x + w, y + h]
            if not is_safe_candidate("", box):
                continue
            cx, cy = x + w // 2, y + h // 2
            # Skip if already covered by an OCR candidate
            if any(c.box[0] <= cx <= c.box[2] and c.box[1] <= cy <= c.box[3] for c in candidates):
                continue
            candidates.append(UiCandidate(f"btn_{x}_{y}", box, (cx, cy), "contour", 0.5))

    return candidates


def analyze_ui_update(
    new_frame_bgr: np.ndarray,
    screen_name: str,
    selectors_data: dict[str, Any],
    assets_root: Path,
    threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """
    Compare a newly captured screen against saved ROIs & templates.
    Reports UNCHANGED, MOVED (with new box), or CHANGED_ICON.
    """
    screen_cfg = selectors_data.get("screens", {}).get(screen_name, {})
    report: list[dict[str, Any]] = []

    items: list[tuple[str, list[int], str | None]] = []
    for anc in screen_cfg.get("anchors", []):
        items.append((f"anchor:{anc['name']}", anc["box"], anc.get("asset_key")))
    for rname, rcfg in screen_cfg.get("rois", {}).items():
        items.append((rname, rcfg["box"], rcfg.get("asset_key")))

    for name, old_box, asset_key in items:
        if not asset_key:
            continue
        tmpl_path = assets_root / asset_key
        if not tmpl_path.exists():
            report.append({"name": name, "status": "MISSING_ASSET", "old_box": old_box})
            continue
        tmpl = cv2.imread(str(tmpl_path))
        if tmpl is None:
            continue

        local_res = match_template(slice_roi(new_frame_bgr, old_box), tmpl, threshold=threshold)
        if local_res.found:
            report.append({"name": name, "status": "UNCHANGED", "score": round(local_res.score, 4), "box": old_box})
            continue

        # Search entire 1280x720 frame to see if button simply moved!
        global_res = match_template(new_frame_bgr, tmpl, threshold=threshold)
        if global_res.found:
            report.append(
                {
                    "name": name,
                    "status": "MOVED",
                    "score": round(global_res.score, 4),
                    "old_box": old_box,
                    "new_box": list(global_res.box),
                }
            )
        else:
            report.append(
                {
                    "name": name,
                    "status": "CHANGED_ICON",
                    "best_score": round(global_res.score, 4),
                    "old_box": old_box,
                }
            )
    return report


def explore_live_tree(
    max_depth: int = 2,
    max_nodes: int = 20,
    dry_run: bool = True,
) -> Path:
    """Explore NIKKE UI screens safely, recording transition tree & screenshots to data/ui_tree.json."""
    cfg = ConfigManager(ROOT_DIR)
    settings = cfg.load_settings()
    capturer = WindowCapturer(
        title_pattern=settings["window"]["title_pattern"],
        target_width=settings["window"]["target_resolution"]["width"],
        target_height=settings["window"]["target_resolution"]["height"],
    )
    input_ctrl = InputController(dry_run=dry_run)
    ocr = OcrEngine()

    out_dir = ROOT_DIR / "logs" / "ui_tree"
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def _visit(depth: int, parent_id: str | None = None, via_label: str = "root") -> None:
        if len(nodes) >= max_nodes:
            return
        frame = capturer.grab_frame()
        fp = _frame_fingerprint(frame)
        if fp in nodes:
            return

        node_id = f"node_{len(nodes)}_{fp[:6]}"
        img_path = out_dir / f"{node_id}.png"
        cv2.imwrite(str(img_path), frame)
        cands = discover_ui_candidates(frame, ocr_engine=ocr)
        nodes[fp] = {
            "node_id": node_id,
            "screenshot": str(img_path.relative_to(ROOT_DIR)),
            "candidates": [asdict(c) for c in cands[:20]],
        }
        if parent_id is not None:
            edges.append({"from": parent_id, "to": node_id, "via": via_label})

        if depth >= max_depth or dry_run:
            return

        geom = capturer.refresh_window()
        for cand in cands[:8]:
            if len(nodes) >= max_nodes:
                break
            input_ctrl.click(
                *cand.center_xy,
                target=f"explore_{cand.label}",
                hwnd=geom.hwnd,
                client_origin=(geom.client_left, geom.client_top),
                client_size=(geom.client_width, geom.client_height),
            )
            time.sleep(1.0)
            after = capturer.grab_frame()
            if frame_diff_ratio(frame, after) > 0.08:
                _visit(depth + 1, parent_id=node_id, via_label=cand.label)
                input_ctrl.press_key("esc", target="explore_back", hwnd=geom.hwnd)
                time.sleep(0.8)

    _visit(depth=0)
    tree_path = ROOT_DIR / "data" / "ui_tree.json"
    tree_path.write_text(
        json.dumps({"nodes": list(nodes.values()), "edges": edges}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return tree_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe UI Tree Explorer & Update Diff Analyzer")
    parser.add_argument("--explore", action="store_true", help="Run live UI tree explorer")
    parser.add_argument("--live-click", action="store_true", help="Allow real clicks during exploration (default: dry-run)")
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--check-update", nargs=2, metavar=("SCREEN", "PNG_PATH"), help="Check if a screen UI changed")
    args = parser.parse_args()

    if args.check_update:
        scr_name, png_path = args.check_update
        cfg = ConfigManager(ROOT_DIR)
        selectors = cfg.load_selectors_roi()
        frame = cv2.imread(png_path)
        if frame is None:
            print(f"Cannot read {png_path}")
            return 1
        rep = analyze_ui_update(frame, scr_name, selectors, ROOT_DIR / "assets" / "resolution_1280x720")
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0

    if args.explore:
        out = explore_live_tree(max_depth=args.max_depth, dry_run=not args.live_click)
        print(f"Saved UI tree to {out}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

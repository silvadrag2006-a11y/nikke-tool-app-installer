"""Fast dataset collector, card cropper, and preprocessor for Reverse: 1999 CV Classifier."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.card_vision import HAND_X_START, HAND_Y1, HAND_Y2, MAX_SLOTS, SLOT_WIDTH
from core.autonomous.ui_graph import compute_dhash, hamming_distance
from core.capture.window_capture import WindowCapturer

DATASET_ROOT = ROOT_DIR / "datasets" / "cv_classifier"
SCREEN_LABELS = ("combat", "victory", "defeat", "lobby", "combat_choice", "popup")
SCREEN_SIZE = (224, 224)  # (width, height) for lightweight screen classifier
CARD_SIZE = (128, 192)    # (width, height) for card / skill classifier


def _frame_hash(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return hashlib.sha1(bgr.tobytes()).hexdigest()[:12]
    return hashlib.sha1(buf.tobytes()).hexdigest()[:12]


def is_near_duplicate(bgr: np.ndarray, existing_hashes: list[int], max_hamming: int = 4) -> tuple[bool, int]:
    """Return (True, dhash) when an image is visually near-identical to an existing sample."""
    dh = compute_dhash(bgr)
    for old in existing_hashes:
        if hamming_distance(dh, old) <= max_hamming:
            return True, dh
    return False, dh


def save_screen_sample(
    frame_1280: np.ndarray,
    label: str,
    dataset_root: Path = DATASET_ROOT,
    dedup_hamming: int = 4,
) -> Path | None:
    """Save a normalized 1280x720 screenshot into datasets/cv_classifier/screens/<label>/."""
    clean_label = label.strip().lower().replace(" ", "_")
    out_dir = dataset_root / "screens" / clean_label
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_hashes: list[int] = []
    for p in sorted(out_dir.glob("*.png"))[-40:]:
        img = cv2.imread(str(p))
        if img is not None:
            existing_hashes.append(compute_dhash(img))

    dup, _ = is_near_duplicate(frame_1280, existing_hashes, max_hamming=dedup_hamming)
    if dup:
        return None

    out_path = out_dir / f"{clean_label}_{int(time.time() * 1000)}_{_frame_hash(frame_1280)[:6]}.png"
    cv2.imwrite(str(out_path), frame_1280)
    return out_path


def crop_hand_cards(
    frame_1280: np.ndarray,
    dataset_root: Path = DATASET_ROOT,
    subfolder: str = "_unsorted",
    num_slots: int = MAX_SLOTS,
    x_start: int = HAND_X_START,
    slot_width: int = SLOT_WIDTH,
    y1: int = HAND_Y1,
    y2: int = HAND_Y2,
) -> list[Path]:
    """Crop bottom hand card slots from a 1280x720 combat frame and save normalized 128x192 PNGs."""
    out_dir = dataset_root / "cards" / subfolder
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = frame_1280.shape[:2]
    saved: list[Path] = []
    ts = int(time.time() * 1000)

    for idx in range(num_slots):
        cx1 = max(0, min(w - 1, x_start + idx * slot_width))
        cx2 = max(cx1 + 1, min(w, cx1 + slot_width))
        cy1 = max(0, min(h - 1, y1))
        cy2 = max(cy1 + 1, min(h, y2))
        crop = frame_1280[cy1:cy2, cx1:cx2]
        if crop.size == 0 or float(crop.std()) < 10.0:
            continue
        norm = cv2.resize(crop, CARD_SIZE, interpolation=cv2.INTER_AREA)
        out_path = out_dir / f"card_{ts}_slot{idx + 1}.png"
        cv2.imwrite(str(out_path), norm)
        saved.append(out_path)
    return saved


def audit_dataset(dataset_root: Path = DATASET_ROOT, min_per_class: int = 20) -> dict[str, dict[str, int]]:
    """Count samples per class under screens/ and cards/."""
    report: dict[str, dict[str, int]] = {"screens": {}, "cards": {}}
    for kind in ("screens", "cards"):
        base = dataset_root / kind
        if not base.exists():
            continue
        for cls_dir in sorted(d for d in base.iterdir() if d.is_dir()):
            count = len(list(cls_dir.glob("*.png")) + list(cls_dir.glob("*.jpg")))
            report[kind][cls_dir.name] = count
    return report


def prepare_classification_dataset(
    kind: str = "screens",
    dataset_root: Path = DATASET_ROOT,
    val_ratio: float = 0.2,
) -> dict[str, int]:
    """Resize & split labeled images into prepared/<kind>/{train,val}/<class>/."""
    if kind not in ("screens", "cards"):
        raise ValueError("kind must be 'screens' or 'cards'")
    target_size = SCREEN_SIZE if kind == "screens" else CARD_SIZE
    src_root = dataset_root / kind
    dst_root = dataset_root / "prepared" / kind
    if dst_root.exists():
        shutil.rmtree(dst_root)

    stats = {"train": 0, "val": 0, "classes": 0}
    if not src_root.exists():
        return stats

    for cls_dir in sorted(d for d in src_root.iterdir() if d.is_dir() and not d.name.startswith("_")):
        files = sorted(list(cls_dir.glob("*.png")) + list(cls_dir.glob("*.jpg")))
        if not files:
            continue
        stats["classes"] += 1
        n_val = max(1, int(round(len(files) * val_ratio))) if len(files) >= 5 else 0
        for idx, img_path in enumerate(files):
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                continue
            resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
            split = "val" if idx < n_val else "train"
            out_dir = dst_root / split / cls_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"{img_path.stem}.png"), resized)
            stats[split] += 1
    return stats


def extract_frames_from_video(
    video_source: str,
    dataset_root: Path = DATASET_ROOT,
    subfolder: str = "_unsorted",
    step_sec: float = 1.5,
    max_frames: int = 120,
    also_crop_cards: bool = False,
) -> dict[str, int]:
    """Extract deduplicated 1280x720 frames (and optional hand cards) from a local .mp4 or YouTube URL."""
    src_path = Path(video_source)
    cleanup_tmp = False
    if not src_path.exists() and video_source.startswith(("http://", "https://")):
        import subprocess
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp(prefix="r1999_vid_"))
        out_tmpl = str(tmp_dir / "video.%(ext)s")
        cmd = ["yt-dlp", "-f", "b[height<=720]/bv*[height<=720]/b", "-o", out_tmpl]
        node_bin = shutil.which("node")
        if node_bin:
            cmd.extend(["--js-runtimes", f"node:{node_bin}", "--remote-components", "ejs:github"])
        cmd.append(video_source)
        subprocess.run(cmd, check=True)
        files = list(tmp_dir.glob("video.*"))
        if not files:
            raise RuntimeError("yt-dlp did not download a video file.")
        src_path = files[0]
        cleanup_tmp = True

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps * max(0.25, step_sec))))
    out_dir = dataset_root / "screens" / subfolder
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: list[int] = []
    stats = {"frames_saved": 0, "cards_saved": 0, "skipped_dup": 0}
    frame_idx = 0

    try:
        while stats["frames_saved"] < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, raw = cap.read()
            if not ok or raw is None:
                break
            frame = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
            dup, dh = is_near_duplicate(frame, seen_hashes, max_hamming=5)
            if dup:
                stats["skipped_dup"] += 1
            else:
                seen_hashes.append(dh)
                out_path = out_dir / f"vid_{frame_idx:06d}_{_frame_hash(frame)[:6]}.png"
                cv2.imwrite(str(out_path), frame)
                stats["frames_saved"] += 1
                if also_crop_cards:
                    cards = crop_hand_cards(frame, dataset_root=dataset_root, subfolder=subfolder)
                    stats["cards_saved"] += len(cards)
            frame_idx += frame_step
    finally:
        cap.release()
        if cleanup_tmp:
            shutil.rmtree(src_path.parent, ignore_errors=True)

    return stats


def _capture_1280(title_pattern: str = "Reverse: 1999") -> np.ndarray | None:
    cap = WindowCapturer(title_pattern=title_pattern, target_width=1280, target_height=720)
    if not cap.find_window():
        return None
    return cap.grab_frame()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reverse: 1999 CV Dataset Collector & Preprocessor")
    parser.add_argument("--capture-screen", type=str, default="", help="Chup 1 anh man hinh game va luu vao screens/<label>")
    parser.add_argument("--crop-cards", action="store_true", help="Chup man hinh combat va cat cac o la bai vao cards/_unsorted")
    parser.add_argument("--from-video", type=str, default="", help="Trich xuat frame sach 1280x720 tu file .mp4 hoac link YouTube")
    parser.add_argument("--step-sec", type=float, default=1.5, help="Khoang cach giay giua cac frame khi cat video")
    parser.add_argument("--max-frames", type=int, default=120, help="So frame toi da trich xuat tu 1 video")
    parser.add_argument("--also-cards", action="store_true", help="Cat luon o la bai khi chay --from-video")
    parser.add_argument("--image", type=str, default="", help="Dung file anh co san thay vi chup cua so game")
    parser.add_argument("--audit", action="store_true", help="Thong ke so luong mau hien co trong dataset")
    parser.add_argument("--prepare", choices=["screens", "cards"], help="Chuan hoa kich thuoc & chia train/val (80/20)")
    args = parser.parse_args(argv)

    if args.from_video:
        vstats = extract_frames_from_video(
            args.from_video,
            step_sec=args.step_sec,
            max_frames=args.max_frames,
            also_crop_cards=args.also_cards,
        )
        print(
            f"Trich xuat video xong: frames={vstats['frames_saved']}, "
            f"cards={vstats['cards_saved']}, bo_qua_trung={vstats['skipped_dup']}"
        )
        return 0

    if args.audit:
        rep = audit_dataset()
        for kind, classes in rep.items():
            print(f"[{kind}]")
            if not classes:
                print("  (chua co du lieu)")
            for cls_name, cnt in classes.items():
                warn = " <- CAN THEM (>=20)" if (not cls_name.startswith("_") and cnt < 20) else ""
                print(f"  - {cls_name}: {cnt} anh{warn}")
        return 0

    if args.prepare:
        stats = prepare_classification_dataset(args.prepare)
        print(f"Da chuan hoa '{args.prepare}': {stats['classes']} lop | train={stats['train']} | val={stats['val']}")
        return 0

    if args.capture_screen or args.crop_cards:
        if args.image:
            raw = cv2.imread(args.image)
            if raw is None:
                print(f"Khong doc duoc anh: {args.image}")
                return 1
            frame = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
        else:
            frame = _capture_1280()
            if frame is None:
                print("Khong tim thay cua so game 'Reverse: 1999'.")
                return 1

        if args.capture_screen:
            out = save_screen_sample(frame, args.capture_screen)
            print("Bo qua (anh trung lap)." if out is None else f"Da luu man hinh -> {out}")
        if args.crop_cards:
            saved = crop_hand_cards(frame)
            print(f"Da cat {len(saved)} la bai -> {DATASET_ROOT / 'cards' / '_unsorted'}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

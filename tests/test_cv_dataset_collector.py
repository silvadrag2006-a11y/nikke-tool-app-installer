from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np

from tools.cv_dataset_collector import (
    CARD_SIZE,
    SCREEN_SIZE,
    audit_dataset,
    crop_hand_cards,
    extract_frames_from_video,
    prepare_classification_dataset,
    save_screen_sample,
)


def test_save_screen_dedup_and_prepare(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    img1 = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    saved1 = save_screen_sample(img1, "combat", dataset_root=tmp_path)
    assert saved1 is not None and saved1.exists()

    # Exact duplicate should be skipped
    saved_dup = save_screen_sample(img1.copy(), "combat", dataset_root=tmp_path)
    assert saved_dup is None

    # Save 5 more distinct samples so train/val split creates both sets
    for i in range(5):
        frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        assert save_screen_sample(frame, "combat", dataset_root=tmp_path) is not None

    cropped = crop_hand_cards(img1, dataset_root=tmp_path, num_slots=3)
    assert len(cropped) == 3
    for p in cropped:
        c_img = cv2.imread(str(p))
        assert c_img is not None
        assert (c_img.shape[1], c_img.shape[0]) == CARD_SIZE

    rep = audit_dataset(tmp_path)
    assert rep["screens"]["combat"] == 6
    assert rep["cards"]["_unsorted"] == 3

    stats = prepare_classification_dataset("screens", dataset_root=tmp_path)
    assert stats["classes"] == 1
    assert stats["train"] + stats["val"] == 6
    assert stats["val"] >= 1
    first_train = next((tmp_path / "prepared" / "screens" / "train" / "combat").glob("*.png"))
    t_img = cv2.imread(str(first_train))
    assert t_img is not None
    assert (t_img.shape[1], t_img.shape[0]) == SCREEN_SIZE


def test_extract_frames_from_video(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    rng = np.random.default_rng(123)
    for i in range(25):
        # 2 distinct scenes (frames 0..14 vs 15..24)
        seed_val = 0 if i < 15 else 1
        if i in (0, 15):
            frame = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    vstats = extract_frames_from_video(
        str(vid_path),
        dataset_root=tmp_path,
        step_sec=1.0,
        max_frames=10,
        also_crop_cards=True,
    )
    assert vstats["frames_saved"] >= 2
    assert vstats["cards_saved"] >= 14

"""Smart context-aware screenshot capture + GitHub archive push & local cleanup."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .auto_player import AutoPlayConfig, classify_screen_and_decide, sense_bloodtithe_state
from .card_vision import detect_hand_cards_with_xy


@dataclass(frozen=True)
class SnapshotResult:
    ok: bool
    phase: str
    local_path: Path | None
    pushed_to_git: bool
    cleaned_local: bool
    message: str


def build_smart_snapshot_name(
    frame_bgr: np.ndarray,
    boxes: list[tuple[Any, str, float]],
) -> tuple[str, str]:
    """Analyze frame context (phase, round, Bloodtithe, card count) -> (phase, filename)."""
    cfg = AutoPlayConfig(mode="bloodtithe")
    bt = sense_bloodtithe_state(boxes)
    dec = classify_screen_and_decide(boxes, cfg, runs_done=0, norm_bgr=frame_bgr, bloodtithe_state=bt)
    phase = re.sub(r"[^a-z0-9_]+", "_", dec.screen_state.lower()).strip("_") or "unknown"

    tags: list[str] = [phase]
    if bt.round_num > 1 or phase in ("combat", "battling_anim"):
        tags.append(f"r{bt.round_num}")
    if bt.bloodtithe_points > 0:
        tags.append(f"bt{bt.bloodtithe_points}_{bt.max_bloodtithe}")

    cards, _ = detect_hand_cards_with_xy(frame_bgr, ocr_boxes=boxes)
    if cards:
        tags.append(f"c{len(cards)}")
        ults = sum(1 for c in cards if c.is_ultimate)
        if ults:
            tags.append(f"ult{ults}")

    joined = " ".join(t.lower() for _, t, _ in boxes if t)
    if "select a skill target" in joined:
        tags.append("select_target")
    elif "gates of horn" in joined or "adaptive" in joined:
        tags.append("gates_adaptive")

    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = "_".join(tags)
    return phase, f"{ts}_{stem}.png"


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=45,
    )


def _diagnose_git_auth_error(stderr: str, repo_dir: Path) -> str:
    low = (stderr or "").lower()
    remote_res = _run_git(["remote", "get-url", "origin"], cwd=repo_dir)
    remote_url = (remote_res.stdout or "").strip() or "(không rõ origin)"
    user_res = _run_git(["config", "user.name"], cwd=repo_dir)
    git_user = (user_res.stdout or "").strip() or "(chưa cấu hình user.name)"

    if any(k in low for k in ("403", "authentication", "permission denied", "could not read username", "denied to")):
        return (
            f"Lỗi xác thực GitHub khi push lên '{remote_url}' (git user='{git_user}'). "
            f"Hãy kiểm tra Credential Manager hoặc chạy `gh auth login` / `gh auth setup-git`. "
            f"Chi tiết: {stderr.strip()}"
        )
    return f"Git push thất bại ({remote_url}): {stderr.strip()}"


def push_snapshot_to_github(
    file_path: Path,
    repo_dir: Path,
    phase: str,
    cleanup_local: bool = True,
) -> tuple[bool, bool, str]:
    """Stage, commit, and push snapshot to origin; delete local file ONLY after push succeeds."""
    rel = file_path.relative_to(repo_dir).as_posix()
    add_res = _run_git(["add", rel], cwd=repo_dir)
    if add_res.returncode != 0:
        return False, False, f"git add lỗi: {add_res.stderr.strip()}"

    cm_res = _run_git(["commit", "-m", f"data(snapshot): archive {phase} ({file_path.name})"], cwd=repo_dir)
    if cm_res.returncode != 0:
        return False, False, f"git commit lỗi: {(cm_res.stderr or cm_res.stdout).strip()}"

    push_res = _run_git(["push", "origin", "HEAD"], cwd=repo_dir)
    if push_res.returncode != 0:
        # Try auto-fixing credential helper via `gh auth setup-git` if gh CLI is signed in
        gh_fix = subprocess.run(["gh", "auth", "setup-git"], cwd=str(repo_dir), capture_output=True, text=True)
        if gh_fix.returncode == 0:
            push_res = _run_git(["push", "origin", "HEAD"], cwd=repo_dir)

    if push_res.returncode != 0:
        return False, False, _diagnose_git_auth_error(push_res.stderr, repo_dir)

    cleaned = False
    if cleanup_local and file_path.exists():
        # Remove only working-tree file without staging deletion so archive remains in Git history/cloud
        # Or keep tracked? Wait: deleting working file & leaving untracked? No, git rm --cached keeps local light?
        # Wait: if we delete a tracked file on disk, `git status` shows `D`!
        # Better: store in `git` via commit+push, then `git update-index --assume-unchanged` + delete local file
        # OR push to a dedicated `snapshots` orphan/archive path? Even simpler: `git update-index --skip-worktree` + unlink!
        _run_git(["update-index", "--skip-worktree", rel], cwd=repo_dir)
        file_path.unlink(missing_ok=True)
        cleaned = True

    return True, cleaned, f"Đã lưu & push '{rel}' lên GitHub" + (" (đã dọn file local)" if cleaned else "")


def capture_and_archive_snapshot(
    frame_bgr: np.ndarray,
    repo_dir: Path,
    ocr_engine: Any | None = None,
    push_git: bool = True,
    cleanup_local: bool = True,
) -> SnapshotResult:
    """Analyze a 1280x720 frame, save with smart context filename, push to GitHub, and clean local."""
    if frame_bgr is None or frame_bgr.size == 0:
        return SnapshotResult(False, "unknown", None, False, False, "Frame rỗng, không thể chụp.")

    if ocr_engine is None:
        from core.ocr.ocr_engine import OcrEngine

        ocr_engine = OcrEngine()

    norm = cv2.resize(frame_bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    boxes = ocr_engine.read_boxes(norm)
    phase, fname = build_smart_snapshot_name(norm, boxes)
    dest = repo_dir / "datasets" / "cv_classifier" / "archive" / phase / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), norm)

    if not push_git:
        return SnapshotResult(True, phase, dest, False, False, f"Đã lưu ảnh '{dest.name}' (chỉ local).")

    pushed, cleaned, msg = push_snapshot_to_github(dest, repo_dir, phase, cleanup_local=cleanup_local)
    return SnapshotResult(pushed, phase, None if cleaned else dest, pushed, cleaned, msg)

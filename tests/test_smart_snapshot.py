from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.autonomous.smart_snapshot import (
    build_smart_snapshot_name,
    capture_and_archive_snapshot,
)


def test_build_smart_snapshot_name() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes = [
        ((40, 40, 160, 70), "Round: 5/20", 0.95),
        ((1130, 430, 1230, 470), "24/103", 0.94),
    ]
    phase, fname = build_smart_snapshot_name(frame, boxes)
    assert phase == "battling_anim"
    assert "_r5_" in fname
    assert "_bt24_103" in fname
    assert fname.endswith(".png")


def test_snapshot_git_push_cleanup_and_auth_error_reporting(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    frame = np.full((720, 1280, 3), 50, dtype=np.uint8)

    class _FakeOcr:
        def read_boxes(self, _bgr):
            return [((420, 210, 860, 250), "Select a skill target", 0.96)]

    # Case 1: Push succeeds -> local file cleaned up
    def fake_run_ok(args, cwd):
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr("core.autonomous.smart_snapshot._run_git", fake_run_ok)
    res_ok = capture_and_archive_snapshot(frame, repo, ocr_engine=_FakeOcr(), push_git=True, cleanup_local=True)
    assert res_ok.ok is True
    assert res_ok.pushed_to_git is True
    assert res_ok.cleaned_local is True
    assert res_ok.phase == "combat_target"
    assert not list((repo / "datasets").rglob("*.png"))

    # Case 2: Push fails with 403 auth error -> local file PRESERVED + clear credential error
    def fake_run_auth_err(args, cwd):
        if args and args[0] == "push":
            return subprocess.CompletedProcess(args, 128, stdout="", stderr="remote: Permission to repo denied (403)")
        if args[:2] == ["remote", "get-url"]:
            return subprocess.CompletedProcess(args, 0, stdout="https://github.com/example/repo.git", stderr="")
        if args[:2] == ["config", "user.name"]:
            return subprocess.CompletedProcess(args, 0, stdout="wrong_user", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr("core.autonomous.smart_snapshot._run_git", fake_run_auth_err)
    monkeypatch.setattr(
        "core.autonomous.smart_snapshot.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess([], 1, stdout="", stderr=""),
    )
    res_err = capture_and_archive_snapshot(frame, repo, ocr_engine=_FakeOcr(), push_git=True, cleanup_local=True)
    assert res_err.ok is False
    assert res_err.pushed_to_git is False
    assert res_err.cleaned_local is False
    assert "Lỗi xác thực GitHub" in res_err.message
    assert len(list((repo / "datasets").rglob("*.png"))) == 1

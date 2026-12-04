"""Session persistence (atomic write), checkpointing & Server Daily/Weekly Reset handler."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def compute_server_cycle_ids(
    now_utc: datetime,
    server_reset_hour_utc: int = 20,
) -> tuple[str, str]:
    """
    Compute (server_cycle_id, server_week_id) for the given UTC timestamp.
    Example: NIKKE Global/SEA resets at 05:00 UTC+9 == 20:00 UTC (previous UTC day).
    """
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    # Shift clock so server reset aligns with 00:00 of the shifted date
    shifted = now_utc - timedelta(hours=server_reset_hour_utc)
    cycle_id = shifted.strftime("%Y-%m-%d")
    iso_year, iso_week, _ = shifted.isocalendar()
    week_id = f"{iso_year}-W{iso_week:02d}"
    return cycle_id, week_id


def is_in_reset_grace_window(
    now_utc: datetime,
    server_reset_hour_utc: int = 20,
    grace_seconds: int = 60,
) -> bool:
    """Return True when within ±grace_seconds of the daily server reset boundary."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    reset_today = now_utc.replace(hour=server_reset_hour_utc, minute=0, second=0, microsecond=0)
    for delta_days in (-1, 0, 1):
        boundary = reset_today + timedelta(days=delta_days)
        if abs((now_utc - boundary).total_seconds()) <= grace_seconds:
            return True
    return False


class SessionStateManager:
    """Manages logs/session_state.json with atomic writes, checkpoints, and daily reset archiving."""

    def __init__(
        self,
        state_path: Path,
        summaries_dir: Path,
        profile_name: str = "default_daily",
        server_reset_hour_utc: int = 20,
    ) -> None:
        self.state_path = Path(state_path)
        self.summaries_dir = Path(summaries_dir)
        self.profile_name = profile_name
        self.server_reset_hour_utc = server_reset_hour_utc
        self.state: dict[str, Any] = {}

    def _new_state(self, cycle_id: str, week_id: str) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "profile": self.profile_name,
            "server_cycle_id": cycle_id,
            "server_week_id": week_id,
            "last_updated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "session_stats": {
                "runs_started": 1,
                "battles_won": 0,
                "battles_lost": 0,
                "incidents_count": 0,
            },
            "tasks_state": {},
        }

    def save(self) -> None:
        """Atomically write session_state.json using temp file + os.replace."""
        self.state["last_updated"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(self.state, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.state_path)

    def load_or_reset(self, now_utc: datetime | None = None, force_recheck: bool = False) -> bool:
        """
        Load existing session_state.json or reset if server_cycle_id changed.
        Returns True if a daily reset occurred.
        """
        now = now_utc or datetime.now(timezone.utc)
        cycle_id, week_id = compute_server_cycle_ids(now, self.server_reset_hour_utc)

        if not self.state_path.exists():
            self.state = self._new_state(cycle_id, week_id)
            self.save()
            return False

        with self.state_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)

        old_cycle = loaded.get("server_cycle_id")
        if old_cycle != cycle_id:
            # Archive previous day's state to logs/summaries/
            self.summaries_dir.mkdir(parents=True, exist_ok=True)
            archive_path = self.summaries_dir / f"summary_{old_cycle or 'unknown'}.json"
            shutil.copy2(self.state_path, archive_path)
            self.state = self._new_state(cycle_id, week_id)
            self.save()
            return True

        self.state = loaded
        self.state["session_stats"]["runs_started"] = int(
            self.state.get("session_stats", {}).get("runs_started", 0)
        ) + 1
        if force_recheck:
            for task_info in self.state.get("tasks_state", {}).values():
                if task_info.get("status") in ("COMPLETED", "BLOCKED_PROGRESSION"):
                    task_info["status"] = "PENDING"
        self.save()
        return False

    def get_task_status(self, mode: str) -> str:
        return str(self.state.get("tasks_state", {}).get(mode, {}).get("status", "PENDING"))

    def update_task(
        self,
        mode: str,
        status: str,
        checkpoint: dict[str, Any] | None = None,
        cooldown_sec: float | None = None,
        notes: str = "",
    ) -> None:
        tasks = self.state.setdefault("tasks_state", {})
        entry = tasks.setdefault(mode, {})
        entry["status"] = status
        entry["last_run_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        if checkpoint is not None:
            entry["checkpoint"] = checkpoint
        if cooldown_sec is not None:
            entry["cooldown_until_epoch"] = datetime.now(timezone.utc).timestamp() + cooldown_sec
        else:
            entry.pop("cooldown_until_epoch", None)
        if notes:
            entry["notes"] = notes
        self.save()

    def is_in_cooldown(self, mode: str, now_epoch: float | None = None) -> bool:
        entry = self.state.get("tasks_state", {}).get(mode, {})
        until = entry.get("cooldown_until_epoch")
        if until is None:
            return False
        ts = now_epoch if now_epoch is not None else datetime.now(timezone.utc).timestamp()
        return ts < float(until)

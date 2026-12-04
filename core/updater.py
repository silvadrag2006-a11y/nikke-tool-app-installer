"""Auto-Updater: checks GitHub Releases for newer Setup.exe and runs in-place upgrade."""

from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.version import APP_VERSION, GITHUB_LATEST_RELEASE_API


def parse_version(ver: str) -> tuple[int, ...]:
    """Parse 'v1.2.3' or '1.2.3' into an integer tuple (1, 2, 3)."""
    cleaned = ver.strip().lstrip("vV")
    parts: list[int] = []
    for token in cleaned.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def is_newer_version(remote_ver: str, current_ver: str = APP_VERSION) -> bool:
    """Return True if remote_ver is strictly newer than current_ver."""
    r = parse_version(remote_ver)
    c = parse_version(current_ver)
    max_len = max(len(r), len(c))
    r_pad = r + (0,) * (max_len - len(r))
    c_pad = c + (0,) * (max_len - len(c))
    return r_pad > c_pad


@dataclass(frozen=True)
class UpdateInfo:
    available: bool
    current_version: str
    latest_version: str
    installer_url: str | None = None
    release_notes: str = ""


def parse_release_payload(payload: dict[str, Any], current_ver: str = APP_VERSION) -> UpdateInfo:
    """Extract version and Setup.exe asset URL from a GitHub Releases API JSON object."""
    tag = str(payload.get("tag_name") or current_ver)
    newer = is_newer_version(tag, current_ver)
    installer_url: str | None = None
    for asset in payload.get("assets", []):
        name = str(asset.get("name", ""))
        if name.lower().endswith(".exe") and "setup" in name.lower():
            installer_url = str(asset.get("browser_download_url", ""))
            break
    return UpdateInfo(
        available=newer and bool(installer_url),
        current_version=current_ver,
        latest_version=tag.lstrip("vV"),
        installer_url=installer_url,
        release_notes=str(payload.get("body", ""))[:400],
    )


def check_for_update(
    api_url: str = GITHUB_LATEST_RELEASE_API,
    current_ver: str = APP_VERSION,
    timeout_sec: float = 6.0,
) -> UpdateInfo:
    """Query GitHub Releases API for a newer installer release."""
    req = urllib.request.Request(
        api_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "NikkePCAuto-Updater"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return parse_release_payload(payload, current_ver=current_ver)


def download_and_launch_installer(installer_url: str, silent_upgrade: bool = True) -> Path:
    """Download the Setup.exe to %TEMP% and launch it for in-place upgrade."""
    fname = Path(installer_url.split("?")[0]).name or "NIKKE-PC-Automation-Setup.exe"
    dest = Path(tempfile.gettempdir()) / fname
    req = urllib.request.Request(installer_url, headers={"User-Agent": "NikkePCAuto-Updater"})
    with urllib.request.urlopen(req, timeout=60.0) as resp, dest.open("wb") as fh:
        fh.write(resp.read())

    cmd = [str(dest)]
    if silent_upgrade:
        cmd.extend(["/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"])
    subprocess.Popen(cmd)
    return dest

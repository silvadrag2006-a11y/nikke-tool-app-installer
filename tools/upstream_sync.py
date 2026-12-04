"""Semi-automated Upstream Sync: safely merges Advise DB, Nikke aliases & Meta comps."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


def _backup_file(path: Path) -> Path | None:
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = path.with_name(f"{path.stem}.{stamp}.bak.json")
    shutil.copy2(path, bak)
    return bak


def merge_advise_db(local_path: Path, upstream_data: dict[str, Any]) -> dict[str, int]:
    """Merge upstream Advise dialogues while preserving all verified_local=True entries."""
    _backup_file(local_path)
    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as fh:
            local_db = json.load(fh)
    else:
        local_db = {"version": "1.0", "nikkes": {}}

    added_nikkes = 0
    added_dialogues = 0
    local_nikkes = local_db.setdefault("nikkes", {})

    for nid, up_info in upstream_data.get("nikkes", {}).items():
        if nid not in local_nikkes:
            local_nikkes[nid] = up_info
            added_nikkes += 1
            added_dialogues += len(up_info.get("dialogues", []))
            continue

        existing_qs = {d["question"].strip().lower(): d for d in local_nikkes[nid].get("dialogues", [])}
        for up_dlg in up_info.get("dialogues", []):
            q_key = up_dlg["question"].strip().lower()
            if q_key in existing_qs:
                if existing_qs[q_key].get("verified_local"):
                    continue  # Never overwrite locally verified answers
                existing_qs[q_key].update(up_dlg)
            else:
                local_nikkes[nid].setdefault("dialogues", []).append(up_dlg)
                added_dialogues += 1

    with local_path.open("w", encoding="utf-8") as fh:
        json.dump(local_db, fh, ensure_ascii=False, indent=2)
    return {"added_nikkes": added_nikkes, "added_dialogues": added_dialogues}


def merge_alias_map(local_path: Path, upstream_data: dict[str, Any]) -> dict[str, int]:
    """Merge new Nikke metadata and aliases without deleting local entries."""
    _backup_file(local_path)
    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as fh:
            local_map = json.load(fh)
    else:
        local_map = {"schema_version": "1.0", "nikkes": {}}

    added = 0
    local_nikkes = local_map.setdefault("nikkes", {})
    for nid, up_info in upstream_data.get("nikkes", {}).items():
        if nid not in local_nikkes:
            local_nikkes[nid] = up_info
            added += 1
        else:
            existing_aliases = set(local_nikkes[nid].get("aliases", []))
            for a in up_info.get("aliases", []):
                existing_aliases.add(a)
            local_nikkes[nid]["aliases"] = sorted(existing_aliases)

    with local_path.open("w", encoding="utf-8") as fh:
        json.dump(local_map, fh, ensure_ascii=False, indent=2)
    return {"added_nikkes": added}

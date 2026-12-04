"""Multi-Game Workspace Manager: lists, creates, loads & saves per-game configs & flows."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GameConfig:
    game_id: str
    display_name: str
    backend: str  # "pc_wgc" or "adb"
    window_title_pattern: str
    adb_serial: str
    target_width: int
    target_height: int
    description: str
    game_dir: Path


class GameManager:
    """Manages isolated game configurations under games/<game_id>/."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)
        self.games_dir = self.data_root / "games"
        self.games_dir.mkdir(parents=True, exist_ok=True)

    def list_games(self) -> list[GameConfig]:
        """Return all valid game configurations sorted by display_name."""
        configs: list[GameConfig] = []
        for sub in sorted(self.games_dir.iterdir()):
            meta_path = sub / "game.json"
            if not sub.is_dir() or not meta_path.exists():
                continue
            configs.append(self.load_game(sub.name))
        return sorted(configs, key=lambda g: g.display_name.lower())

    def load_game(self, game_id: str) -> GameConfig:
        gdir = self.games_dir / game_id
        meta_path = gdir / "game.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Game config not found: {meta_path}")
        raw = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        res = raw.get("target_resolution", {})
        return GameConfig(
            game_id=str(raw.get("game_id", game_id)),
            display_name=str(raw.get("display_name", game_id)),
            backend=str(raw.get("backend", "pc_wgc")),
            window_title_pattern=str(raw.get("window_title_pattern", "")),
            adb_serial=str(raw.get("adb_serial", "")),
            target_width=int(res.get("width", 1280)),
            target_height=int(res.get("height", 720)),
            description=str(raw.get("description", "")),
            game_dir=gdir,
        )

    def create_game(
        self,
        game_id: str,
        display_name: str,
        backend: str = "pc_wgc",
        window_title_pattern: str = "",
        adb_serial: str = "",
        target_width: int = 1280,
        target_height: int = 720,
        description: str = "",
    ) -> GameConfig:
        """Create a new game workspace with starter selectors_roi.json, flow.json & assets/."""
        slug = re.sub(r"[^a-z0-9_]+", "_", game_id.strip().lower()).strip("_")
        if not slug:
            raise ValueError("Invalid game_id")
        gdir = self.games_dir / slug
        if gdir.exists():
            raise FileExistsError(f"Game '{slug}' already exists.")

        template_name = "template_adb_emulator" if backend == "adb" else "template_pc_game"
        template_dir = self.games_dir / template_name
        if template_dir.exists():
            shutil.copytree(template_dir, gdir)
        else:
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "selectors_roi.json").write_text(
                json.dumps({"resolution": f"{target_width}x{target_height}", "screens": {}}, indent=2),
                encoding="utf-8",
            )
            (gdir / "flow.json").write_text(
                json.dumps({"schema_version": "1.0", "rules": []}, indent=2),
                encoding="utf-8",
            )

        for cat in ("anchors", "buttons", "indicators"):
            (gdir / "assets" / f"resolution_{target_width}x{target_height}" / cat).mkdir(
                parents=True, exist_ok=True
            )

        meta = {
            "schema_version": "1.0",
            "game_id": slug,
            "display_name": display_name.strip() or slug,
            "backend": backend,
            "window_title_pattern": window_title_pattern,
            "adb_serial": adb_serial,
            "target_resolution": {"width": target_width, "height": target_height},
            "description": description,
        }
        (gdir / "game.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.load_game(slug)

    def load_selectors(self, game_id: str) -> dict[str, Any]:
        p = self.games_dir / game_id / "selectors_roi.json"
        if not p.exists():
            return {"resolution": "1280x720", "screens": {}}
        return json.loads(p.read_text(encoding="utf-8-sig"))

    def load_flow(self, game_id: str) -> dict[str, Any]:
        p = self.games_dir / game_id / "flow.json"
        if not p.exists():
            return {"schema_version": "1.0", "rules": []}
        return json.loads(p.read_text(encoding="utf-8-sig"))

    def save_flow(self, game_id: str, flow_data: dict[str, Any]) -> None:
        p = self.games_dir / game_id / "flow.json"
        p.write_text(json.dumps(flow_data, ensure_ascii=False, indent=2), encoding="utf-8")

"""Configuration loader with JSON Schema validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import jsonschema
except ImportError:  # pragma: no cover - handled gracefully before pip install
    jsonschema = None


class ConfigError(RuntimeError):
    """Raised when a configuration file is missing or fails schema validation."""


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file (accepts both UTF-8 and UTF-8 with BOM from Windows tools)."""
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def validate_against_schema(data: dict[str, Any], schema_path: Path, source_name: str) -> None:
    """Validate a parsed JSON dictionary against a JSON Schema file."""
    if jsonschema is None:
        return
    schema = load_json(schema_path)
    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ConfigError(f"Schema validation failed for {source_name}: {exc.message}") from exc


class ConfigManager:
    """Loads and validates system settings, ROI selectors, hotkeys, and profiles."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir else Path(__file__).resolve().parent.parent
        self.config_dir = self.root_dir / "config"
        self.schemas_dir = self.config_dir / "schemas"

    def load_settings(self) -> dict[str, Any]:
        """Load and validate config/settings.json."""
        data = load_json(self.config_dir / "settings.json")
        validate_against_schema(data, self.schemas_dir / "settings.schema.json", "settings.json")
        return data

    def load_selectors_roi(self) -> dict[str, Any]:
        """Load and validate config/selectors_roi.json."""
        data = load_json(self.config_dir / "selectors_roi.json")
        validate_against_schema(
            data, self.schemas_dir / "selectors_roi.schema.json", "selectors_roi.json"
        )
        return data

    def load_hotkeys(self) -> dict[str, Any]:
        """Load config/pc_hotkeys.json."""
        return load_json(self.config_dir / "pc_hotkeys.json")

    def load_profile(self, profile_name: str) -> dict[str, Any]:
        """Load and validate config/profiles/<profile_name>.json."""
        profile_path = self.config_dir / "profiles" / f"{profile_name}.json"
        data = load_json(profile_path)
        validate_against_schema(data, self.schemas_dir / "profile.schema.json", profile_path.name)
        return data

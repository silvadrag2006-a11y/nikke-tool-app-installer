"""Auto-Config Generator: compiles UIGraph JSON into local selectors_roi.json & flow.json."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ui_graph import GraphEdge, Hotspot, ScreenNode, UIGraph


@dataclass(frozen=True)
class GeneratedConfigSummary:
    screens_exported: int
    rois_exported: int
    rules_exported: int
    skipped_forbidden: int
    skipped_manual_screens: int


def _parse_resolution(resolution: str) -> tuple[int, int]:
    parts = resolution.lower().split("x")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return 1280, 720


def _atomic_write_json(path: Path, payload: dict[str, Any], backup: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(".bak.json"))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _priority_for_node(node: ScreenNode, hotspot: Hotspot) -> int:
    # Higher number runs first in FlowEngine-style rule lists.
    if node.screen_type == "popup" and hotspot.semantic_role in ("close", "back", "dismiss"):
        return 90
    if node.mode_type == "auto_farm" and hotspot.semantic_role in ("farm", "replay", "battle"):
        return 70
    if node.mode_type == "semi_auto":
        return 50
    return 30


def _keywords_for_hotspot(hs: Hotspot) -> list[str]:
    kws: list[str] = []
    for candidate in (hs.ocr_text, hs.label):
        text = candidate.strip()
        if text and text.lower() not in {k.lower() for k in kws}:
            kws.append(text)
    return kws


def merge_graphs(core_graph: UIGraph, event_graphs: list[UIGraph] | None = None) -> UIGraph:
    """Merge core_ui graph with optional temporary event graphs without mutating inputs."""
    merged = UIGraph(graph_scope=core_graph.graph_scope, resolution=core_graph.resolution)
    for g in [core_graph, *(event_graphs or [])]:
        for node in g.nodes.values():
            merged.upsert_node(ScreenNode.from_dict(node.to_dict()))
        for edge in g.edges:
            merged.edges.append(GraphEdge(**edge.__dict__))
    return merged


def generate_configs_from_graph(
    graph: UIGraph,
    game_dir: Path,
    event_graphs: list[UIGraph] | None = None,
    include_caution: bool = False,
) -> GeneratedConfigSummary:
    """Compile learned UI graph(s) into selectors_roi.json and flow.json for local execution.

    Safety guarantees:
    - Never exports rules for forbidden hotspots or forbidden screen types.
    - Never exports click rules for `manual_or_guided` screens (e.g. story puzzles).
    - Keeps existing config files backed up as `.bak.json`.
    """
    merged = merge_graphs(graph, event_graphs)
    width, height = _parse_resolution(merged.resolution)
    allowed_risks = {"safe", "caution"} if include_caution else {"safe"}

    selectors_screens: dict[str, Any] = {}
    rules: list[dict[str, Any]] = []
    roi_count = 0
    skipped_forbidden = 0
    skipped_manual_screens = 0

    for screen_id, node in sorted(merged.nodes.items()):
        if node.mode_type == "forbidden" or node.screen_type in (
            "gacha",
            "shop",
            "payment",
            "account_settings",
        ):
            skipped_forbidden += len(node.hotspots)
            continue

        if node.mode_type == "manual_or_guided":
            skipped_manual_screens += 1
            # Still export ROIs for passive reading/detection, just do not emit auto-click rules.
            rois_only: dict[str, Any] = {}
            for hid, hs in sorted(node.hotspots.items()):
                if hs.risk_level == "forbidden":
                    skipped_forbidden += 1
                    continue
                rois_only[hid] = {
                    "box": hs.to_pixel_box(width, height),
                    "purpose": "ocr_text",
                    "scroll_offset": list(hs.scroll_offset),
                    "label": hs.label,
                }
                roi_count += 1
            selectors_screens[screen_id] = {
                "anchors": [],
                "scope": node.scope,
                "screen_type": node.screen_type,
                "mode_type": node.mode_type,
                "rois": rois_only,
            }
            continue

        rois: dict[str, Any] = {}
        for hid, hs in sorted(node.hotspots.items()):
            if hs.risk_level == "forbidden":
                skipped_forbidden += 1
                continue
            rois[hid] = {
                "box": hs.to_pixel_box(width, height),
                "purpose": "ocr_text" if hs.ocr_text else "button_region",
                "scroll_offset": list(hs.scroll_offset),
                "label": hs.label,
                "risk_level": hs.risk_level,
            }
            roi_count += 1

            if hs.risk_level not in allowed_risks:
                continue

            # Only emit click rule if we have OCR/label keywords to avoid blind clicks.
            kws = _keywords_for_hotspot(hs)
            if not kws:
                continue

            rule_when: dict[str, Any] = {
                "screen": screen_id,
                "ocr_contains": {
                    "roi": hid,
                    "keywords": kws,
                },
            }
            rule: dict[str, Any] = {
                "rule_id": f"auto_{screen_id}_{hid}",
                "name": f"[{node.scope}] Click '{hs.label}' on {screen_id}",
                "enabled": True,
                "priority": _priority_for_node(node, hs),
                "cooldown_sec": 2.0,
                "when": rule_when,
                "actions": [
                    {"type": "click_roi", "screen": screen_id, "roi": hid},
                    {"type": "wait_ms", "ms": 700},
                ],
                "meta": {
                    "source": "auto_config_generator",
                    "scope": node.scope,
                    "target_screen_id": hs.target_screen_id,
                    "scroll_offset": list(hs.scroll_offset),
                },
            }
            rules.append(rule)

        selectors_screens[screen_id] = {
            "anchors": [],
            "scope": node.scope,
            "screen_type": node.screen_type,
            "mode_type": node.mode_type,
            "scrollable_directions": list(node.scrollable_directions),
            "rois": rois,
        }

    rules.sort(key=lambda r: r["priority"], reverse=True)

    selectors_payload = {
        "resolution": merged.resolution,
        "screens": selectors_screens,
    }
    flow_payload = {
        "schema_version": "1.0",
        "rules": rules,
    }

    _atomic_write_json(game_dir / "selectors_roi.json", selectors_payload, backup=True)
    _atomic_write_json(game_dir / "flow.json", flow_payload, backup=True)

    return GeneratedConfigSummary(
        screens_exported=len(selectors_screens),
        rois_exported=roi_count,
        rules_exported=len(rules),
        skipped_forbidden=skipped_forbidden,
        skipped_manual_screens=skipped_manual_screens,
    )

"""Frontier-guided BFS & Reverse: 1999 exploration coverage tracker."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .safety_guard import SafetyGuard
from .ui_graph import GraphEdge, ScreenNode, UIGraph


@dataclass
class CoverageReport:
    visited_targets: list[str] = field(default_factory=list)
    missing_targets: list[str] = field(default_factory=list)
    frontier_screens: list[str] = field(default_factory=list)

    @property
    def total_targets(self) -> int:
        return len(self.visited_targets) + len(self.missing_targets)

    @property
    def coverage_pct(self) -> float:
        return round((len(self.visited_targets) / self.total_targets * 100.0), 1) if self.total_targets else 100.0


def _screen_has_unexplored_allowed(
    node: ScreenNode,
    safety_guard: SafetyGuard,
    allow_caution: bool,
    root_whitelist: dict[str, list[list[float]]] | None = None,
) -> bool:
    wl = (root_whitelist or {}).get(node.screen_id)
    for hs in node.hotspots.values():
        if hs.explored:
            continue
        if wl:
            cx = (hs.box_norm[0] + hs.box_norm[2]) / 2.0
            cy = (hs.box_norm[1] + hs.box_norm[3]) / 2.0
            if not any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in wl):
                continue
        if node.screen_type.lower() in ("popup", "notice_popup") and hs.source in ("contour", "red_dot"):
            continue
        check = safety_guard.assess(
            text=f"{hs.label} {hs.ocr_text}",
            semantic_role=hs.semantic_role,
            screen_type=node.screen_type,
            box_norm=hs.box_norm,
            analyzer_risk=hs.risk_level,
            allow_caution=allow_caution,
        )
        if check.allowed_for_explore:
            return True
    return False


def find_nearest_frontier(
    graph: UIGraph,
    start_screen_id: str,
    safety_guard: SafetyGuard,
    allow_caution: bool = True,
    root_whitelist: dict[str, list[list[float]]] | None = None,
) -> tuple[str | None, list[GraphEdge]]:
    """BFS from start_screen_id to nearest OTHER screen with unexplored allowed hotspots."""
    if start_screen_id not in graph.nodes:
        return (None, [])

    adj: dict[str, list[GraphEdge]] = {}
    for edge in graph.edges:
        if edge.success_count > 0 and edge.source_id != edge.target_id:
            adj.setdefault(edge.source_id, []).append(edge)

    queue: deque[tuple[str, list[GraphEdge]]] = deque([(start_screen_id, [])])
    visited = {start_screen_id}
    while queue:
        cur_id, path = queue.popleft()
        for edge in adj.get(cur_id, []):
            nxt = edge.target_id
            if nxt in visited or nxt not in graph.nodes:
                continue
            new_path = path + [edge]
            if _screen_has_unexplored_allowed(
                graph.nodes[nxt], safety_guard, allow_caution, root_whitelist
            ):
                return (nxt, new_path)
            visited.add(nxt)
            queue.append((nxt, new_path))
    return (None, [])


class CoverageTracker:
    """Checks UIGraph against user-annotated key hubs & 9 Enter Show gameplay modes."""

    def __init__(self, target_specs: list[dict[str, str]]) -> None:
        self.target_specs = list(target_specs)

    @classmethod
    def from_annotated_zones(cls, path: Path) -> CoverageTracker:
        path = Path(path)
        if not path.exists():
            return cls([])
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        specs: list[dict[str, str]] = []
        screens = raw.get("screens", {})

        # Track core root hubs.
        for key, item in (screens.get("main_lobby", {}).get("focus_hotspots") or {}).items():
            opens = str(item.get("opens", "")).strip()
            if opens:
                specs.append({"id": opens, "label": str(item.get("label", key))})

        # Track all 9 gameplay mode tabs inside Enter Show.
        tabs = screens.get("enter_show_modes_hub", {}).get("mode_tab_bar", {}).get("tabs", [])
        for tab in tabs:
            tid = str(tab.get("id", "")).strip()
            if tid:
                specs.append({"id": tid, "label": str(tab.get("label", tid))})

        return cls(specs)

    def evaluate(
        self,
        graph: UIGraph,
        safety_guard: SafetyGuard | None = None,
        allow_caution: bool = True,
        root_whitelist: dict[str, list[list[float]]] | None = None,
    ) -> CoverageReport:
        report = CoverageReport()
        # Build lowercase haystack of discovered screen IDs, display names & known aliases.
        alias_map = {
            "character_roster": "crew_roster",
            "character_list": "crew_roster",
            "roots_of_the_tale": "enter_show_modes_hub story",
            "series_of_dusks": "window_to_other_worlds",
            "pre_storm_protocol": "wanderings",
            "hadal_zone": "reveries_in_the_rain",
            "isle_of_echoes": "reveries_in_the_rain",
        }
        corpus_parts: list[str] = []
        for nid, node in graph.nodes.items():
            nid_low = nid.lower()
            corpus_parts.append(nid_low)
            corpus_parts.append((node.display_name or "").lower())
            for key, mapped in alias_map.items():
                if key in nid_low:
                    corpus_parts.append(mapped)
        corpus = " ".join(corpus_parts)

        for spec in self.target_specs:
            tid = spec["id"].lower()
            label = spec["label"]
            tokens = [t for t in tid.replace("_", " ").split() if len(t) >= 3]
            matched = (tid in corpus) or (label.lower() in corpus) or (
                bool(tokens) and all(tok in corpus for tok in tokens)
            )
            if matched:
                report.visited_targets.append(label)
            else:
                report.missing_targets.append(label)

        if safety_guard is not None:
            for nid, node in sorted(graph.nodes.items()):
                if _screen_has_unexplored_allowed(node, safety_guard, allow_caution, root_whitelist):
                    report.frontier_screens.append(nid)
        return report

    def to_dict(self, report: CoverageReport) -> dict[str, Any]:
        return {
            "coverage_pct": report.coverage_pct,
            "visited_count": len(report.visited_targets),
            "total_targets": report.total_targets,
            "visited": report.visited_targets,
            "missing": report.missing_targets,
            "frontier_screens": report.frontier_screens,
        }

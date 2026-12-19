"""Directed UI Knowledge Graph with perceptual hashing, scroll offsets & event isolation."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def compute_dhash(frame: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (hex string) from a BGR/RGB/grayscale image."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot compute dHash of an empty frame.")
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming distance between two hex dHash strings."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        return 64
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


@dataclass
class Hotspot:
    """An interactive UI region discovered on a screen (possibly after scrolling)."""

    hotspot_id: str
    box_norm: list[float]  # [x1, y1, x2, y2] in 0..1
    label: str = ""
    ocr_text: str = ""
    semantic_role: str = "unknown"  # nav, back, close, confirm, farm, gacha, shop, ...
    risk_level: str = "caution"  # safe | caution | forbidden
    source: str = "local_probe"  # local_probe | vlm | manual
    scroll_offset: list[float] = field(default_factory=lambda: [0.0, 0.0])  # [dx, dy] normalized
    explored: bool = False
    target_screen_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def center_norm(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box_norm
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def to_pixel_box(self, width: int, height: int) -> list[int]:
        x1, y1, x2, y2 = self.box_norm
        return [
            max(0, min(width, int(round(x1 * width)))),
            max(0, min(height, int(round(y1 * height)))),
            max(0, min(width, int(round(x2 * width)))),
            max(0, min(height, int(round(y2 * height)))),
        ]


@dataclass
class ScreenNode:
    """A unique UI screen/state with visual signature, keywords, and scrollability."""

    screen_id: str
    screen_type: str = "unknown"  # lobby, stage_select, combat, event_map, wilderness, puzzle, popup, ...
    display_name: str = ""
    scope: str = "core_ui"  # core_ui | event:<event_id>
    dhash: str = ""
    keywords: list[str] = field(default_factory=list)
    scrollable_directions: list[str] = field(default_factory=list)  # up, down, left, right
    mode_type: str = "unknown"  # auto_farm | semi_auto | manual_or_guided | forbidden | unknown
    input_cost: dict[str, Any] = field(default_factory=dict)
    output_rewards: list[str] = field(default_factory=list)
    hotspots: dict[str, Hotspot] = field(default_factory=dict)
    visit_count: int = 0
    last_seen_ts: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hotspots"] = {hid: asdict(h) for hid, h in self.hotspots.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScreenNode:
        raw_hotspots = data.get("hotspots", {})
        hotspots = {hid: Hotspot(**hdata) for hid, hdata in raw_hotspots.items()}
        payload = dict(data)
        payload["hotspots"] = hotspots
        return cls(**payload)


@dataclass
class GraphEdge:
    """Directed transition between two UI screens."""

    source_id: str
    target_id: str
    action_type: str = "click"  # click | swipe | key
    hotspot_id: str = ""
    scroll_offset: list[float] = field(default_factory=lambda: [0.0, 0.0])
    success_count: int = 1
    fail_count: int = 0
    last_seen_ts: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        total = self.success_count + self.fail_count
        return (self.success_count / total) if total > 0 else 0.0


class UIGraph:
    """Persistent directed graph of screens, interactive hotspots, and transitions."""

    def __init__(self, graph_scope: str = "core_ui", resolution: str = "1280x720") -> None:
        self.graph_scope = graph_scope
        self.resolution = resolution
        self.nodes: dict[str, ScreenNode] = {}
        self.edges: list[GraphEdge] = []

    def upsert_node(self, node: ScreenNode) -> ScreenNode:
        existing = self.nodes.get(node.screen_id)
        if existing is None:
            self.nodes[node.screen_id] = node
            return node

        # Merge keywords, scroll directions, and hotspots without losing learned facts.
        existing.visit_count += max(1, node.visit_count)
        existing.last_seen_ts = time.time()
        if node.screen_type != "unknown" and existing.screen_type == "unknown":
            existing.screen_type = node.screen_type
        if node.display_name and not existing.display_name:
            existing.display_name = node.display_name
        if node.dhash and not existing.dhash:
            existing.dhash = node.dhash
        if node.mode_type != "unknown" and existing.mode_type == "unknown":
            existing.mode_type = node.mode_type

        existing_kw = {k.lower() for k in existing.keywords}
        for kw in node.keywords:
            if kw and kw.lower() not in existing_kw:
                existing.keywords.append(kw)
                existing_kw.add(kw.lower())

        for direction in node.scrollable_directions:
            if direction not in existing.scrollable_directions:
                existing.scrollable_directions.append(direction)

        for hid, hotspot in node.hotspots.items():
            if hid not in existing.hotspots:
                # Cap total hotspots per node (always accept semantic VLM/manual entries).
                if len(existing.hotspots) >= 50 and hotspot.source not in ("vlm", "manual"):
                    continue
                existing.hotspots[hid] = hotspot
            else:
                cur = existing.hotspots[hid]
                if not cur.label and hotspot.label:
                    cur.label = hotspot.label
                if hotspot.target_screen_id:
                    cur.target_screen_id = hotspot.target_screen_id
                cur.explored = cur.explored or hotspot.explored
        return existing

    def record_edge(
        self,
        source_id: str,
        target_id: str,
        action_type: str = "click",
        hotspot_id: str = "",
        scroll_offset: list[float] | None = None,
        success: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> GraphEdge:
        offset = list(scroll_offset) if scroll_offset is not None else [0.0, 0.0]
        for edge in self.edges:
            if (
                edge.source_id == source_id
                and edge.target_id == target_id
                and edge.action_type == action_type
                and edge.hotspot_id == hotspot_id
            ):
                if success:
                    edge.success_count += 1
                else:
                    edge.fail_count += 1
                edge.last_seen_ts = time.time()
                return edge

        edge = GraphEdge(
            source_id=source_id,
            target_id=target_id,
            action_type=action_type,
            hotspot_id=hotspot_id,
            scroll_offset=offset,
            success_count=1 if success else 0,
            fail_count=0 if success else 1,
            metadata=dict(metadata) if metadata else {},
        )
        self.edges.append(edge)
        if source_id in self.nodes and hotspot_id in self.nodes[source_id].hotspots:
            hs = self.nodes[source_id].hotspots[hotspot_id]
            hs.explored = True
            if success and target_id != source_id:
                hs.target_screen_id = target_id
        return edge

    def match_screen(
        self,
        frame_dhash: str,
        keywords: list[str] | None = None,
        max_hamming: int = 8,
        min_keyword_overlap: float = 0.5,
    ) -> tuple[ScreenNode | None, int]:
        """Fast local match by perceptual hash distance + optional OCR keyword tie-breaker."""
        best_node: ScreenNode | None = None
        best_dist = max_hamming + 1
        query_kw = {k.strip().lower() for k in (keywords or []) if k.strip()}

        for node in self.nodes.values():
            if not node.dhash:
                continue
            dist = hamming_distance(frame_dhash, node.dhash)
            if dist <= max_hamming and dist < best_dist:
                best_node = node
                best_dist = dist

        if best_node is not None:
            return best_node, best_dist

        # Fallback: keyword Jaccard overlap when stylized animations slightly shift dHash.
        if query_kw:
            best_overlap = 0.0
            for node in self.nodes.values():
                node_kw = {k.strip().lower() for k in node.keywords if k.strip()}
                if not node_kw:
                    continue
                inter = len(query_kw & node_kw)
                union = len(query_kw | node_kw)
                overlap = inter / union if union else 0.0
                if overlap >= min_keyword_overlap and overlap > best_overlap:
                    best_node = node
                    best_overlap = overlap
            if best_node is not None:
                return best_node, max_hamming

        return None, 64

    def find_shortest_path(self, start_id: str, target_id: str) -> list[GraphEdge]:
        """BFS shortest path of edges from start_id to target_id."""
        if start_id == target_id or start_id not in self.nodes or target_id not in self.nodes:
            return []

        adj: dict[str, list[GraphEdge]] = {}
        for edge in self.edges:
            if edge.success_count > 0:
                adj.setdefault(edge.source_id, []).append(edge)

        queue: deque[tuple[str, list[GraphEdge]]] = deque([(start_id, [])])
        visited = {start_id}
        while queue:
            current, path = queue.popleft()
            for edge in adj.get(current, []):
                if edge.target_id in visited:
                    continue
                new_path = path + [edge]
                if edge.target_id == target_id:
                    return new_path
                visited.add(edge.target_id)
                queue.append((edge.target_id, new_path))
        return []

    def summary(self) -> dict[str, Any]:
        explored_hotspots = sum(
            1 for n in self.nodes.values() for h in n.hotspots.values() if h.explored
        )
        total_hotspots = sum(len(n.hotspots) for n in self.nodes.values())
        return {
            "scope": self.graph_scope,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "hotspot_count": total_hotspots,
            "explored_hotspots": explored_hotspots,
            "scrollable_nodes": sum(1 for n in self.nodes.values() if n.scrollable_directions),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "graph_scope": self.graph_scope,
            "resolution": self.resolution,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "edges": [asdict(e) for e in self.edges],
        }

    def save(self, path: Path) -> None:
        """Atomically persist graph to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path, default_scope: str = "core_ui") -> UIGraph:
        path = Path(path)
        if not path.exists():
            return cls(graph_scope=default_scope)
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        graph = cls(
            graph_scope=str(raw.get("graph_scope", default_scope)),
            resolution=str(raw.get("resolution", "1280x720")),
        )
        for nid, ndata in raw.get("nodes", {}).items():
            graph.nodes[nid] = ScreenNode.from_dict(ndata)
        for edata in raw.get("edges", []):
            graph.edges.append(GraphEdge(**edata))
        return graph

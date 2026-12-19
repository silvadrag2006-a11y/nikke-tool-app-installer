"""Hybrid Analyzer: fast local CV/OCR matching + pluggable Vision LLM cold path."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .safety_guard import SafetyGuard
from .screen_prober import HotspotCandidate
from .ui_graph import Hotspot, ScreenNode, UIGraph, compute_dhash


class VisionLLMProvider(Protocol):
    """Pluggable interface for Vision LLM providers (Gemini, OpenAI, Ollama, mock)."""

    def analyze_screen(
        self,
        frame: np.ndarray,
        ocr_lines: list[str],
        candidates: list[HotspotCandidate],
    ) -> dict[str, Any]:
        """Return structured semantic JSON:
        {
            "screen_id": "optional_slug",
            "screen_type": "lobby|stage_select|combat|event_map|wilderness|puzzle|popup|gacha|shop|unknown",
            "display_name": "Human readable name",
            "mode_type": "auto_farm|semi_auto|manual_or_guided|forbidden|unknown",
            "scrollable_hints": ["right", "down"],
            "input_cost": {"cellular_activity": 25},
            "output_rewards": ["dust"],
            "hotspots": [
                {
                    "box_norm": [x1, y1, x2, y2],
                    "label": "Enter Show",
                    "semantic_role": "nav|back|close|farm|gacha|shop|...",
                    "risk_level": "safe|caution|forbidden"
                }
            ]
        }
        """


@dataclass
class AnalysisResult:
    node: ScreenNode
    matched_existing: bool
    used_vlm: bool
    match_distance: int = 64
    notes: list[str] = field(default_factory=list)


class HybridAnalyzer:
    """Identifies known screens locally and only calls a Vision LLM for unknown screens."""

    def __init__(
        self,
        graph: UIGraph,
        safety_guard: SafetyGuard,
        vlm_provider: VisionLLMProvider | None = None,
        graph_scope: str = "core_ui",
        max_hash_distance: int = 5,
        max_hotspots_per_node: int = 45,
    ) -> None:
        self.graph = graph
        self.safety_guard = safety_guard
        self.vlm_provider = vlm_provider
        self.graph_scope = graph_scope
        self.max_hash_distance = max_hash_distance
        self.max_hotspots_per_node = max_hotspots_per_node

    @staticmethod
    def _make_screen_id(dhash: str, screen_type: str, ocr_lines: list[str]) -> str:
        base = "_".join(
            tok.lower() for tok in (" ".join(ocr_lines[:2]).split()) if tok.isalnum()
        )[:24]
        short = hashlib.sha1(dhash.encode("utf-8")).hexdigest()[:8]
        prefix = screen_type if screen_type and screen_type != "unknown" else "screen"
        return f"{prefix}_{base}_{short}" if base else f"{prefix}_{short}"

    @staticmethod
    def _heuristic_screen_type(ocr_lines: list[str]) -> tuple[str, str]:
        joined = " ".join(ocr_lines).lower()
        if any(k in joined for k in ("summon", "unilog", "banner")):
            return "gacha", "forbidden"
        if any(k in joined for k in ("bank", "shop", "garment", "top-up")):
            return "shop", "forbidden"
        if any(k in joined for k in ("wilderness", "vigor")):
            return "wilderness", "semi_auto"
        if any(k in joined for k in ("pneuma analysis", "mintage aesthetics", "the poussiere")):
            return "stage_select", "auto_farm"
        if any(k in joined for k in ("replay", "cellular activity", "enter show")):
            return "stage_select", "auto_farm"
        if any(k in joined for k in ("incantation", "ultimate", "round ")):
            return "combat", "auto_farm"
        if any(k in joined for k in ("puzzle", "solve", "clue")):
            return "puzzle", "manual_or_guided"
        if any(k in joined for k in ("notice", "announcement", "tap to close")):
            return "popup", "semi_auto"
        if any(k in joined for k in ("crew", "warehouse", "tasks", "mail")):
            return "lobby", "semi_auto"
        return "unknown", "unknown"

    @staticmethod
    def _sanitize_box_norm(raw_box: Any) -> list[float] | None:
        """Validate and sanitize a VLM box_norm into [x1, y1, x2, y2] within [0.0, 1.0].

        Rejects inverted/degenerate/absurd boxes so bad LLM coordinates never pollute the graph.
        """
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            return None
        try:
            vals = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            return None

        # Only treat values > 1.0 as obvious decimal-drop mistakes if inside (1.0, 1000.0]
        # when paired with normalized values (e.g. 406.0 -> 0.406). Otherwise drop if unrecoverable.
        has_norm = any(0.0 < v <= 1.0 for v in vals)
        sanitized: list[float] = []
        for v in vals:
            if v < 0.0:
                return None
            if v > 1.0:
                if has_norm and v <= 999.0:
                    v = v / 1000.0
                else:
                    return None
            sanitized.append(round(max(0.0, min(1.0, v)), 4))

        x1, y1, x2, y2 = sanitized
        if x2 <= x1 or y2 <= y1:
            return None
        # Reject absurdly thin/tiny or near-fullscreen hallucinated boxes.
        bw, bh = x2 - x1, y2 - y1
        if bw < 0.015 or bh < 0.015:
            return None
        if bw * bh > 0.65:
            return None
        return [x1, y1, x2, y2]

    @staticmethod
    def _normalize_mode_type(screen_type: str, mode_type: str) -> str:
        """Ensure navigable lobby/popup screens are not misclassified as manual_or_guided."""
        st = (screen_type or "").strip().lower()
        mt = (mode_type or "").strip().lower()
        if st in ("gacha", "shop", "payment", "account_settings"):
            return "forbidden"
        if st == "puzzle":
            return "manual_or_guided"
        if st in ("lobby", "popup") and mt in ("", "unknown", "manual_or_guided"):
            return "semi_auto"
        return mt or "unknown"

    def _build_hotspot(
        self,
        idx: int,
        box_norm: list[float],
        label: str,
        ocr_text: str,
        semantic_role: str,
        analyzer_risk: str,
        source: str,
        screen_type: str,
        scroll_offset: list[float],
    ) -> Hotspot:
        assessment = self.safety_guard.assess(
            text=f"{label} {ocr_text}",
            semantic_role=semantic_role,
            screen_type=screen_type,
            box_norm=box_norm,
            analyzer_risk=analyzer_risk,
        )
        hid = f"hs_{idx:02d}_{int(round(box_norm[0]*100)):02d}_{int(round(box_norm[1]*100)):02d}"
        return Hotspot(
            hotspot_id=hid,
            box_norm=[round(float(v), 4) for v in box_norm],
            label=label or ocr_text or f"{source}_{idx}",
            ocr_text=ocr_text,
            semantic_role=semantic_role or "unknown",
            risk_level=assessment.level,
            source=source,
            scroll_offset=list(scroll_offset),
            metadata={"risk_reason": assessment.reason},
        )

    def analyze(
        self,
        frame: np.ndarray,
        candidates: list[HotspotCandidate],
        ocr_lines: list[str] | None = None,
        force_vlm: bool = False,
    ) -> AnalysisResult:
        """Analyze a frame using local fast path first, falling back to VLM if unknown."""
        ocr_lines = [line.strip() for line in (ocr_lines or []) if line.strip()]
        if not ocr_lines:
            ocr_lines = [c.ocr_text for c in candidates if c.ocr_text]

        dhash = compute_dhash(frame)
        if not force_vlm:
            matched, dist = self.graph.match_screen(
                dhash, keywords=ocr_lines, max_hamming=self.max_hash_distance
            )
            if matched is not None:
                matched.visit_count += 1
                # Prevent hotspot bloat on animated screens: on fast-path hits, only merge
                # OCR-labeled or genuinely scrolled candidates (never raw red_dot/contour noise).
                start_idx = len(matched.hotspots)
                if start_idx < self.max_hotspots_per_node:
                    for offset_i, cand in enumerate(candidates):
                        if cand.source in ("red_dot", "contour") and cand.scroll_offset == [0.0, 0.0]:
                            continue
                        already_known = any(
                            abs(h.box_norm[0] - cand.box_norm[0]) < 0.05
                            and abs(h.box_norm[1] - cand.box_norm[1]) < 0.05
                            and h.scroll_offset == cand.scroll_offset
                            for h in matched.hotspots.values()
                        )
                        if not already_known and len(matched.hotspots) < self.max_hotspots_per_node:
                            hs = self._build_hotspot(
                                idx=start_idx + offset_i,
                                box_norm=cand.box_norm,
                                label=cand.ocr_text,
                                ocr_text=cand.ocr_text,
                                semantic_role="unknown",
                                analyzer_risk="",
                                source=cand.source,
                                screen_type=matched.screen_type,
                                scroll_offset=cand.scroll_offset,
                            )
                            matched.hotspots[hs.hotspot_id] = hs
                return AnalysisResult(
                    node=matched,
                    matched_existing=True,
                    used_vlm=False,
                    match_distance=dist,
                    notes=["local_fast_path_hit"],
                )

        # Cold path: unknown screen -> VLM if configured, else local heuristic.
        vlm_data: dict[str, Any] = {}
        used_vlm = False
        notes: list[str] = []
        if self.vlm_provider is not None:
            try:
                vlm_data = self.vlm_provider.analyze_screen(frame, ocr_lines, candidates) or {}
                used_vlm = True
                notes.append("vlm_analyzed")
            except Exception as exc:  # pragma: no cover - defensive fallback
                notes.append(f"vlm_error_fallback:{exc}")
        else:
            notes.append("offline_heuristic_fallback")

        heur_type, heur_mode = self._heuristic_screen_type(ocr_lines)
        screen_type = str(vlm_data.get("screen_type") or heur_type)
        raw_mode_type = str(vlm_data.get("mode_type") or heur_mode)
        mode_type = self._normalize_mode_type(screen_type, raw_mode_type)
        screen_id = str(vlm_data.get("screen_id") or self._make_screen_id(dhash, screen_type, ocr_lines))
        display_name = str(vlm_data.get("display_name") or screen_id)

        hotspots: dict[str, Hotspot] = {}
        seen_vlm_labels: set[str] = set()
        raw_vlm_hs = vlm_data.get("hotspots") or []
        for idx, item in enumerate(raw_vlm_hs):
            box = self._sanitize_box_norm(item.get("box_norm"))
            if box is None:
                notes.append(f"dropped_invalid_vlm_box:{item.get('label', idx)}")
                continue
            label_clean = str(item.get("label", "")).strip()
            label_key = label_clean.lower()
            if label_key and label_key in seen_vlm_labels:
                notes.append(f"dropped_dup_vlm_label:{label_clean}")
                continue
            if label_key:
                seen_vlm_labels.add(label_key)
            hs = self._build_hotspot(
                idx=idx,
                box_norm=box,
                label=label_clean,
                ocr_text="",
                semantic_role=str(item.get("semantic_role", "unknown")),
                analyzer_risk=str(item.get("risk_level", "")),
                source="vlm",
                screen_type=screen_type,
                scroll_offset=list(item.get("scroll_offset", [0.0, 0.0])),
            )
            hotspots[hs.hotspot_id] = hs

        # Also include local probed candidates that the VLM did not emit (bounded).
        base_idx = len(hotspots)
        for offset_i, cand in enumerate(candidates):
            if len(hotspots) >= self.max_hotspots_per_node:
                break
            hs = self._build_hotspot(
                idx=base_idx + offset_i,
                box_norm=cand.box_norm,
                label=cand.ocr_text,
                ocr_text=cand.ocr_text,
                semantic_role="unknown",
                analyzer_risk="",
                source=cand.source,
                screen_type=screen_type,
                scroll_offset=cand.scroll_offset,
            )
            if hs.hotspot_id not in hotspots:
                hotspots[hs.hotspot_id] = hs

        node = ScreenNode(
            screen_id=screen_id,
            screen_type=screen_type,
            display_name=display_name,
            scope=self.graph_scope,
            dhash=dhash,
            keywords=ocr_lines[:20],
            scrollable_directions=list(vlm_data.get("scrollable_hints", [])),
            mode_type=mode_type,
            input_cost=dict(vlm_data.get("input_cost", {})),
            output_rewards=list(vlm_data.get("output_rewards", [])),
            hotspots=hotspots,
            visit_count=1,
        )
        stored = self.graph.upsert_node(node)
        return AnalysisResult(
            node=stored,
            matched_existing=False,
            used_vlm=used_vlm,
            match_distance=64,
            notes=notes,
        )

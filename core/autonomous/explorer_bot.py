"""Safe dummy explorer bot that maps UI screens, scroll regions, and transitions."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .hybrid_analyzer import HybridAnalyzer
from .safety_guard import SafetyGuard
from .screen_prober import ScreenProber, _iou
from .ui_graph import Hotspot, ScreenNode, UIGraph

SKIP_SCROLL_PROBE_TYPES = frozenset(
    {
        "popup",
        "notice_popup",
        "title_screen",
        "cutscene",
        "cutscene_skip",
        "puzzle",
        "gacha",
        "shop",
        "combat",
    }
)


def load_whitelist_boxes(annotated_zones_path) -> dict[str, list[list[float]]]:
    """Load strict exploration root boxes per screen_id from annotated_zones.json.

    On screens listed here, ExplorerBot ONLY clicks hotspots whose center falls inside
    one of the whitelisted `safe` focus boxes (e.g. Enter Show / Crew on main_lobby).
    """
    import json
    from pathlib import Path

    p = Path(annotated_zones_path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    out: dict[str, list[list[float]]] = {}
    for sid, sdata in raw.get("screens", {}).items():
        if sid != "main_lobby":
            continue
        boxes: list[list[float]] = []
        for item in (sdata.get("focus_hotspots") or {}).values():
            if str(item.get("risk_level", "")).lower() != "safe":
                continue
            box = item.get("box_norm")
            if isinstance(box, list) and len(box) == 4:
                boxes.append([float(v) for v in box])
        if boxes:
            out[sid] = boxes
    return out


@dataclass
class ExplorerConfig:
    max_steps: int = 12
    dry_run: bool = True
    allow_caution: bool = False
    probe_scroll: bool = True
    scroll_directions: tuple[str, ...] = ("right", "down")
    settle_sec: float = 0.4


@dataclass
class ExplorerStepReport:
    step_index: int
    source_screen_id: str
    action: str  # analyze_only | dry_run_click | click | swipe_probe | skip_forbidden | idle
    hotspot_id: str = ""
    target_screen_id: str = ""
    used_vlm: bool = False
    scroll_moved: bool = False
    note: str = ""
    extra: dict = field(default_factory=dict)


class ExplorerBot:
    """Autonomous explorer tying Capture + Prober + SafetyGuard + HybridAnalyzer + UIGraph."""

    def __init__(
        self,
        graph: UIGraph,
        safety_guard: SafetyGuard,
        prober: ScreenProber,
        analyzer: HybridAnalyzer,
        capture_fn: Callable[[], np.ndarray],
        click_fn: Callable[[float, float], None] | None = None,
        swipe_fn: Callable[[list[float], list[float]], None] | None = None,
        ocr_fn: Callable[[np.ndarray], list[dict]] | None = None,
        config: ExplorerConfig | None = None,
        root_whitelist: dict[str, list[list[float]]] | None = None,
        policy_nn=None,
    ) -> None:
        self.graph = graph
        self.safety_guard = safety_guard
        self.prober = prober
        self.analyzer = analyzer
        self.capture_fn = capture_fn
        self.click_fn = click_fn
        self.swipe_fn = swipe_fn
        self.ocr_fn = ocr_fn
        self.config = config or ExplorerConfig()
        self.root_whitelist = dict(root_whitelist or {})
        self.policy_nn = policy_nn
        self._session_clicked_labels: set[str] = set()

    @staticmethod
    def _center_in_any_box(box_norm: list[float], allowed_boxes: list[list[float]]) -> bool:
        cx = (box_norm[0] + box_norm[2]) / 2.0
        cy = (box_norm[1] + box_norm[3]) / 2.0
        return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in allowed_boxes)

    def _next_safe_hotspot(self, node: ScreenNode) -> Hotspot | None:
        # Prioritize semantic VLM-labeled hotspots over generic OCR / red_dot / contour regions.
        priority_rank = {"vlm": 0, "manual": 0, "ocr": 1, "red_dot": 2, "contour": 3}
        forbidden_boxes = [h.box_norm for h in node.hotspots.values() if h.risk_level == "forbidden"]
        is_popup = node.screen_type.strip().lower() in ("popup", "notice_popup")
        whitelist = self.root_whitelist.get(node.screen_id)

        candidates: list[Hotspot] = []
        for hs in node.hotspots.values():
            if hs.explored:
                continue
            # Enforce strict root whitelist on annotated starting screens (e.g. main_lobby).
            if whitelist and not self._center_in_any_box(hs.box_norm, whitelist):
                continue
            # Never click unlabeled contour/red_dot hotspots on popups (prevents Confirm bypass).
            if is_popup and hs.source in ("contour", "red_dot"):
                continue
            # Never click any hotspot overlapping a forbidden hotspot on the same screen.
            if hs.source in ("contour", "red_dot", "ocr") and any(
                _iou(hs.box_norm, fb) > 0.25 for fb in forbidden_boxes
            ):
                continue
            check = self.safety_guard.assess(
                text=f"{hs.label} {hs.ocr_text}",
                semantic_role=hs.semantic_role,
                screen_type=node.screen_type,
                box_norm=hs.box_norm,
                analyzer_risk=hs.risk_level,
                allow_caution=self.config.allow_caution,
            )
            if check.allowed_for_explore:
                candidates.append(hs)
        if not candidates:
            return None

        def _novelty_rank(h: Hotspot) -> int:
            lbl = (h.label or h.ocr_text or "").strip().lower()
            return 1 if (lbl and lbl in self._session_clicked_labels) else 0

        if self.policy_nn is not None and len(candidates) > 1:
            from .action_policy_nn import extract_hotspot_features

            def _nn_key(h: Hotspot) -> tuple[int, int, float, str]:
                in_wl = bool(whitelist and self._center_in_any_box(h.box_norm, whitelist))
                feats = extract_hotspot_features(h, node, in_whitelist=in_wl)
                score = self.policy_nn.predict(feats)
                return (_novelty_rank(h), priority_rank.get(h.source, 9), -score, h.hotspot_id)

            candidates.sort(key=_nn_key)
        else:
            candidates.sort(key=lambda h: (_novelty_rank(h), priority_rank.get(h.source, 9), h.hotspot_id))
        return candidates[0]

    def step(self, step_index: int = 0) -> ExplorerStepReport:
        """Execute a single observe -> analyze -> (probe/act) -> record cycle."""
        frame = self.capture_fn()
        ocr_items = self.ocr_fn(frame) if self.ocr_fn is not None else []
        ocr_lines = [str(it.get("text", "")).strip() for it in ocr_items if it.get("text")]
        candidates = self.prober.detect_hotspots(frame, ocr_items=ocr_items)
        analysis = self.analyzer.analyze(frame, candidates, ocr_lines=ocr_lines)
        node = analysis.node

        if self.safety_guard.is_screen_forbidden(node.screen_type):
            return ExplorerStepReport(
                step_index=step_index,
                source_screen_id=node.screen_id,
                action="skip_forbidden",
                used_vlm=analysis.used_vlm,
                note=f"screen_type '{node.screen_type}' blocked by SafetyGuard",
            )

        # Optional swipe/scroll probing on unprobed scrollable-capable screens.
        if (
            self.config.probe_scroll
            and not self.config.dry_run
            and self.swipe_fn is not None
            and node.screen_type.strip().lower() not in SKIP_SCROLL_PROBE_TYPES
            and not node.metadata.get("scroll_probed", False)
        ):
            moved_dirs: list[str] = []
            for direction in self.config.scroll_directions:
                probe_res = self.prober.probe_scroll(
                    direction=direction,
                    before_frame=frame,
                    capture_fn=self.capture_fn,
                    swipe_fn=self.swipe_fn,
                    settle_sec=self.config.settle_sec,
                )
                if probe_res.moved and probe_res.after_frame is not None:
                    moved_dirs.append(direction)
                    after_ocr = self.ocr_fn(probe_res.after_frame) if self.ocr_fn else []
                    extra_cands = self.prober.detect_hotspots(
                        probe_res.after_frame,
                        ocr_items=after_ocr,
                        scroll_offset=probe_res.scroll_delta,
                    )
                    self.analyzer.analyze(
                        probe_res.after_frame,
                        extra_cands,
                        ocr_lines=[str(it.get("text", "")).strip() for it in after_ocr if it.get("text")],
                    )
                    if direction not in node.scrollable_directions:
                        node.scrollable_directions.append(direction)
            node.metadata["scroll_probed"] = True
            if moved_dirs:
                return ExplorerStepReport(
                    step_index=step_index,
                    source_screen_id=node.screen_id,
                    action="swipe_probe",
                    used_vlm=analysis.used_vlm,
                    scroll_moved=True,
                    note=f"discovered scrollable directions: {', '.join(moved_dirs)}",
                )

        hotspot = self._next_safe_hotspot(node)
        if hotspot is None:
            return ExplorerStepReport(
                step_index=step_index,
                source_screen_id=node.screen_id,
                action="idle",
                used_vlm=analysis.used_vlm,
                note="no unexplored safe hotspots remaining on this screen",
            )

        if self.config.dry_run or self.click_fn is None:
            return ExplorerStepReport(
                step_index=step_index,
                source_screen_id=node.screen_id,
                action="dry_run_click",
                hotspot_id=hotspot.hotspot_id,
                used_vlm=analysis.used_vlm,
                note=f"would click '{hotspot.label}' at {hotspot.center_norm()}",
            )

        cx, cy = hotspot.center_norm()
        lbl_key = (hotspot.label or hotspot.ocr_text or "").strip().lower()
        if lbl_key:
            self._session_clicked_labels.add(lbl_key)
        self.click_fn(cx, cy)
        if self.config.settle_sec > 0:
            time.sleep(self.config.settle_sec)

        next_frame = self.capture_fn()
        next_ocr = self.ocr_fn(next_frame) if self.ocr_fn is not None else []
        next_cands = self.prober.detect_hotspots(next_frame, ocr_items=next_ocr)
        next_analysis = self.analyzer.analyze(
            next_frame,
            next_cands,
            ocr_lines=[str(it.get("text", "")).strip() for it in next_ocr if it.get("text")],
        )
        self.graph.record_edge(
            source_id=node.screen_id,
            target_id=next_analysis.node.screen_id,
            action_type="click",
            hotspot_id=hotspot.hotspot_id,
            scroll_offset=hotspot.scroll_offset,
            success=True,
        )
        return ExplorerStepReport(
            step_index=step_index,
            source_screen_id=node.screen_id,
            action="click",
            hotspot_id=hotspot.hotspot_id,
            target_screen_id=next_analysis.node.screen_id,
            used_vlm=analysis.used_vlm or next_analysis.used_vlm,
            note=f"clicked '{hotspot.label}' -> '{next_analysis.node.screen_id}'",
        )

    def run(self) -> list[ExplorerStepReport]:
        reports: list[ExplorerStepReport] = []
        for idx in range(self.config.max_steps):
            rep = self.step(step_index=idx)
            reports.append(rep)
            if rep.action in ("dry_run_click", "idle", "skip_forbidden"):
                break
        return reports

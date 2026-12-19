"""Unit tests for Reverse: 1999 autonomous exploration & UI graph foundation (R1999-P1)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.autonomous import (
    ExplorerBot,
    ExplorerConfig,
    Hotspot,
    HybridAnalyzer,
    SafetyGuard,
    ScreenNode,
    ScreenProber,
    UIGraph,
    compute_dhash,
)
from core.game_manager import GameManager


class _FakeVLM:
    def __init__(self) -> None:
        self.calls = 0

    def analyze_screen(self, frame, ocr_lines, candidates):
        self.calls += 1
        return {
            "screen_id": "lobby_suitcase",
            "screen_type": "lobby",
            "display_name": "Suitcase Lobby",
            "mode_type": "semi_auto",
            "scrollable_hints": ["right"],
            "hotspots": [
                {
                    "box_norm": [0.70, 0.20, 0.90, 0.32],
                    "label": "Enter Show",
                    "semantic_role": "nav",
                    "risk_level": "safe",
                },
                {
                    "box_norm": [0.10, 0.70, 0.25, 0.82],
                    "label": "Summon",
                    "semantic_role": "gacha",
                    "risk_level": "safe",  # Intentionally unsafe VLM hint; SafetyGuard must veto!
                },
            ],
        }


def _make_frame(seed_color: tuple[int, int, int]) -> np.ndarray:
    img = np.full((360, 640, 3), seed_color, dtype=np.uint8)
    # Add distinct blocks so dHash differs meaningfully between screens.
    cv2.rectangle(img, (40, 40), (200, 120), (255, 255, 255), -1)
    cv2.rectangle(img, (420, 220), (580, 310), (30, 200, 30), -1)
    return img


def test_reverse_1999_profile_registered_in_game_manager():
    root = Path(__file__).resolve().parent.parent
    gm = GameManager(root)
    cfg = gm.load_game("reverse_1999")
    assert cfg.backend == "pc_wgc"
    assert cfg.target_width == 1280
    assert cfg.target_height == 720
    assert (cfg.game_dir / "safety_policy.json").exists()
    assert (cfg.game_dir / "graph" / "core_ui.json").exists()
    assert (cfg.game_dir / "knowledge" / "economy_seed.json").exists()


def test_safety_guard_blocks_forbidden_keywords_and_screens():
    root = Path(__file__).resolve().parent.parent
    guard = SafetyGuard.from_file(root / "games" / "reverse_1999" / "safety_policy.json")

    assert guard.assess(text="Summon x10").level == "forbidden"
    assert not guard.assess(text="Clear Drop Exchange").allowed_for_explore
    assert guard.assess(text="Tasks", screen_type="gacha").level == "forbidden"
    assert guard.assess(text="Back", screen_type="lobby").allowed_for_explore
    assert not guard.assess(text="Confirm", screen_type="lobby", allow_caution=False).allowed_for_explore
    assert guard.assess(text="Confirm", screen_type="lobby", allow_caution=True).allowed_for_explore
    # Clear Drop stamina jar on activity_refill MUST be forbidden (even without text!)
    assert guard.assess(
        text="", screen_type="activity_refill", box_norm=[0.18, 0.40, 0.30, 0.55]
    ).level == "forbidden"
    # Same region on other screens (e.g. story carousel) is NOT falsely blocked.
    assert guard.assess(
        text="Story", screen_type="event_map", box_norm=[0.18, 0.40, 0.30, 0.55]
    ).level == "safe"


def test_ui_graph_roundtrip_and_bfs_shortest_path(tmp_path: Path):
    g = UIGraph(graph_scope="core_ui")
    for sid in ("home", "stage_select", "pneuma"):
        g.upsert_node(
            ScreenNode(
                screen_id=sid,
                screen_type="lobby" if sid == "home" else "stage_select",
                dhash=f"{hash(sid) & ((1 << 64) - 1):016x}",
                hotspots={
                    "btn_next": Hotspot(hotspot_id="btn_next", box_norm=[0.7, 0.2, 0.9, 0.3], risk_level="safe")
                },
            )
        )
    g.record_edge("home", "stage_select", hotspot_id="btn_next")
    g.record_edge("stage_select", "pneuma", hotspot_id="btn_next")

    out = tmp_path / "core_ui.json"
    g.save(out)
    loaded = UIGraph.load(out)
    path = loaded.find_shortest_path("home", "pneuma")
    assert [e.target_id for e in path] == ["stage_select", "pneuma"]
    assert loaded.nodes["home"].hotspots["btn_next"].explored is True


def test_hybrid_analyzer_uses_vlm_once_and_safety_guard_vetoes():
    root = Path(__file__).resolve().parent.parent
    guard = SafetyGuard.from_file(root / "games" / "reverse_1999" / "safety_policy.json")
    graph = UIGraph()
    vlm = _FakeVLM()
    analyzer = HybridAnalyzer(graph=graph, safety_guard=guard, vlm_provider=vlm)

    frame = _make_frame((40, 40, 60))
    res1 = analyzer.analyze(frame, candidates=[], ocr_lines=["Enter Show", "Summon"])
    assert res1.used_vlm is True
    assert vlm.calls == 1
    assert res1.node.screen_id == "lobby_suitcase"
    # Even though VLM said Summon was safe, SafetyGuard must override to forbidden!
    summon_hs = next(h for h in res1.node.hotspots.values() if "summon" in h.label.lower())
    assert summon_hs.risk_level == "forbidden"

    # Second analysis of same frame hits local fast path (0 VLM calls).
    res2 = analyzer.analyze(frame, candidates=[], ocr_lines=["Enter Show", "Summon"])
    assert res2.matched_existing is True
    assert res2.used_vlm is False
    assert vlm.calls == 1


def test_box_sanitizer_and_lobby_mode_normalization():
    assert HybridAnalyzer._sanitize_box_norm([0.738, 406.0, 0.916, 0.522]) == [0.738, 0.406, 0.916, 0.522]
    assert HybridAnalyzer._sanitize_box_norm([0.5, 0.5, 0.2, 0.8]) is None  # inverted x
    assert HybridAnalyzer._sanitize_box_norm([0.0, 0.0, 0.99, 0.99]) is None  # near-fullscreen
    assert HybridAnalyzer._sanitize_box_norm([-0.1, 0.2, 0.3, 0.4]) is None  # negative
    assert HybridAnalyzer._normalize_mode_type("lobby", "manual_or_guided") == "semi_auto"
    assert HybridAnalyzer._normalize_mode_type("gacha", "semi_auto") == "forbidden"
    assert HybridAnalyzer._normalize_mode_type("puzzle", "semi_auto") == "manual_or_guided"


def test_explorer_blocks_unlabeled_contour_on_popup_and_forbidden_overlap():
    root = Path(__file__).resolve().parent.parent
    guard = SafetyGuard.from_file(root / "games" / "reverse_1999" / "safety_policy.json")
    graph = UIGraph()
    bot = ExplorerBot(
        graph=graph,
        safety_guard=guard,
        prober=ScreenProber(),
        analyzer=HybridAnalyzer(graph=graph, safety_guard=guard),
        capture_fn=lambda: _make_frame((10, 10, 10)),
        config=ExplorerConfig(allow_caution=True),
    )

    popup = ScreenNode(
        screen_id="notice_popup",
        screen_type="notice_popup",
        hotspots={
            "vlm_confirm": Hotspot("vlm_confirm", [0.58, 0.54, 0.68, 0.62], label="Confirm", risk_level="forbidden", source="vlm"),
            "contour_2": Hotspot("contour_2", [0.58, 0.54, 0.68, 0.62], label="contour_2", risk_level="safe", source="contour"),
        },
    )
    assert bot._next_safe_hotspot(popup) is None

    lobby = ScreenNode(
        screen_id="main_lobby",
        screen_type="lobby",
        hotspots={
            "vlm_summon": Hotspot("vlm_summon", [0.72, 0.70, 0.92, 0.80], label="Summon", risk_level="forbidden", source="vlm"),
            "contour_dup": Hotspot("contour_dup", [0.73, 0.71, 0.91, 0.79], label="contour_dup", risk_level="safe", source="contour"),
            "vlm_crew": Hotspot("vlm_crew", [0.84, 0.56, 0.93, 0.67], label="Crew", risk_level="safe", source="vlm"),
        },
    )
    chosen = bot._next_safe_hotspot(lobby)
    assert chosen is not None and chosen.hotspot_id == "vlm_crew"


def test_explorer_enforces_strict_main_lobby_root_whitelist():
    from core.autonomous.explorer_bot import load_whitelist_boxes

    root = Path(__file__).resolve().parent.parent
    wl = load_whitelist_boxes(root / "games" / "reverse_1999" / "knowledge" / "annotated_zones.json")
    assert "main_lobby" in wl

    guard = SafetyGuard.from_file(root / "games" / "reverse_1999" / "safety_policy.json")
    graph = UIGraph()
    bot = ExplorerBot(
        graph=graph,
        safety_guard=guard,
        prober=ScreenProber(),
        analyzer=HybridAnalyzer(graph=graph, safety_guard=guard),
        capture_fn=lambda: _make_frame((10, 10, 10)),
        config=ExplorerConfig(allow_caution=True),
        root_whitelist=wl,
    )
    lobby = ScreenNode(
        screen_id="main_lobby",
        screen_type="lobby",
        hotspots={
            "vlm_wilderness": Hotspot("vlm_wilderness", [0.73, 0.56, 0.83, 0.67], label="Wilderness", risk_level="caution", source="vlm"),
            "vlm_friends": Hotspot("vlm_friends", [0.22, 0.66, 0.28, 0.72], label="Friends", risk_level="safe", source="vlm"),
            "vlm_enter": Hotspot("vlm_enter", [0.73, 0.44, 0.92, 0.55], label="Enter Show", risk_level="safe", source="vlm"),
        },
    )
    chosen = bot._next_safe_hotspot(lobby)
    assert chosen is not None and chosen.hotspot_id == "vlm_enter"


def test_hybrid_analyzer_prevents_hotspot_bloat_on_fast_path():
    from core.autonomous import HotspotCandidate

    root = Path(__file__).resolve().parent.parent
    guard = SafetyGuard.from_file(root / "games" / "reverse_1999" / "safety_policy.json")
    graph = UIGraph()
    analyzer = HybridAnalyzer(graph=graph, safety_guard=guard, max_hotspots_per_node=10)
    frame = _make_frame((60, 40, 80))

    res1 = analyzer.analyze(frame, candidates=[], ocr_lines=["Tasks"])
    assert res1.used_vlm is False
    before = len(res1.node.hotspots)

    # Revisiting same frame with animated red_dot/contour noise must NOT bloat node.hotspots.
    noise = [
        HotspotCandidate(box_norm=[0.1 + i * 0.05, 0.2, 0.14 + i * 0.05, 0.26], source="red_dot")
        for i in range(5)
    ]
    res2 = analyzer.analyze(frame, candidates=noise, ocr_lines=["Tasks"])
    assert res2.matched_existing is True
    assert len(res2.node.hotspots) == before


def test_screen_prober_scroll_and_explorer_records_edge():
    root = Path(__file__).resolve().parent.parent
    guard = SafetyGuard.from_file(root / "games" / "reverse_1999" / "safety_policy.json")
    graph = UIGraph()
    prober = ScreenProber(scroll_min_diff=0.03)
    analyzer = HybridAnalyzer(graph=graph, safety_guard=guard)

    frame_home = _make_frame((25, 30, 45))
    frame_scrolled = np.roll(frame_home, shift=120, axis=1)
    frame_stage = np.full((360, 640, 3), (90, 60, 30), dtype=np.uint8)
    cv2.rectangle(frame_stage, (100, 180), (500, 260), (240, 220, 180), -1)
    assert compute_dhash(frame_home) != compute_dhash(frame_stage)

    state = {"idx": 0}
    frames = [frame_home, frame_scrolled, frame_home, frame_stage]

    def capture_fn():
        img = frames[min(state["idx"], len(frames) - 1)]
        return img

    def swipe_fn(start, end):
        state["idx"] = 1

    probe_res = prober.probe_scroll("right", frame_home, capture_fn, swipe_fn, settle_sec=0.0)
    assert probe_res.moved is True

    state["idx"] = 0

    def click_fn(cx, cy):
        state["idx"] = 3

    bot = ExplorerBot(
        graph=graph,
        safety_guard=guard,
        prober=prober,
        analyzer=analyzer,
        capture_fn=capture_fn,
        click_fn=click_fn,
        ocr_fn=lambda img: (
            [{"box": [50, 50, 150, 90], "text": "Tasks", "confidence": 0.95}]
            if state["idx"] == 0
            else [{"box": [50, 50, 200, 90], "text": "Pneuma Analysis", "confidence": 0.95}]
        ),
        config=ExplorerConfig(max_steps=1, dry_run=False, probe_scroll=False, settle_sec=0.0),
    )
    reports = bot.run()
    assert len(reports) == 1
    assert reports[0].action == "click"
    assert len(graph.edges) == 1
    assert reports[0].target_screen_id != reports[0].source_screen_id

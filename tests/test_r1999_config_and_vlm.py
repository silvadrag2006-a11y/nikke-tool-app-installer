"""Unit tests for R1999-P2 Auto-Config Generator and VLM Provider helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.autonomous import (
    GeminiVisionProvider,
    Hotspot,
    ScreenNode,
    UIGraph,
    build_ui_analysis_prompt,
    encode_frame_jpeg_base64,
    generate_configs_from_graph,
    parse_json_object,
    resolve_gemini_model,
)


def test_generate_configs_exports_safe_rules_and_skips_forbidden_and_manual(tmp_path: Path):
    core = UIGraph(graph_scope="core_ui", resolution="1280x720")
    core.upsert_node(
        ScreenNode(
            screen_id="home_lobby",
            screen_type="lobby",
            mode_type="semi_auto",
            hotspots={
                "btn_tasks": Hotspot(
                    hotspot_id="btn_tasks",
                    box_norm=[0.1, 0.2, 0.2, 0.3],
                    label="Tasks",
                    ocr_text="Tasks",
                    semantic_role="nav",
                    risk_level="safe",
                ),
                "btn_summon": Hotspot(
                    hotspot_id="btn_summon",
                    box_norm=[0.5, 0.7, 0.7, 0.85],
                    label="Summon",
                    ocr_text="Summon",
                    semantic_role="gacha",
                    risk_level="forbidden",
                ),
                "btn_confirm": Hotspot(
                    hotspot_id="btn_confirm",
                    box_norm=[0.6, 0.5, 0.8, 0.6],
                    label="Confirm",
                    ocr_text="Confirm",
                    semantic_role="confirm",
                    risk_level="caution",
                ),
            },
        )
    )
    core.upsert_node(
        ScreenNode(
            screen_id="story_puzzle_01",
            screen_type="puzzle",
            mode_type="manual_or_guided",
            hotspots={
                "clue_a": Hotspot(
                    hotspot_id="clue_a",
                    box_norm=[0.3, 0.3, 0.5, 0.5],
                    label="Clue",
                    ocr_text="Clue",
                    risk_level="safe",
                )
            },
        )
    )
    core.upsert_node(
        ScreenNode(
            screen_id="gacha_screen",
            screen_type="gacha",
            mode_type="forbidden",
            hotspots={
                "pull_10": Hotspot(
                    hotspot_id="pull_10",
                    box_norm=[0.7, 0.8, 0.9, 0.9],
                    label="Summon x10",
                    risk_level="safe",
                )
            },
        )
    )

    event_g = UIGraph(graph_scope="event:patch_2_x", resolution="1280x720")
    event_g.upsert_node(
        ScreenNode(
            screen_id="event_stage_map",
            screen_type="event_map",
            scope="event:patch_2_x",
            mode_type="auto_farm",
            hotspots={
                "btn_replay": Hotspot(
                    hotspot_id="btn_replay",
                    box_norm=[0.75, 0.75, 0.95, 0.9],
                    label="Replay",
                    ocr_text="Replay",
                    semantic_role="replay",
                    risk_level="safe",
                )
            },
        )
    )

    summary = generate_configs_from_graph(core, tmp_path, event_graphs=[event_g])
    assert summary.screens_exported == 3  # home_lobby, story_puzzle_01 (passive), event_stage_map
    assert summary.rules_exported == 2  # btn_tasks + btn_replay only
    assert summary.skipped_forbidden == 2  # btn_summon + gacha_screen/pull_10
    assert summary.skipped_manual_screens == 1

    selectors = json.loads((tmp_path / "selectors_roi.json").read_text(encoding="utf-8"))
    flow = json.loads((tmp_path / "flow.json").read_text(encoding="utf-8"))

    assert "gacha_screen" not in selectors["screens"]
    assert "btn_summon" not in selectors["screens"]["home_lobby"]["rois"]
    assert selectors["screens"]["home_lobby"]["rois"]["btn_tasks"]["box"] == [128, 144, 256, 216]
    rule_ids = [r["rule_id"] for r in flow["rules"]]
    assert rule_ids == ["auto_event_stage_map_btn_replay", "auto_home_lobby_btn_tasks"]


def test_vlm_helpers_encode_prompt_and_parse_json():
    frame = np.full((1080, 1920, 3), (30, 50, 70), dtype=np.uint8)
    b64 = encode_frame_jpeg_base64(frame, max_width=640, jpeg_quality=70)
    assert isinstance(b64, str) and len(b64) > 50

    prompt = build_ui_analysis_prompt(["Tasks", "Summon"], [])
    assert "Reverse: 1999" in prompt
    assert "forbidden" in prompt

    parsed = parse_json_object('```json\n{"screen_id": "abc", "screen_type": "lobby"}\n```')
    assert parsed["screen_id"] == "abc"


def test_gemini_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("core.autonomous.vlm_providers.load_dotenv_if_present", lambda env_path=None: [])
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiVisionProvider()


def test_resolve_gemini_model_presets():
    assert resolve_gemini_model("hydrogen") == "gemini-4-hydrogen"
    assert resolve_gemini_model("neon") == "gemini-4-neon"
    assert resolve_gemini_model("argon") == "gemini-4-argon"
    assert resolve_gemini_model("carbon") == "gemini-4-carbon"
    assert resolve_gemini_model("3.8-flash") == "gemini-3.8-flash"
    assert resolve_gemini_model("3.6-flash") == "gemini-3.6-flash"
    assert resolve_gemini_model("") == "gemini-3.5-flash-lite"
    assert resolve_gemini_model("custom-model-id") == "custom-model-id"

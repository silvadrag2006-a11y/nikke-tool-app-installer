"""Autonomous self-discovering UI exploration, analysis, and config generation."""

from .ui_graph import GraphEdge, Hotspot, ScreenNode, UIGraph, compute_dhash, hamming_distance
from .safety_guard import RiskAssessment, SafetyGuard
from .screen_prober import HotspotCandidate, ScreenProber, ScrollProbeResult
from .hybrid_analyzer import AnalysisResult, HybridAnalyzer, VisionLLMProvider
from .explorer_bot import ExplorerBot, ExplorerConfig, ExplorerStepReport
from .config_generator import GeneratedConfigSummary, generate_configs_from_graph, merge_graphs
from .vlm_providers import (
    GEMINI_MODEL_PRESETS,
    GeminiVisionProvider,
    OllamaVisionProvider,
    build_ui_analysis_prompt,
    encode_frame_jpeg_base64,
    load_dotenv_if_present,
    parse_json_object,
    resolve_gemini_model,
)
from .economy_planner import ActivitySpec, DailyPlan, EconomyPlanner, PlanStep
from .team_advisor import CharacterEntry, TeamAdvisor, TeamComp, TeamRecommendation
from .auto_player import AutoPlayConfig, AutoPlayDecision, Reverse1999AutoPlayer, classify_screen_and_decide
from .card_battle_ai import BloodtitheState, CardBattleAI, IncantationCard, PlannedCardAction
from .skill_rotation import load_skill_knowledge, resolve_skill_spec, solve_bloodtithe_rotation
from .prydwen_sync import PrydwenKnowledgeStore, parse_prydwen_characters_page_data
from .transcript_cleaner import build_vocabulary, fix_transcript_text, prefilter_rows, process_csv_batch
from .video_dataset import analyze_local_video, analyze_youtube_url_with_gemini, train_policy_from_dataset
from .card_vision import detect_hand_cards, estimate_team_hp_ratio, is_auto_active, slot_center_xy
from .session_guard import SafeHotkeyRegistry, SessionGuard, SessionGuardConfig
from .action_policy_nn import ActionPolicyNN, extract_hotspot_features
from .frontier_tracker import CoverageReport, CoverageTracker, find_nearest_frontier
from .kornblume_db import KornblumeDB, sync_kornblume_db
from .upgrade_planner import (
    CharacterUpgradePlan,
    StageFarmStep,
    compute_upgrade_materials,
    optimize_stage_plan,
    plan_character_upgrade,
)

__all__ = [
    "GraphEdge",
    "Hotspot",
    "ScreenNode",
    "UIGraph",
    "compute_dhash",
    "hamming_distance",
    "RiskAssessment",
    "SafetyGuard",
    "HotspotCandidate",
    "ScreenProber",
    "ScrollProbeResult",
    "AnalysisResult",
    "HybridAnalyzer",
    "VisionLLMProvider",
    "ExplorerBot",
    "ExplorerConfig",
    "ExplorerStepReport",
    "GeneratedConfigSummary",
    "generate_configs_from_graph",
    "merge_graphs",
    "GEMINI_MODEL_PRESETS",
    "GeminiVisionProvider",
    "OllamaVisionProvider",
    "build_ui_analysis_prompt",
    "encode_frame_jpeg_base64",
    "load_dotenv_if_present",
    "parse_json_object",
    "resolve_gemini_model",
    "ActivitySpec",
    "DailyPlan",
    "EconomyPlanner",
    "PlanStep",
    "CharacterEntry",
    "TeamAdvisor",
    "TeamComp",
    "TeamRecommendation",
    "CardBattleAI",
    "IncantationCard",
    "PlannedCardAction",
    "SafeHotkeyRegistry",
    "SessionGuard",
    "SessionGuardConfig",
    "ActionPolicyNN",
    "extract_hotspot_features",
    "CoverageReport",
    "CoverageTracker",
    "find_nearest_frontier",
    "KornblumeDB",
    "sync_kornblume_db",
    "CharacterUpgradePlan",
    "StageFarmStep",
    "compute_upgrade_materials",
    "optimize_stage_plan",
    "plan_character_upgrade",
]

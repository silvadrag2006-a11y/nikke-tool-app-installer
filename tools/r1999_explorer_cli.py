"""CLI tool to inspect, explore, and auto-generate configs for Reverse: 1999."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.autonomous import (  # noqa: E402
    GEMINI_MODEL_PRESETS,
    CardBattleAI,
    EconomyPlanner,
    ExplorerBot,
    ExplorerConfig,
    GeminiVisionProvider,
    HybridAnalyzer,
    IncantationCard,
    OllamaVisionProvider,
    SafetyGuard,
    ScreenProber,
    TeamAdvisor,
    UIGraph,
    generate_configs_from_graph,
)


def _graph_path(game_dir: Path, scope: str) -> Path:
    if scope == "core_ui":
        return game_dir / "graph" / "core_ui.json"
    event_id = scope.split(":", 1)[1] if ":" in scope else scope
    return game_dir / "graph" / "events" / f"{event_id}.json"


def _build_provider(provider_name: str, model: str):
    if provider_name == "none":
        return None
    if provider_name == "gemini":
        return GeminiVisionProvider(model=model or "gemini-3.5-flash-lite")
    if provider_name == "ollama":
        return OllamaVisionProvider(model=model or "qwen2.5vl:7b")
    raise ValueError(f"Unsupported provider: {provider_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Reverse: 1999 Autonomous Explorer CLI")
    parser.add_argument("--game-id", default="reverse_1999", help="Game folder under games/")
    parser.add_argument("--scope", default="core_ui", help="Graph scope (core_ui or event:<id>)")
    parser.add_argument("--image", help="Analyze a local screenshot PNG instead of live capture")
    parser.add_argument("--provider", choices=("none", "gemini", "ollama"), default="none")
    parser.add_argument(
        "--model",
        default="",
        help="Optional model ID or preset alias (hydrogen, neon, argon, carbon, 3.8-flash, 3.6-flash, 3.5-flash-lite)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List built-in Gemini model preset aliases and exit",
    )
    parser.add_argument("--summary", action="store_true", help="Print UI graph summary and exit")
    parser.add_argument("--save", action="store_true", help="Persist updated graph back to disk")
    parser.add_argument(
        "--generate-config",
        action="store_true",
        help="Compile core_ui.json (+ any event graphs) into selectors_roi.json & flow.json",
    )
    parser.add_argument(
        "--include-events",
        action="store_true",
        help="Merge graph/events/*.json when generating configs",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Build a stamina-budgeted daily plan from knowledge/economy_seed.json",
    )
    parser.add_argument("--stamina", type=int, default=120, help="Current cellular activity")
    parser.add_argument(
        "--deficit",
        default="",
        help="Comma-separated resource deficits to prioritize (e.g. dust,sharpodonty)",
    )
    parser.add_argument(
        "--event-active",
        action="store_true",
        help="Include active event farm stage in daily plan",
    )
    parser.add_argument(
        "--recommend-team",
        action="store_true",
        help="Recommend teams from knowledge/roster_sample.json and meta_teams_seed.json",
    )
    parser.add_argument("--enemy-afflatus", default="", help="Enemy afflatus (star|mineral|beast|plant|spirit|intellect)")
    parser.add_argument("--content-tag", default="general", help="Content tag (story|resource|event|boss|raid|general)")
    parser.add_argument(
        "--demo-battle",
        action="store_true",
        help="Run a sample Reverse: 1999 Incantation card AI turn plan",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Capture the live Reverse: 1999 PC window via WGC (safe dry-run by default)",
    )
    parser.add_argument("--max-steps", type=int, default=1, help="Max explorer steps in --live mode")
    args = parser.parse_args()

    game_dir = ROOT / "games" / args.game_id
    if not game_dir.exists():
        print(f"Error: game directory not found: {game_dir}", file=sys.stderr)
        return 1

    gpath = _graph_path(game_dir, args.scope)
    graph = UIGraph.load(gpath, default_scope=args.scope)

    if args.list_models:
        print(json.dumps(GEMINI_MODEL_PRESETS, ensure_ascii=False, indent=2))
        return 0

    if args.summary:
        print(json.dumps(graph.summary(), ensure_ascii=False, indent=2))
        return 0

    if args.generate_config:
        core_graph = UIGraph.load(_graph_path(game_dir, "core_ui"), default_scope="core_ui")
        event_graphs = []
        if args.include_events:
            events_dir = game_dir / "graph" / "events"
            if events_dir.exists():
                for ep in sorted(events_dir.glob("*.json")):
                    event_graphs.append(UIGraph.load(ep, default_scope=f"event:{ep.stem}"))
        summary = generate_configs_from_graph(core_graph, game_dir, event_graphs=event_graphs)
        print("Generated local configs:", json.dumps(asdict(summary), ensure_ascii=False, indent=2))
        return 0

    if args.plan:
        planner = EconomyPlanner.from_file(game_dir / "knowledge" / "economy_seed.json")
        deficits = [d.strip() for d in args.deficit.split(",") if d.strip()]
        plan = planner.build_plan(
            stamina=args.stamina,
            deficits=deficits,
            event_active=args.event_active,
            graph=graph,
        )
        print(json.dumps(asdict(plan), ensure_ascii=False, indent=2))
        return 0

    if args.recommend_team:
        advisor = TeamAdvisor.from_files(
            game_dir / "knowledge" / "roster_sample.json",
            game_dir / "knowledge" / "meta_teams_seed.json",
        )
        recs = advisor.recommend(content_tag=args.content_tag, enemy_afflatus=args.enemy_afflatus)
        print(json.dumps([asdict(r) for r in recs], ensure_ascii=False, indent=2))
        return 0

    if args.demo_battle:
        ai = CardBattleAI()
        sample_hand = [
            IncantationCard(0, "Regulus", "s1", "attack", star_rank=1, afflatus="star"),
            IncantationCard(1, "Regulus", "s1", "attack", star_rank=1, afflatus="star"),
            IncantationCard(2, "Sonetto", "buff", "buff", star_rank=1, afflatus="mineral"),
            IncantationCard(3, "Apple", "heal", "heal", star_rank=1, afflatus="star"),
            IncantationCard(4, "Melania", "ult", "ultimate", star_rank=3, afflatus="beast", is_ultimate=True),
        ]
        actions = ai.plan_turn(
            sample_hand,
            action_points=3,
            team_hp_ratio=0.82,
            enemy_afflatus=args.enemy_afflatus or "mineral",
        )
        print(json.dumps([asdict(a) for a in actions], ensure_ascii=False, indent=2))
        return 0

    if args.live:
        from core.capture.window_capture import WindowCapturer

        meta = json.loads((game_dir / "game.json").read_text(encoding="utf-8-sig"))
        res = meta.get("target_resolution", {})
        capturer = WindowCapturer(
            title_pattern=str(meta.get("window_title_pattern", r"^Reverse:\s*1999$")),
            target_width=int(res.get("width", 1280)),
            target_height=int(res.get("height", 720)),
        )
        guard = SafetyGuard.from_file(game_dir / "safety_policy.json")
        prober = ScreenProber()
        vlm_provider = _build_provider(args.provider, args.model)
        analyzer = HybridAnalyzer(
            graph=graph,
            safety_guard=guard,
            vlm_provider=vlm_provider,
            graph_scope=args.scope,
        )
        bot = ExplorerBot(
            graph=graph,
            safety_guard=guard,
            prober=prober,
            analyzer=analyzer,
            capture_fn=capturer.grab_frame,
            config=ExplorerConfig(max_steps=args.max_steps, dry_run=True),
        )
        reports = bot.run()
        for rep in reports:
            print(
                f"[step {rep.step_index}] screen={rep.source_screen_id} "
                f"action={rep.action} used_vlm={rep.used_vlm} note={rep.note}"
            )
        print("Graph summary:", json.dumps(graph.summary(), ensure_ascii=False))
        if args.save:
            graph.save(gpath)
            print(f"Saved graph to {gpath}")
        return 0

    if not args.image:
        print(
            "No --image or --live provided. Available modes:\n"
            "  --summary | --plan | --recommend-team | --demo-battle | --generate-config\n"
            "  --image <screenshot.png> [--provider none|gemini|ollama] [--save]\n"
            "  --live [--provider none|gemini|ollama] [--save]"
        )
        return 0

    img_path = Path(args.image)
    frame = cv2.imread(str(img_path))
    if frame is None:
        print(f"Error: failed to read image: {img_path}", file=sys.stderr)
        return 1

    guard = SafetyGuard.from_file(game_dir / "safety_policy.json")
    prober = ScreenProber()
    vlm_provider = _build_provider(args.provider, args.model)
    analyzer = HybridAnalyzer(
        graph=graph,
        safety_guard=guard,
        vlm_provider=vlm_provider,
        graph_scope=args.scope,
    )
    bot = ExplorerBot(
        graph=graph,
        safety_guard=guard,
        prober=prober,
        analyzer=analyzer,
        capture_fn=lambda: frame,
        config=ExplorerConfig(max_steps=1, dry_run=True),
    )
    reports = bot.run()
    for rep in reports:
        print(
            f"[step {rep.step_index}] screen={rep.source_screen_id} "
            f"action={rep.action} used_vlm={rep.used_vlm} note={rep.note}"
        )
    print("Graph summary:", json.dumps(graph.summary(), ensure_ascii=False))
    if args.save:
        graph.save(gpath)
        print(f"Saved graph to {gpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

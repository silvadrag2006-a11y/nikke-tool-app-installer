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

# Force UTF-8 stdout/stderr on Windows so Unicode OCR labels (e.g. '≤', '★', CJK) never crash print().
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from core.autonomous import (  # noqa: E402
    GEMINI_MODEL_PRESETS,
    CardBattleAI,
    CoverageTracker,
    EconomyPlanner,
    ExplorerBot,
    ExplorerConfig,
    GeminiVisionProvider,
    HybridAnalyzer,
    IncantationCard,
    OllamaVisionProvider,
    SafeHotkeyRegistry,
    SafetyGuard,
    ScreenProber,
    SessionGuard,
    SessionGuardConfig,
    TeamAdvisor,
    UIGraph,
    find_nearest_frontier,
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
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Show Reverse: 1999 exploration coverage against annotated_zones.json & frontier screens",
    )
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
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually send real mouse clicks/swipes in --live mode (still guarded by SafetyGuard!)",
    )
    parser.add_argument(
        "--probe-scroll",
        action="store_true",
        help="Test swipe/scroll directions on newly discovered screens when --execute is set",
    )
    parser.add_argument(
        "--allow-caution",
        action="store_true",
        help="Allow exploring caution-level navigation (e.g. Wilderness/Enter Show); forbidden buttons stay blocked",
    )
    parser.add_argument(
        "--max-no-new",
        type=int,
        default=10,
        help="Stop when more than N consecutive steps discover no new screen/edge/scroll (0 = disabled)",
    )
    parser.add_argument(
        "--backtrack-esc",
        action="store_true",
        help="Press ESC when a screen has no unexplored hotspots left to continue discovering other branches",
    )
    parser.add_argument(
        "--settle-sec",
        type=float,
        default=1.4,
        help="Seconds to wait after a real click/swipe before capturing the next frame",
    )
    parser.add_argument("--max-steps", type=int, default=1, help="Max explorer steps in --live mode")
    parser.add_argument(
        "--hwnd",
        type=int,
        default=0,
        help="Optional explicit window HWND (used when game is embedded inside Dashboard)",
    )
    parser.add_argument("--max-runtime-sec", type=float, default=600.0, help="Hard runtime cap per session (0=off)")
    parser.add_argument("--max-vlm-calls", type=int, default=40, help="Hard VLM API call cap per session (0=off)")
    parser.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR keyword extraction")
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

    if args.coverage:
        from core.autonomous.explorer_bot import load_whitelist_boxes

        tracker = CoverageTracker.from_annotated_zones(game_dir / "knowledge" / "annotated_zones.json")
        guard = SafetyGuard.from_file(game_dir / "safety_policy.json")
        wl = load_whitelist_boxes(game_dir / "knowledge" / "annotated_zones.json")
        rep = tracker.evaluate(graph, safety_guard=guard, allow_caution=True, root_whitelist=wl)
        print(json.dumps(tracker.to_dict(rep), ensure_ascii=False, indent=2))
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
        real_roster = game_dir / "knowledge" / "roster.json"
        roster_file = real_roster if real_roster.exists() else (game_dir / "knowledge" / "roster_sample.json")
        advisor = TeamAdvisor.from_files(
            roster_file,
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
        import time

        from core.capture.window_capture import (
            WindowCapturer,
            get_window_geometry,
            normalize_resolution,
        )
        from core.input.controller import _send_input_click, _send_input_key, ensure_foreground

        meta = json.loads((game_dir / "game.json").read_text(encoding="utf-8-sig"))
        res = meta.get("target_resolution", {})
        tw = int(res.get("width", 1280))
        th = int(res.get("height", 720))
        explicit_hwnd = int(args.hwnd or 0)
        capturer = WindowCapturer(
            title_pattern=str(meta.get("window_title_pattern", r"^Reverse:\s+1999$")),
            target_width=tw,
            target_height=th,
        )

        def _get_geom():
            if explicit_hwnd:
                return get_window_geometry(explicit_hwnd, title="embedded_game")
            return capturer.refresh_window()

        def _grab_live_frame():
            if not explicit_hwnd:
                return capturer.grab_frame()
            import mss
            import numpy as np

            geom = _get_geom()
            monitor = {
                "left": int(geom.client_left),
                "top": int(geom.client_top),
                "width": max(1, int(geom.client_width)),
                "height": max(1, int(geom.client_height)),
            }
            _mss_cls = getattr(mss, "MSS", mss.mss)
            with _mss_cls() as sct:
                raw = np.array(sct.grab(monitor))[:, :, :3].copy()  # BGRA -> BGR
            return normalize_resolution(raw, tw, th)

        def _to_screen(nx: float, ny: float) -> tuple[int, int]:
            geom = _get_geom()
            cx = int(round(nx * geom.client_width))
            cy = int(round(ny * geom.client_height))
            return (geom.client_left + cx, geom.client_top + cy)

        def _f8_pressed() -> bool:
            if sys.platform != "win32":
                return False
            import ctypes

            return bool(ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000)

        def _live_click(nx: float, ny: float) -> None:
            import ctypes

            if _f8_pressed():
                raise KeyboardInterrupt("F8 EMERGENCY STOP")
            geom = _get_geom()
            ensure_foreground(geom.hwnd)
            sx, sy = _to_screen(nx, ny)
            print(f"  -> REAL CLICK norm=({nx:.3f},{ny:.3f}) screen=({sx},{sy})")
            # Strictly sequential & decoupled click: move -> settle -> down -> hold -> up -> cooldown
            user32 = ctypes.windll.user32
            user32.SetCursorPos(sx, sy)
            time.sleep(0.12)
            if _f8_pressed():
                raise KeyboardInterrupt("F8 EMERGENCY STOP")
            user32.mouse_event(0x0002, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTDOWN
            time.sleep(0.06)
            user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
            time.sleep(0.25)

        def _live_swipe(start_norm: list[float], end_norm: list[float]) -> None:
            import ctypes

            if _f8_pressed():
                raise KeyboardInterrupt("F8 EMERGENCY STOP")
            geom = _get_geom()
            ensure_foreground(geom.hwnd)
            sx1, sy1 = _to_screen(start_norm[0], start_norm[1])
            sx2, sy2 = _to_screen(end_norm[0], end_norm[1])
            user32 = ctypes.windll.user32
            print(f"  -> REAL SWIPE ({sx1},{sy1}) -> ({sx2},{sy2})")
            # Strictly sequential & decoupled swipe: move -> settle -> down -> drag -> hold -> up -> cooldown
            user32.SetCursorPos(sx1, sy1)
            time.sleep(0.10)
            user32.mouse_event(0x0002, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTDOWN
            steps = 12
            for i in range(1, steps + 1):
                if _f8_pressed():
                    user32.mouse_event(0x0004, 0, 0, 0, 0)
                    raise KeyboardInterrupt("F8 EMERGENCY STOP")
                ix = int(sx1 + (sx2 - sx1) * (i / steps))
                iy = int(sy1 + (sy2 - sy1) * (i / steps))
                user32.SetCursorPos(ix, iy)
                time.sleep(0.02)
            time.sleep(0.12)  # kill inertia so release does not register as accidental click/fling
            user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
            time.sleep(0.30)

        def _make_ocr_fn():
            if args.no_ocr:
                return None
            try:
                from rapidocr import RapidOCR
            except ImportError:
                print("WARN: rapidocr not installed; running without OCR keywords.")
                return None
            from core.autonomous.ui_graph import compute_dhash

            engine = RapidOCR()
            cache: dict[str, list[dict]] = {}

            def _ocr_fn(frame_bgr):
                dh = compute_dhash(frame_bgr)
                if dh in cache:
                    return cache[dh]
                res = engine(frame_bgr)
                items: list[dict] = []
                txts = getattr(res, "txts", None) or []
                scores = getattr(res, "scores", None) or []
                boxes = getattr(res, "boxes", None)
                if boxes is not None:
                    for txt, sc, box in zip(txts, scores, boxes):
                        text = str(txt).strip()
                        conf = float(sc)
                        if not text or conf < 0.60:
                            continue
                        xs = [float(p[0]) for p in box]
                        ys = [float(p[1]) for p in box]
                        items.append(
                            {
                                "text": text,
                                "confidence": conf,
                                "box": [min(xs), min(ys), max(xs), max(ys)],
                            }
                        )
                if len(cache) > 64:
                    cache.clear()
                cache[dh] = items
                return items

            return _ocr_fn

        from core.autonomous.action_policy_nn import ActionPolicyNN, extract_hotspot_features
        from core.autonomous.explorer_bot import load_whitelist_boxes

        nn_path = game_dir / "knowledge" / "action_policy_nn.json"
        policy_nn = ActionPolicyNN.load(nn_path)
        root_whitelist = load_whitelist_boxes(game_dir / "knowledge" / "annotated_zones.json")
        ocr_fn = _make_ocr_fn()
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
            capture_fn=_grab_live_frame,
            click_fn=_live_click if args.execute else None,
            swipe_fn=_live_swipe if (args.execute and args.probe_scroll) else None,
            ocr_fn=ocr_fn,
            root_whitelist=root_whitelist,
            policy_nn=policy_nn,
            config=ExplorerConfig(
                max_steps=args.max_steps,
                dry_run=not args.execute,
                allow_caution=args.allow_caution,
                probe_scroll=args.probe_scroll,
                settle_sec=args.settle_sec,
            ),
        )
        def _find_escape_hotspot(screen_id: str):
            node = graph.nodes.get(screen_id)
            if node is None:
                return None
            for hs in node.hotspots.values():
                if hs.risk_level == "forbidden":
                    continue
                role = hs.semantic_role.lower()
                label = hs.label.lower()
                if role in ("back", "close", "dismiss", "home") or any(
                    kw in label for kw in ("back", "close", "home", "exit", "return")
                ):
                    return hs
            return None

        def _try_escape(screen_id: str, streak: int) -> None:
            geom = _get_geom()
            ensure_foreground(geom.hwnd)
            if streak == 3:
                print("  -> ESCAPE L1 (streak=3): ESC backtrack")
                _send_input_key("esc")
                time.sleep(args.settle_sec)
            elif streak == 5:
                # Frameless modals (e.g. Dream Corridor Reward / Item Details) have no X button;
                # clicking the blurred empty outer margin dismisses them cleanly.
                print("  -> ESCAPE L2 (streak=5): click-outside modal margins (left/right/top)")
                before = _grab_live_frame()
                from core.autonomous.screen_prober import compute_frame_diff

                for mx, my in ((0.03, 0.50), (0.97, 0.50), (0.50, 0.06)):
                    _live_click(mx, my)
                    time.sleep(max(0.5, args.settle_sec * 0.7))
                    after = _grab_live_frame()
                    if compute_frame_diff(before, after) >= 0.03:
                        print(f"    -> dismissed via outside margin ({mx:.2f},{my:.2f})!")
                        break
            elif streak == 7:
                esc_hs = _find_escape_hotspot(screen_id)
                if esc_hs is not None:
                    cx, cy = esc_hs.center_norm()
                    print(f"  -> ESCAPE L3 (streak=7): click '{esc_hs.label}' ({cx:.3f},{cy:.3f})")
                    _live_click(cx, cy)
                else:
                    print("  -> ESCAPE L3 (streak=7): click top-left Back area (0.045,0.065)")
                    _live_click(0.045, 0.065)
                time.sleep(args.settle_sec)
            elif streak == 9:
                print("  -> ESCAPE L4 (streak=9): reset pan + double ESC to parent screen")
                _live_swipe([0.24, 0.50], [0.78, 0.50])
                time.sleep(0.4)
                _send_input_key("esc")
                time.sleep(0.5)
                _send_input_key("esc")
                time.sleep(args.settle_sec)

        no_new_streak = 0
        escape_count = 0
        from datetime import datetime

        from core.autonomous.screen_prober import compute_frame_diff

        session_log = ROOT / "logs" / "explore_sessions" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        sguard = SessionGuard(
            config=SessionGuardConfig(
                max_runtime_sec=args.max_runtime_sec,
                max_vlm_calls=args.max_vlm_calls,
            ),
            log_path=session_log,
        )
        hotkeys = SafeHotkeyRegistry.from_file(game_dir / "knowledge" / "keybindings.json")
        print(
            f"TIP: Press F8 anytime to STOP. Guard: max_runtime={args.max_runtime_sec:.0f}s, "
            f"max_vlm={args.max_vlm_calls}, hotkeys_blocked={sorted(hotkeys.never_press)}"
        )
        prev_snap = None
        try:
            for idx in range(args.max_steps):
                if _f8_pressed():
                    print("EMERGENCY STOP: F8 pressed! Exiting explorer safely.")
                    break
                limit_hit = sguard.check_limits()
                if limit_hit:
                    print(f"STOP (SessionGuard): {limit_hit}")
                    sguard.log_event({"step": idx, "event": "limit_stop", "reason": limit_hit})
                    break

                if args.execute:
                    geom_chk = _get_geom()
                    healthy, h_reason = sguard.is_window_healthy(geom_chk.hwnd)
                    if not healthy:
                        print(f"STOP (WindowGuard): {h_reason}")
                        sguard.log_event({"step": idx, "event": "window_unhealthy", "reason": h_reason})
                        break

                prev_nodes = len(graph.nodes)
                prev_cross_edges = sum(1 for e in graph.edges if e.source_id != e.target_id)
                prev_scrolls = sum(len(n.scrollable_directions) for n in graph.nodes.values())

                rep = bot.step(step_index=idx)
                sguard.record_vlm_call(rep.used_vlm)
                # Online train ActionPolicyNN from real click outcome (+1 cross-screen, 0 self-loop).
                if rep.action == "click" and rep.source_screen_id in graph.nodes:
                    src_node = graph.nodes[rep.source_screen_id]
                    hs_obj = src_node.hotspots.get(rep.hotspot_id)
                    if hs_obj is not None:
                        reward = 1.0 if (rep.target_screen_id and rep.target_screen_id != rep.source_screen_id) else 0.0
                        feats = extract_hotspot_features(hs_obj, src_node)
                        policy_nn.update(feats, reward)
                        if args.save:
                            policy_nn.save(nn_path)
                loop_hit = sguard.record_action(rep.source_screen_id, rep.hotspot_id)
                if loop_hit:
                    print(
                        f"  -> PING-PONG GUARD: blacklisted ({rep.source_screen_id}, {rep.hotspot_id}) for this session"
                    )
                sguard.log_event(
                    {
                        "step": rep.step_index,
                        "screen": rep.source_screen_id,
                        "action": rep.action,
                        "hotspot_id": rep.hotspot_id,
                        "target": rep.target_screen_id,
                        "used_vlm": rep.used_vlm,
                        "vlm_total": sguard.vlm_calls,
                        "note": rep.note,
                    }
                )
                print(
                    f"[step {rep.step_index}] screen={rep.source_screen_id} "
                    f"action={rep.action} target={rep.target_screen_id or '-'} "
                    f"used_vlm={rep.used_vlm} (vlm={sguard.vlm_calls}/{args.max_vlm_calls}) "
                    f"streak={no_new_streak} note={rep.note}"
                )
                if args.save:
                    graph.save(gpath)

                if rep.action == "dry_run_click":
                    break

                if args.execute:
                    cur_snap = _grab_live_frame()
                    if prev_snap is not None:
                        diff_r = compute_frame_diff(prev_snap, cur_snap)
                        if sguard.record_frame_diff(diff_r):
                            print(
                                f"STOP (FreezeGuard): static frame detected ({sguard.static_streak}x, diff={diff_r:.5f})"
                            )
                            sguard.log_event({"step": idx, "event": "freeze_stop", "diff": diff_r})
                            break
                    prev_snap = cur_snap

                if rep.action in ("idle", "skip_forbidden") and args.execute:
                    nxt_screen, bfs_path = find_nearest_frontier(
                        graph,
                        rep.source_screen_id,
                        guard,
                        allow_caution=args.allow_caution,
                        root_whitelist=root_whitelist,
                    )
                    if nxt_screen and bfs_path:
                        first_edge = bfs_path[0]
                        src_n = graph.nodes.get(rep.source_screen_id)
                        edge_hs = src_n.hotspots.get(first_edge.hotspot_id) if src_n else None
                        if edge_hs is not None and edge_hs.risk_level != "forbidden":
                            cx, cy = edge_hs.center_norm()
                            print(
                                f"  -> FRONTIER BFS: heading toward '{nxt_screen}' via "
                                f"'{edge_hs.label}' ({cx:.3f},{cy:.3f})"
                            )
                            _live_click(cx, cy)
                            time.sleep(args.settle_sec)
                        elif args.backtrack_esc:
                            geom = _get_geom()
                            ensure_foreground(geom.hwnd)
                            print("  -> BACKTRACK KEY: ESC")
                            _send_input_key("esc")
                            time.sleep(args.settle_sec)
                    elif args.backtrack_esc:
                        geom = _get_geom()
                        ensure_foreground(geom.hwnd)
                        print("  -> BACKTRACK KEY: ESC")
                        _send_input_key("esc")
                        time.sleep(args.settle_sec)

                cur_nodes = len(graph.nodes)
                cur_cross_edges = sum(1 for e in graph.edges if e.source_id != e.target_id)
                cur_scrolls = sum(len(n.scrollable_directions) for n in graph.nodes.values())
                discovered_new = (
                    cur_nodes > prev_nodes
                    or cur_cross_edges > prev_cross_edges
                    or cur_scrolls > prev_scrolls
                )
                if discovered_new:
                    no_new_streak = 0
                else:
                    no_new_streak += 1
                    if args.execute and no_new_streak in (3, 5, 7, 9):
                        escape_count += 1
                        _try_escape(rep.source_screen_id, no_new_streak)
                    if args.max_no_new > 0 and no_new_streak > args.max_no_new:
                        print(
                            f"Stopping: no new discoveries for {no_new_streak} consecutive steps "
                            f"(>{args.max_no_new}) after {escape_count} escape attempts."
                        )
                        break
        except KeyboardInterrupt as exc:
            print(f"EMERGENCY STOP: {exc}. Saving graph and exiting safely.")
            if args.save:
                graph.save(gpath)
        print(f"Session log: {session_log}")
        tracker = CoverageTracker.from_annotated_zones(game_dir / "knowledge" / "annotated_zones.json")
        cov_rep = tracker.evaluate(graph, safety_guard=guard, allow_caution=args.allow_caution, root_whitelist=root_whitelist)
        print("Coverage:", json.dumps(tracker.to_dict(cov_rep), ensure_ascii=False))
        print("Graph summary:", json.dumps(graph.summary(), ensure_ascii=False))
        if args.save:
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

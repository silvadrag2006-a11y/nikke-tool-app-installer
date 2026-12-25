"""Live Auto-Play & Stage-Farming engine for Reverse: 1999."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.vision.matcher import frame_diff_ratio

from .card_battle_ai import BloodtitheState, CardBattleAI, IncantationCard
from .card_vision import detect_hand_cards, detect_hand_cards_with_xy, estimate_team_hp_ratio, is_auto_active, slot_center_xy
from .constraint_memory import ConstraintMemory, extract_aura_icon_crops, needs_scroll_to_read_more
from .decision_core import FEATURE_DIM, MultiLayerDecisionBrain, detect_battlefield_targets
from .tactical_evaluator import BattleIntelRules, TacticalEvaluator, parse_battle_intel_rules, sense_unit_auras
from .safety_guard import SafetyGuard

OcrBox = tuple[tuple[int, int, int, int], str, float]

# Normalized 1280x720 fallback click points for Reverse: 1999 combat/result UI
DEFAULT_CARD_SLOTS_1280: tuple[tuple[int, int], ...] = (
    (470, 610),
    (560, 610),
    (650, 610),
    (740, 610),
    (830, 610),
    (920, 610),
)
ENEMY_TARGET_POINTS_1280: tuple[tuple[int, int], ...] = ((215, 415), (105, 340), (285, 420), (160, 410))
ALLY_TARGET_POINTS_1280: tuple[tuple[int, int], ...] = ((595, 385), (695, 420), (745, 420), (815, 420))
MODAL_ALLY_PORTRAITS_1280: tuple[tuple[int, int], ...] = ((265, 390), (430, 390), (595, 390), (760, 390))
TARGET_PROMPT_KEYWORDS = (
    "select a skill target",
    "skill target",
    "select a target",
    "choose a target",
    "select target",
    "choose target",
    "tap to select",
)
CHOICE_MODAL_KEYWORDS = (
    "gates of horn and ivory",
    "adaptive",
    "select an option",
    "choose an option",
    "select an incantation",
    "choose an incantation",
    "versatile",
    "choose one",
    "confirm selection",
)
CHOICE_POINTS_1280: tuple[tuple[int, int], ...] = ((460, 360), (820, 360))

GUARD_KEYWORDS = (
    "clear drop",
    "unilog",
    "purchase",
    "top-up",
    "top up",
    "recharge",
    "spend",
    "replenish",
)


@dataclass
class AutoPlayConfig:
    mode: str = "smart_battle"  # smart_battle | bloodtithe
    max_runs: int = 5
    interval_sec: float = 1.2
    dry_run: bool = True
    auto_replay: bool = True
    stop_on_defeat: bool = True
    stop_on_currency_guard: bool = True
    use_vlm_fallback: bool = True
    auto_collect_dataset: bool = True
    background_input: bool = False
    restore_cursor: bool = False


@dataclass(frozen=True)
class AutoPlayDecision:
    screen_state: str
    action: str  # click | drag | wait | halt | done
    target_xy: tuple[int, int] | None = None
    label: str = ""
    reason: str = ""
    drag_to_xy: tuple[int, int] | None = None
    target_hint: str = ""  # enemy | ally | ""


def _box_center(bbox: tuple[int, int, int, int]) -> tuple[int, int] | None:
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 + x2) // 2, (y1 + y2) // 2


_PRYDWEN_SKILLS_CACHE: dict[str, dict[str, Any]] | None = None


def _infer_target_side(chosen_card: IncantationCard | None) -> str:
    """Infer whether a recognized card targets 'ally' or 'enemy' using Prydwen skill text + card_type."""
    if chosen_card is None:
        return "enemy"
    global _PRYDWEN_SKILLS_CACHE
    if _PRYDWEN_SKILLS_CACHE is None:
        _PRYDWEN_SKILLS_CACHE = {}
        try:
            p = Path(__file__).resolve().parent.parent.parent / "games" / "reverse_1999" / "knowledge" / "prydwen_skills.json"
            if p.exists():
                _PRYDWEN_SKILLS_CACHE = json.loads(p.read_text(encoding="utf-8-sig")).get("characters") or {}
        except Exception:
            _PRYDWEN_SKILLS_CACHE = {}

    char_key = (chosen_card.character or "").strip().lower()
    entry = _PRYDWEN_SKILLS_CACHE.get(char_key)
    if entry:
        for sk in entry.get("skills") or []:
            if str(sk.get("slot", "")).lower() == str(chosen_card.skill_id or "").lower():
                desc_low = str(sk.get("desc", "")).lower()
                if any(k in desc_low for k in ("1-ally", "chosen ally", "target ally", "1 ally")):
                    return "ally"
                if any(k in desc_low for k in ("1-target", "enemy", "enemies")):
                    return "enemy"
                break
    if chosen_card.card_type in ("heal", "buff"):
        return "ally"
    return "enemy"


def _find_salient_interactive_point(norm_bgr: np.ndarray) -> tuple[int, int] | None:
    """Find the most salient glowing button/sigil (e.g. Nautika Ult QTE) on an unfamiliar screen."""
    if norm_bgr is None or norm_bgr.size == 0:
        return None
    h, w = norm_bgr.shape[:2]
    hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)
    # Glowing QTE sigils / buttons have high saturation & brightness
    mask = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 140)).astype(np.uint8) * 255
    # Ignore top-right HUD icons (y < 110, x > 950)
    mask[:110, 950:] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_xy: tuple[int, int] | None = None
    best_score = 0.0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < 900 or area > (w * h * 0.25):
            continue
        cx, cy = x + cw // 2, y + ch // 2
        if cy < 100 or cx < 60 or cx > w - 40:
            continue
        score = float(area) * (1.2 if cy > 360 else 1.0)
        if score > best_score:
            best_score = score
            best_xy = (cx, cy)
    return best_xy


def auto_capture_unique_screen(
    frame_1280: np.ndarray,
    label: str,
    dataset_root: Path | None = None,
    dedup_hamming: int = 5,
) -> Path | None:
    """Compare frame against all existing samples of `label` and save only if visually new."""
    from .ui_graph import compute_dhash, hamming_distance

    root = dataset_root or (Path(__file__).resolve().parent.parent.parent / "datasets" / "cv_classifier")
    clean_label = label.strip().lower().replace(" ", "_")
    out_dir = root / "screens" / clean_label
    out_dir.mkdir(parents=True, exist_ok=True)

    cur_hash = compute_dhash(frame_1280)
    for p in sorted(out_dir.glob("*.png")):
        img = cv2.imread(str(p))
        if img is not None and hamming_distance(cur_hash, compute_dhash(img)) <= dedup_hamming:
            return None

    out_path = out_dir / f"{clean_label}_{int(time.time() * 1000)}_{str(cur_hash)[:6]}.png"
    cv2.imwrite(str(out_path), frame_1280)
    return out_path


def _find_keyword_box(
    boxes: list[OcrBox],
    keywords: tuple[str, ...],
    min_y: int = 0,
    max_y: int = 720,
) -> tuple[str, tuple[int, int], tuple[int, int, int, int]] | None:
    """Return ``(matched_text, (cx, cy), bbox)`` for the first OCR box matching any keyword."""
    for bbox, txt, _score in boxes:
        low = txt.strip().lower()
        if not low:
            continue
        center = _box_center(bbox)
        if center is None or not (min_y <= center[1] <= max_y):
            continue
        for kw in keywords:
            if kw in low:
                return txt.strip(), center, bbox
    return None


def sense_bloodtithe_state(
    boxes: list[OcrBox],
    prev: BloodtitheState | None = None,
) -> BloodtitheState:
    """Update Bloodtithe points, round number, and buff state from combat OCR lines."""
    st = BloodtitheState(
        bloodtithe_points=prev.bloodtithe_points if prev else 0,
        max_bloodtithe=prev.max_bloodtithe if prev else 64,
        buff_ready=prev.buff_ready if prev else False,
        round_num=prev.round_num if prev else 1,
    )
    joined = " | ".join(t.strip().lower() for _, t, _ in boxes if t.strip())
    m_round = re.search(r"\bround\s*:?\s*(\d+)", joined)
    if m_round:
        r_val = int(m_round.group(1))
        if r_val != st.round_num:
            st.round_num = r_val
    # Scan ALL x/y pairs so Round (e.g. 10/21) never shadows Bloodtithe gauge (e.g. 17/126)
    for cur_s, max_s in re.findall(r"\b(\d{1,3})\s*/\s*(\d{2,3})\b", joined):
        cur_bt = int(cur_s)
        max_bt = int(max_s)
        if max_bt >= 50 and cur_bt <= max_bt:
            st.bloodtithe_points = cur_bt
            st.max_bloodtithe = max_bt
            break
    else:
        if "bloodtithe" in joined or "chalice" in joined:
            nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", joined) if 0 <= int(x) <= 64]
            if nums:
                st.bloodtithe_points = max(nums)
    return st


def classify_screen_and_decide(
    boxes: list[OcrBox],
    config: AutoPlayConfig,
    runs_done: int,
    safety_guard: SafetyGuard | None = None,
    battle_ai: CardBattleAI | None = None,
    norm_bgr: np.ndarray | None = None,
    pending_target_side: str | None = None,
    bloodtithe_state: BloodtitheState | None = None,
    intel_rules: BattleIntelRules | None = None,
    avoid_modal_slots: set[int] | None = None,
) -> AutoPlayDecision:
    """Pure decision function: classify a 1280x720 OCR frame and pick the next safe action."""
    joined = " | ".join(t.strip().lower() for _, t, _ in boxes if t.strip())
    if not joined:
        return AutoPlayDecision("unknown", "wait", reason="Không đọc được chữ trên màn hình")

    # 1. Currency / Clear Drop Guard (highest priority)
    if config.stop_on_currency_guard:
        if any(gk in joined for gk in GUARD_KEYWORDS):
            return AutoPlayDecision(
                "clear_drop_guard",
                "halt",
                reason="Phát hiện từ khóa Clear Drop / Nạp / Mua — dừng an toàn.",
            )
        if safety_guard is not None:
            risk = safety_guard.assess(text=joined, screen_type="unknown")
            if risk.level == "forbidden":
                return AutoPlayDecision(
                    "clear_drop_guard",
                    "halt",
                    reason=f"SafetyGuard chặn: {risk.reason}",
                )

    # 2. Defeat screen
    if any(k in joined for k in ("defeat", "battle failed", "mission failed")):
        if config.stop_on_defeat:
            return AutoPlayDecision("defeat", "halt", reason="Trận đấu thất bại (Defeat).")
        hit = _find_keyword_box(boxes, ("tap to continue", "continue", "confirm", "return"))
        if hit:
            return AutoPlayDecision("defeat", "click", hit[1], hit[0], "Thoát màn hình Defeat")

    # 3. Victory / Success / Battle Result screen
    is_success = ("success" in joined and "unsuccessful" not in joined) or any(
        k in joined for k in ("challenge success", "exploration success", "stage clear")
    )
    is_victory = any(
        k in joined for k in ("victory", "battle again", "replay", "battle complete", "total score")
    )
    if is_success or is_victory:
        result_state = "success" if (is_success and not is_victory) else "victory"
        if not config.auto_replay or runs_done >= config.max_runs:
            hit_done = _find_keyword_box(boxes, ("tap to continue", "confirm", "return", "back"))
            if runs_done >= config.max_runs:
                return AutoPlayDecision(
                    result_state,
                    "done",
                    reason=f"Hoàn thành đủ {runs_done}/{config.max_runs} lượt farm.",
                )
            if hit_done:
                return AutoPlayDecision(result_state, "click", hit_done[1], hit_done[0], "Hoàn tất lượt đánh")
            return AutoPlayDecision(result_state, "done", reason="Đã xong trận (auto_replay tắt).")

        hit_replay = _find_keyword_box(boxes, ("replay", "battle again", "try again"), min_y=450)
        if hit_replay:
            return AutoPlayDecision(
                result_state,
                "click",
                hit_replay[1],
                hit_replay[0],
                f"Lặp lại ải ({runs_done}/{config.max_runs})",
            )
        hit_cont = _find_keyword_box(boxes, ("tap to continue", "continue", "confirm"))
        if hit_cont:
            return AutoPlayDecision(result_state, "click", hit_cont[1], hit_cont[0], "Qua màn kết quả")

    # 4. Stage Prep screen (Start / Action) — never trigger during combat tooltips (e.g. 'Enters [Blood Sacrifice]')
    if (
        "round" not in joined
        and "battle intel" not in joined
        and any(k in joined for k in ("start", "enter", "action"))
        and any(k in joined for k in ("cost", "recommend", "insight", "enemy", "episode", "stage"))
    ):
        if runs_done >= config.max_runs:
            return AutoPlayDecision(
                "stage_prep",
                "done",
                reason=f"Đã đạt giới hạn {runs_done}/{config.max_runs} lượt.",
            )
        hit_start = _find_keyword_box(boxes, ("start", "action", "enter"), min_y=480)
        if hit_start:
            return AutoPlayDecision("stage_prep", "click", hit_start[1], hit_start[0], "Bắt đầu trận")

    # 5. Combat target-selection prompt (`Select a skill target` modal shows 4 ally portraits at y=400)
    if any(tp in joined for tp in TARGET_PROMPT_KEYWORDS):
        is_modal_ally = "skill target" in joined or (pending_target_side == "ally")
        if is_modal_ally:
            avoid_set = avoid_modal_slots or set()
            fallback_idx = next((i for i in range(len(MODAL_ALLY_PORTRAITS_1280)) if i not in avoid_set), 0)
            xy = MODAL_ALLY_PORTRAITS_1280[fallback_idx]
            reason = f"Chọn đồng minh #{fallback_idx + 1} trên bảng 'Select a skill target'"
            if norm_bgr is not None:
                try:
                    from .ally_target_solver import choose_ally_by_constraints, identify_modal_allies

                    allies = identify_modal_allies(norm_bgr)
                    if allies:
                        hp_est = estimate_team_hp_ratio(norm_bgr)
                        choice = choose_ally_by_constraints(
                            allies,
                            skill_kind="buff",
                            ally_hp_ratios=[hp_est] * len(allies),
                            avoid_slots=avoid_set,
                        )
                        if choice is not None:
                            xy = choice.xy
                            fallback_idx = choice.slot_idx
                            reason = f"[Ràng buộc] Chọn {choice.reason}"
                except Exception:
                    pass
            return AutoPlayDecision(
                "combat_target",
                "click",
                target_xy=xy,
                label=f"Target-ally-{fallback_idx + 1}",
                reason=reason,
            )
        xy = ENEMY_TARGET_POINTS_1280[0]
        if norm_bgr is not None:
            dyn_enemies, _ = detect_battlefield_targets(norm_bgr)
            if dyn_enemies:
                xy = dyn_enemies[0]
        return AutoPlayDecision(
            "combat_target",
            "click",
            target_xy=xy,
            label="Target-enemy",
            reason="Chọn mục tiêu (enemy) theo thanh HP thực tế",
        )

    # 5b. Versatile Incantation / Skill Mode Choice Modal (e.g. Gates of Horn and Ivory -> Adaptive)
    if any(ck in joined for ck in CHOICE_MODAL_KEYWORDS):
        hit_confirm = _find_keyword_box(boxes, ("adaptive", "confirm", "ok", "select"))
        if hit_confirm and hit_confirm[1][1] >= 460:
            return AutoPlayDecision(
                "combat_choice",
                "click",
                target_xy=hit_confirm[1],
                label=hit_confirm[0],
                reason="Xác nhận lựa chọn kiểu đánh / Adaptive",
            )
        idx = 1 if (bloodtithe_state is not None and bloodtithe_state.ratio >= 0.85) else 0
        return AutoPlayDecision(
            "combat_choice",
            "click",
            target_xy=CHOICE_POINTS_1280[idx],
            label=f"Choice-{idx + 1}",
            reason="Chọn nhánh kỹ năng (Versatile / Channel)",
        )

    # 6. Combat screen — PhaseGate: ONLY enter card-selection when top-left HUD ('Round' / 'Battle Intel' / 'Enemy Actions') is present!
    # Otherwise, particles/VFX at the bottom during animations can be mistaken for cards.
    has_combat_hud = bool(
        re.search(r"\bround\s*:?\s*\d", joined)
        or "battle intel" in joined
        or "enemy actions" in joined
    )
    if has_combat_hud or any(k in joined for k in ("moxie", "ap")):
        if not has_combat_hud and norm_bgr is not None:
            return AutoPlayDecision(
                "battling_anim",
                "wait",
                reason="HUD chọn bài chưa hiện (đang chiếu animation) — chờ lượt mới",
            )
        if config.mode != "bloodtithe":
            hit_auto = _find_keyword_box(boxes, ("auto",), max_y=140)
            if hit_auto and "manual" not in joined and hit_auto[1][0] >= 900:
                if norm_bgr is not None and is_auto_active(norm_bgr, hit_auto[2]):
                    return AutoPlayDecision("combat", "wait", reason="Auto in-game đang BẬT — chờ hết lượt")
                return AutoPlayDecision("combat", "click", hit_auto[1], "Auto", "Bật Auto in-game")

        if config.mode in ("smart_battle", "bloodtithe"):
            ai = battle_ai or CardBattleAI()
            if norm_bgr is not None:
                hand, dyn_xy = detect_hand_cards_with_xy(norm_bgr, ocr_boxes=boxes)
                if not hand:
                    # Hand bar is hidden -> game is currently playing combat / Ultimate animation!
                    return AutoPlayDecision(
                        "battling_anim",
                        "wait",
                        reason="Đang diễn ra lượt đánh / animation (thanh bài đang ẩn) — chờ lượt chọn bài",
                    )
            else:
                hand, dyn_xy = [], {}
            hp_ratio = estimate_team_hp_ratio(norm_bgr) if norm_bgr is not None else 1.0
            if not hand:
                hand = [
                    IncantationCard(i, f"Slot{i}", f"s{i}", "attack", star_rank=1)
                    for i in range(4)
                ]
            if config.mode == "bloodtithe":
                bt_hand = [
                    IncantationCard(
                        slot_index=c.slot_index,
                        character="Nautika" if c.is_ultimate else c.character,
                        skill_id=c.skill_id,
                        card_type=c.card_type,
                        star_rank=c.star_rank,
                        afflatus=c.afflatus,
                        is_ultimate=c.is_ultimate,
                    )
                    for c in hand
                ]
                planned = ai.plan_bloodtithe_turn(
                    bt_hand,
                    action_points=3,
                    team_hp_ratio=hp_ratio,
                    state=bloodtithe_state,
                )
            else:
                planned = ai.plan_turn(
                    hand,
                    action_points=3,
                    team_hp_ratio=hp_ratio,
                    prefer_merge=True,
                )
            if planned:
                act = planned[0]
                if act.action_type == "merge_cards" and len(act.slots) >= 2:
                    s1, s2 = act.slots[0], act.slots[1]
                    return AutoPlayDecision(
                        "combat",
                        "drag",
                        target_xy=slot_center_xy(s1),
                        drag_to_xy=slot_center_xy(s2),
                        label=f"Merge-{s1 + 1}->{s2 + 1}",
                        reason=act.reason,
                    )
                slot = act.slots[0]
                chosen_card = next((c for c in hand if c.slot_index == slot), None)
                t_hint = _infer_target_side(chosen_card)
                tac_note = ""
                if chosen_card is not None and norm_bgr is not None:
                    try:
                        de, da = detect_battlefield_targets(norm_bgr)
                        auras = sense_unit_auras(norm_bgr, de, da)
                        e_auras = [a for a in auras if a.side == "enemy"]
                        ev = TacticalEvaluator()
                        ts = ev.score_card(chosen_card, hand, hp_ratio, bloodtithe_state, e_auras, intel_rules)
                        tac_note = f" {ts.reason}"
                        # Risk veto: if chosen card has heavy risk (e.g. HP drain at <30% HP), pick safest non-drain card
                        # (Never switch INTO an Ultimate before Bloodtithe golden window!)
                        if ts.risk <= -2.5 and len(hand) > 1:
                            cands = [
                                c for c in hand
                                if not (
                                    config.mode == "bloodtithe"
                                    and c.is_ultimate
                                    and bloodtithe_state is not None
                                    and not (bloodtithe_state.ratio >= 0.85 and bloodtithe_state.buff_ready)
                                )
                            ] or hand
                            alt = max(
                                (ev.score_card(c, hand, hp_ratio, bloodtithe_state, e_auras, intel_rules) for c in cands),
                                key=lambda s: s.total_score,
                            )
                            if alt.slot_index != slot:
                                slot = alt.slot_index
                                chosen_card = next((c for c in hand if c.slot_index == slot), chosen_card)
                                t_hint = _infer_target_side(chosen_card)
                                tac_note = f" [Risk-Switch] {alt.reason}"
                    except Exception:
                        pass
                xy = dyn_xy.get(slot) or (slot_center_xy(slot) if norm_bgr is not None else DEFAULT_CARD_SLOTS_1280[min(slot, len(DEFAULT_CARD_SLOTS_1280) - 1)])
                return AutoPlayDecision(
                    "combat",
                    "click",
                    xy,
                    f"CardSlot-{slot + 1}",
                    f"{act.reason}{tac_note}",
                    target_hint=t_hint,
                )
        return AutoPlayDecision("combat", "wait", reason="Đang trong trận, chờ lượt kế")

    # 6. Generic reward / continue popup
    hit_popup = _find_keyword_box(boxes, ("tap to continue", "confirm", "claim", "obtain"))
    if hit_popup:
        return AutoPlayDecision("popup_reward", "click", hit_popup[1], hit_popup[0], "Đóng popup nhận thưởng")

    # 7. Lightweight ONNX CV Classifier fallback (<5ms on CPU) when OCR is inconclusive
    if norm_bgr is not None:
        try:
            from .cv_classifier import predict_screen

            cv_res = predict_screen(norm_bgr, min_conf=0.75)
            if cv_res is not None:
                cv_lbl, cv_conf = cv_res
                if cv_lbl == "combat":
                    # Screen model sees battlefield, but without Round/Battle Intel HUD we are in battling animation!
                    return AutoPlayDecision(
                        "battling_anim",
                        "wait",
                        reason=f"[CV {cv_conf:.2f}] Đang trong trận (ẩn HUD chọn bài) — chờ lượt mới",
                    )
                if cv_lbl == "combat_choice":
                    return AutoPlayDecision(
                        "combat_choice",
                        "click",
                        target_xy=CHOICE_POINTS_1280[0],
                        label="Choice-1",
                        reason=f"[CV {cv_conf:.2f}] Chọn nhánh kỹ năng",
                    )
                if cv_lbl == "defeat" and config.stop_on_defeat:
                    return AutoPlayDecision("defeat", "halt", reason=f"[CV {cv_conf:.2f}] Trận đấu thất bại (Defeat).")
        except Exception:
            pass

    return AutoPlayDecision("unknown", "wait", reason="Chưa nhận diện màn hình thao tác")


def build_pre_action_thought(
    decision: AutoPlayDecision,
    norm_bgr: np.ndarray | None,
    boxes: list[OcrBox],
    bt_state: BloodtitheState | None = None,
    intel_rules: BattleIntelRules | None = None,
) -> str:
    """Format a structured Pre-Action AI Thought trace (Perceive -> Analyze -> Recommend)."""
    ts = time.strftime("%H:%M:%S")
    lines = [f"━━━ [{ts}] Pha: {decision.screen_state.upper()} ━━━"]

    # 1. Perceive
    perceive_parts: list[str] = []
    if bt_state is not None:
        perceive_parts.append(f"Bloodtithe {bt_state.bloodtithe_points}/{bt_state.max_bloodtithe} ({int(bt_state.ratio * 100)}%)")
    if norm_bgr is not None:
        hp_r = estimate_team_hp_ratio(norm_bgr)
        perceive_parts.append(f"Team HP ~{int(hp_r * 100)}%")
        cards, _ = detect_hand_cards_with_xy(norm_bgr, ocr_boxes=boxes)
        if cards:
            c_desc = ", ".join(
                f"#{c.slot_index + 1}:{c.character} {c.skill_id}({'ULT' if c.is_ultimate else f'{c.star_rank}★'}/{c.card_type})"
                for c in cards[:6]
            )
            perceive_parts.append(f"Bài({len(cards)}): [{c_desc}]")
        else:
            perceive_parts.append("Bài: 0 (đang ẩn)")
        de, da = detect_battlefield_targets(norm_bgr)
        if de:
            auras = [a for a in sense_unit_auras(norm_bgr, de, da) if a.side == "enemy"]
            if auras:
                a_desc = ", ".join(
                    f"{a.afflatus}(B:{a.buff_count}/D:{a.debuff_count}{'/Khiên' if a.has_shield_or_counter else ''})"
                    for a in auras[:3]
                )
                perceive_parts.append(f"Địch: [{a_desc}]")
    lines.append("👁️ NHÌN THẤY: " + " | ".join(perceive_parts))

    # 2. Analyze
    notes: list[str] = []
    if bt_state is not None:
        if bt_state.ratio >= 0.85 and bt_state.buff_ready:
            notes.append("Bloodtithe ĐẠT NGƯỠNG VÀNG -> xả Ultimate")
        else:
            notes.append("Bloodtithe chưa đủ ngưỡng vàng -> ưu tiên tích điểm/buff, giữ Ultimate")
    if intel_rules and intel_rules.notes:
        notes.extend(intel_rules.notes)
    lines.append("🧠 PHÂN TÍCH: " + ("; ".join(notes) if notes else "Đánh giá theo Calculate/Proportion/Risk/Predict/Guess"))

    # 3. Recommend
    xy_txt = f" @ {decision.target_xy}" if decision.target_xy else ""
    lines.append(f"🎯 KHUYẾN NGHỊ: {decision.action.upper()} '{decision.label or decision.screen_state}'{xy_txt} — {decision.reason}")
    return "\n".join(lines)


class Reverse1999AutoPlayer:
    """Background Auto-Play controller bound to an embedded or active Reverse: 1999 window."""

    def __init__(
        self,
        game_dir: Path,
        hwnd_provider: Callable[[], int | None],
        on_log: Callable[[str, str], None] | None = None,
        on_status: Callable[[dict[str, Any]], None] | None = None,
        on_cursor: Callable[[int, int, str], None] | None = None,
        on_thought: Callable[[str], None] | None = None,
    ) -> None:
        self.game_dir = Path(game_dir)
        self.hwnd_provider = hwnd_provider
        self.on_log = on_log
        self.on_status = on_status
        self.on_cursor = on_cursor
        self.on_thought = on_thought

        self.config = AutoPlayConfig()
        self.safety_guard = SafetyGuard.from_file(self.game_dir / "safety_policy.json")
        self.battle_ai = CardBattleAI()
        self.brain = MultiLayerDecisionBrain(self.game_dir / "knowledge" / "decision_brain_mlp.json")
        self.constraint_mem = ConstraintMemory(self.game_dir / "knowledge" / "constraint_memory.json")

        self._stop_ev = threading.Event()
        self._pause_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = "IDLE"
        self._runs_done = 0
        self._last_screen = "-"

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._pause_ev.is_set()

    def _emit_log(self, level: str, msg: str) -> None:
        if self.on_log is not None:
            self.on_log(level, msg)

    def _emit_thought(self, text: str) -> None:
        if self.on_thought is not None:
            self.on_thought(text)

    def _emit_status(self, status: str | None = None) -> None:
        if status is not None:
            self._status = status
        if self.on_status is not None:
            self.on_status(
                {
                    "status": self._status,
                    "runs_done": self._runs_done,
                    "max_runs": self.config.max_runs,
                    "screen": self._last_screen,
                }
            )

    def start(self, config: AutoPlayConfig) -> None:
        if self.is_running:
            return
        self.config = config
        self._runs_done = 0
        self._last_screen = "-"
        self._stop_ev.clear()
        self._pause_ev.clear()
        self._emit_status("RUNNING")
        self._emit_log(
            "INFO",
            f"Bắt đầu Auto Play (mode={config.mode}, max_runs={config.max_runs}, dry_run={config.dry_run}).",
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def toggle_pause(self) -> None:
        if not self.is_running:
            return
        if self._pause_ev.is_set():
            self._pause_ev.clear()
            self._emit_status("RUNNING")
            self._emit_log("INFO", "Tiếp tục Auto Play.")
        else:
            self._pause_ev.set()
            self._emit_status("PAUSED")
            self._emit_log("WARN", "Đã tạm dừng Auto Play.")

    def stop(self, emergency: bool = False) -> None:
        self._stop_ev.set()
        self._pause_ev.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._emit_status("SAFE_HALTED" if emergency else "IDLE")
        if emergency:
            self._emit_log("ERROR", "F8 EMERGENCY STOP: Đã dừng Auto Play ngay lập tức.")
        else:
            self._emit_log("INFO", "Đã dừng Auto Play.")

    def _loop(self) -> None:
        from core.capture.recorder import _capture_hwnd_bgra
        from core.capture.window_capture import get_window_geometry
        from core.input.controller import InputController
        from core.ocr.ocr_engine import OcrEngine

        ocr = OcrEngine()
        ctrl = InputController(
            target_width=1280,
            target_height=720,
            allow_background_input=self.config.background_input,
            restore_cursor=self.config.restore_cursor,
            dry_run=self.config.dry_run,
        )
        prev_screen = ""
        last_click_ts = 0.0
        prev_hand_crop: np.ndarray | None = None
        prev_full_small: np.ndarray | None = None
        last_action_feat: np.ndarray | None = None
        pending_target_side: str | None = None
        target_retry_idx = 0
        card_stuck_count = 0
        last_card_label = ""
        unknown_streak = 0
        stuck_clicks = 0
        vlm_provider: Any = None
        bt_state = BloodtitheState()
        intel_rules = BattleIntelRules()
        avoid_modal_slots: set[int] = set()
        scrolled_intel_this_run = False
        last_thought_sig = ""

        while not self._stop_ev.is_set():
            if self._pause_ev.is_set():
                self._stop_ev.wait(0.25)
                continue

            hwnd = self.hwnd_provider()
            if not hwnd:
                self._last_screen = "no_window"
                self._emit_status()
                self._stop_ev.wait(self.config.interval_sec)
                continue

            try:
                bgra = _capture_hwnd_bgra(hwnd)
                if bgra is None:
                    self._stop_ev.wait(self.config.interval_sec)
                    continue
                norm = cv2.resize(bgra[:, :, :3], (1280, 720), interpolation=cv2.INTER_AREA)
                boxes = ocr.read_boxes(norm)
                if self.config.mode == "bloodtithe":
                    bt_state = sense_bloodtithe_state(boxes, bt_state)
                # Stage 1 (PERCEIVE) & Stage 2 (EVALUATE) — single non-overlapping decision flow
                joined_now = " | ".join(t.strip().lower() for _, t, _ in boxes if t.strip())
                is_intel_modal = "battle intel" in joined_now and any(
                    k in joined_now for k in ("mental", "reality", "counter", "summon", "heal", "phase")
                )
                if is_intel_modal:
                    intel_rules = parse_battle_intel_rules(joined_now)

                decision = classify_screen_and_decide(
                    boxes,
                    self.config,
                    self._runs_done,
                    safety_guard=self.safety_guard,
                    battle_ai=self.battle_ai,
                    norm_bgr=norm,
                    pending_target_side=pending_target_side,
                    bloodtithe_state=bt_state,
                    intel_rules=intel_rules,
                    avoid_modal_slots=avoid_modal_slots,
                )

                if decision.screen_state != "combat_target":
                    avoid_modal_slots.clear()

                # Only scroll Battle Intel if clipped text is open and not yet scrolled this battle
                if is_intel_modal and not scrolled_intel_this_run and needs_scroll_to_read_more(boxes):
                    decision = AutoPlayDecision(
                        "curiosity_scroll",
                        "drag",
                        target_xy=(640, 490),
                        drag_to_xy=(640, 230),
                        label="Scroll-Intel",
                        reason="Cuộn xuống đọc hết chữ bị khuất trong Battle Intel",
                    )
                    scrolled_intel_this_run = True

                # If we just clicked a card and the hand bar didn't change, try target clicks or rotate card slot
                cur_hand_crop = norm[550:690, 420:980]
                hand_unchanged = (
                    prev_hand_crop is not None
                    and frame_diff_ratio(prev_hand_crop, cur_hand_crop) < 0.025
                )
                if not hand_unchanged:
                    target_retry_idx = 0
                    card_stuck_count = 0

                if (
                    pending_target_side is not None
                    and decision.screen_state == "combat"
                    and decision.label.startswith("CardSlot-")
                    and hand_unchanged
                ):
                    card_stuck_count += 1
                    if card_stuck_count >= 3 and last_card_label == decision.label:
                        # Rotate to a different card slot so we never loop forever on one unplayable slot
                        alt_idx = (card_stuck_count % 4)
                        alt_xy = DEFAULT_CARD_SLOTS_1280[alt_idx]
                        decision = AutoPlayDecision(
                            "combat",
                            "click",
                            target_xy=alt_xy,
                            label=f"CardSlot-{alt_idx + 1}",
                            reason=f"Đổi sang thẻ #{alt_idx + 1} (tránh kẹt {last_card_label})",
                            target_hint="enemy",
                        )
                    else:
                        use_ally = (pending_target_side == "ally") ^ (target_retry_idx >= 3)
                        pts = ALLY_TARGET_POINTS_1280 if use_ally else ENEMY_TARGET_POINTS_1280
                        txy = pts[target_retry_idx % len(pts)]
                        side_lbl = "ally" if use_ally else "enemy"
                        decision = AutoPlayDecision(
                            "combat_target",
                            "click",
                            target_xy=txy,
                            label=f"Target-{side_lbl}",
                            reason=f"Thẻ chưa tiêu thụ — chọn mục tiêu #{(target_retry_idx % len(pts)) + 1}",
                        )
                        target_retry_idx += 1

                # Online neural brain feedback: reward +1.0 if screen/hand changed, 0.0 if stuck
                cur_full_small = cv2.resize(norm, (320, 180), interpolation=cv2.INTER_AREA)
                board_changed = prev_full_small is not None and frame_diff_ratio(prev_full_small, cur_full_small) >= 0.02
                if last_action_feat is not None and prev_full_small is not None:
                    self.brain.update_feedback(last_action_feat, reward=1.0 if board_changed else 0.0)
                    last_action_feat = None
                if prev_full_small is not None and not board_changed:
                    stuck_clicks += 1
                else:
                    stuck_clicks = 0

                # Count a completed run once when entering victory/success from non-result screen
                if decision.screen_state in ("victory", "success") and prev_screen not in ("victory", "success"):
                    self._runs_done += 1
                    bt_state = BloodtitheState()
                    intel_rules = BattleIntelRules()
                    avoid_modal_slots.clear()
                    scrolled_intel_this_run = False
                prev_screen = decision.screen_state
                self._last_screen = decision.screen_state

                # Auto-capture unique victory/defeat/success/combat_choice screens into dataset
                if self.config.auto_collect_dataset and decision.screen_state in (
                    "victory",
                    "defeat",
                    "success",
                    "combat_choice",
                ):
                    saved_p = auto_capture_unique_screen(norm, decision.screen_state)
                    if saved_p is not None:
                        self._emit_log(
                            "INFO",
                            f"Auto-Dataset: đã lưu mẫu mới '{decision.screen_state}' -> {saved_p.name}",
                        )

                if decision.screen_state in ("unknown", "battling_anim"):
                    unknown_streak += 1
                else:
                    unknown_streak = 0

                # Fast ROI Crop Matcher (<5ms) & QTE Handler during battling_anim / unknown
                # Note: Do NOT require stuck_clicks >= 3 for QTE sigils because glowing particle VFX flicker!
                if decision.screen_state in ("unknown", "battling_anim"):
                    from .roi_crop_matcher import match_or_save_unknown_crop

                    should_save = unknown_streak >= 3
                    matched_lbl, crop_xy, saved_crop = match_or_save_unknown_crop(
                        norm, save_unknown=should_save
                    )
                    if saved_crop is not None:
                        self._emit_log("INFO", f"Auto-Dataset: đã crop nút lạ -> unknown_crops/{saved_crop.name}")
                    if matched_lbl is not None and crop_xy is not None:
                        decision = AutoPlayDecision(
                            "known_crop",
                            "click",
                            target_xy=crop_xy,
                            label=f"Crop-{matched_lbl}",
                            reason=f"[ROI Crop] Nhận diện nút quen '{matched_lbl}' (<5ms)",
                        )
                        unknown_streak = 0
                        stuck_clicks = 0
                    elif should_save and crop_xy is not None:
                        risk = self.safety_guard.assess(
                            text="",
                            screen_type="unknown",
                            box_norm=[
                                max(0.0, crop_xy[0] / 1280.0 - 0.03),
                                max(0.0, crop_xy[1] / 720.0 - 0.03),
                                min(1.0, crop_xy[0] / 1280.0 + 0.03),
                                min(1.0, crop_xy[1] / 720.0 + 0.03),
                            ],
                        )
                        if risk.level != "forbidden":
                            decision = AutoPlayDecision(
                                "probe_salient",
                                "click",
                                target_xy=crop_xy,
                                label="Probe-UI",
                                reason="Mò nút/vòng sáng nổi bật khi kẹt frame lạ/QTE",
                            )
                            unknown_streak = 0
                            stuck_clicks = 0

                # Fallback to Gemini Vision VLM only when stuck on unknown/modal screens
                need_ai = (
                    (decision.screen_state == "unknown" and unknown_streak >= 2)
                    or stuck_clicks >= 2
                )
                if need_ai:
                    if self.config.use_vlm_fallback and os.environ.get("GEMINI_API_KEY", "").strip():
                        try:
                            from .vlm_providers import GeminiVisionProvider, load_dotenv_if_present

                            load_dotenv_if_present()
                            if vlm_provider is None:
                                vlm_provider = GeminiVisionProvider()
                            analysis = vlm_provider.analyze_screen(norm, [t for _, t, _ in boxes], [])
                            safe_hs = [
                                hs
                                for hs in analysis.hotspots
                                if self.safety_guard.assess(
                                    text=hs.label,
                                    semantic_role=hs.semantic_role,
                                    screen_type=analysis.screen_type,
                                    box_norm=list(hs.box_norm),
                                    analyzer_risk=hs.risk_level,
                                ).level
                                == "safe"
                            ]
                            if safe_hs:
                                hs = safe_hs[0]
                                cx = int(((hs.box_norm[0] + hs.box_norm[2]) / 2.0) * 1280)
                                cy = int(((hs.box_norm[1] + hs.box_norm[3]) / 2.0) * 720)
                                decision = AutoPlayDecision(
                                    "vlm_fallback",
                                    "click",
                                    target_xy=(cx, cy),
                                    label=hs.label or "VLM-Safe",
                                    reason=f"Gemini Vision gỡ kẹt ({analysis.screen_id})",
                                )
                                unknown_streak = 0
                                stuck_clicks = 0
                        except Exception as vlm_exc:
                            self._emit_log("WARN", f"VLM fallback lỗi: {vlm_exc}")

                if decision.action == "halt":
                    self._emit_status("SAFE_HALTED")
                    self._emit_log("ERROR", decision.reason)
                    break
                if decision.action == "done":
                    self._emit_status("IDLE")
                    self._emit_log("INFO", decision.reason)
                    break

                thought_sig = f"{decision.screen_state}:{decision.action}:{decision.label}:{decision.target_xy}"
                if thought_sig != last_thought_sig or decision.action in ("click", "drag"):
                    self._emit_thought(
                        build_pre_action_thought(
                            decision,
                            norm,
                            boxes,
                            bt_state=bt_state if self.config.mode == "bloodtithe" else None,
                            intel_rules=intel_rules,
                        )
                    )
                    last_thought_sig = thought_sig

                if decision.action in ("click", "drag") and decision.target_xy is not None:
                    now = time.monotonic()
                    if now - last_click_ts >= 1.4:
                        nx, ny = decision.target_xy
                        tag = "DRY-RUN" if self.config.dry_run else "LIVE"
                        geom = get_window_geometry(hwnd) if not self.config.dry_run else None
                        origin = (geom.client_left, geom.client_top) if geom else (0, 0)
                        csize = (geom.client_width, geom.client_height) if geom else (1280, 720)

                        if decision.action == "drag" and decision.drag_to_xy is not None:
                            dx, dy = decision.drag_to_xy
                            ctrl.drag(
                                nx,
                                ny,
                                dx,
                                dy,
                                target=decision.label,
                                hwnd=hwnd if not self.config.dry_run else None,
                                client_origin=origin,
                                client_size=csize,
                            )
                            self._emit_log(
                                "INFO",
                                f"[{tag}] {decision.screen_state}: drag '{decision.label}' ({nx},{ny})->({dx},{dy}) — {decision.reason}",
                            )
                        else:
                            ctrl.click(
                                nx,
                                ny,
                                target=decision.label,
                                hwnd=hwnd if not self.config.dry_run else None,
                                client_origin=origin,
                                client_size=csize,
                            )
                            self._emit_log(
                                "INFO",
                                f"[{tag}] {decision.screen_state}: click '{decision.label}' @ ({nx}, {ny}) — {decision.reason}",
                            )
                        last_click_ts = now
                        prev_full_small = cur_full_small
                        feat = np.zeros(FEATURE_DIM, dtype=np.float32)
                        feat[0] = 1.0 if decision.label.startswith("CardSlot-") else 0.0
                        feat[1] = 1.0 if decision.screen_state == "combat_target" else 0.0
                        feat[14] = min(1.0, card_stuck_count / 3.0)
                        feat[23] = 1.0
                        last_action_feat = feat
                        if self.config.mode == "bloodtithe":
                            if "kích buff" in decision.reason.lower() or "buff" in decision.reason.lower():
                                bt_state.buff_ready = True
                            elif "golden burst" in decision.reason.lower():
                                bt_state.bloodtithe_points = 0
                                bt_state.buff_ready = False
                        if decision.label.startswith("Target-ally-"):
                            try:
                                avoid_modal_slots.add(int(decision.label.rsplit("-", 1)[-1]) - 1)
                            except ValueError:
                                pass
                        if decision.label.startswith("CardSlot-"):
                            pending_target_side = decision.target_hint or "enemy"
                            last_card_label = decision.label
                            prev_hand_crop = cur_hand_crop.copy()
                        else:
                            pending_target_side = None
                            if decision.screen_state != "combat_target":
                                prev_hand_crop = None

                self._emit_status()
            except Exception as exc:
                self._emit_log("WARN", f"Auto Play tick error: {exc}")

            self._stop_ev.wait(self.config.interval_sec)

        if self._status == "RUNNING":
            self._emit_status("IDLE")

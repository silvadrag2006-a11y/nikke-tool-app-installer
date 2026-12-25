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
from .card_vision import detect_hand_cards, estimate_team_hp_ratio, is_auto_active, slot_center_xy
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
ENEMY_TARGET_POINTS_1280: tuple[tuple[int, int], ...] = ((380, 320), (500, 300), (260, 340))
ALLY_TARGET_POINTS_1280: tuple[tuple[int, int], ...] = ((540, 365), (350, 365), (730, 365), (920, 365))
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
    mode: str = "smart_battle"  # smart_battle | bloodtithe | ai_ollama | auto_replay_only
    max_runs: int = 5
    interval_sec: float = 1.2
    dry_run: bool = True
    auto_replay: bool = True
    stop_on_defeat: bool = True
    stop_on_currency_guard: bool = True
    use_vlm_fallback: bool = True
    use_local_ai: bool = True
    local_ai_model: str = "r1999-bot"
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


def ask_local_ollama_action(
    boxes: list[OcrBox],
    model_name: str = "r1999-bot",
    safety_guard: SafetyGuard | None = None,
    bt_state: BloodtitheState | None = None,
    base_url: str = "http://127.0.0.1:11434",
    timeout_sec: float = 45.0,
) -> AutoPlayDecision | None:
    """Ask local Ollama (`r1999-bot`) for a safe click decision when stuck on an unknown screen."""
    from .vlm_providers import parse_json_object, urlopen_json_with_retry

    ocr_items = []
    for bbox, txt, _sc in boxes[:20]:
        c = _box_center(bbox)
        if c and txt.strip():
            ocr_items.append({"text": txt.strip(), "xy": list(c)})
    if not ocr_items:
        return None

    bt_info = f"Bloodtithe {bt_state.bloodtithe_points}/{bt_state.max_bloodtithe}" if bt_state else ""
    prompt = (
        "Reverse: 1999 screen. Pick ONE real OCR element from the list below to click "
        "(NEVER click Clear Drop, Unilog, Shop, Purchase). "
        f"{bt_info}\nElements (1280x720): {json.dumps(ocr_items, ensure_ascii=False)}\n"
        'Reply ONLY with JSON using the exact text & xy from Elements, keys: action ("click" or "wait"), x, y, label, reason.'
    )
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_predict": 90, "num_ctx": 1024},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urlopen_json_with_retry(req, timeout_sec=timeout_sec, max_retries=1)
    raw_txt = str((resp.get("message") or {}).get("content", ""))
    obj = parse_json_object(raw_txt)
    if str(obj.get("action", "")).lower() != "click":
        return None
    x = max(0, min(1279, int(obj.get("x", 640))))
    y = max(0, min(719, int(obj.get("y", 360))))
    label = str(obj.get("label", "")).strip()
    reason = str(obj.get("reason", "")).strip()
    if label.lower() in ("", "btn", "button") and reason.lower() in ("", "why"):
        return None
    label = label or "Ollama-Safe"
    reason = reason or "r1999-bot chọn"

    if safety_guard is not None:
        risk = safety_guard.assess(
            text=label,
            screen_type="unknown",
            box_norm=[max(0.0, x / 1280.0 - 0.03), max(0.0, y / 720.0 - 0.03), min(1.0, x / 1280.0 + 0.03), min(1.0, y / 720.0 + 0.03)],
        )
        if risk.level == "forbidden":
            return None

    return AutoPlayDecision(
        "local_ai_fallback",
        "click",
        target_xy=(x, y),
        label=label,
        reason=f"[{model_name}] {reason}",
    )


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
    m_round = re.search(r"round\s*(\d+)", joined)
    if m_round:
        r_val = int(m_round.group(1))
        if r_val != st.round_num:
            st.round_num = r_val
    m_gauge = re.search(r"\b(\d{1,3})\s*/\s*(\d{2,3})\b", joined)
    if m_gauge:
        cur_bt = int(m_gauge.group(1))
        max_bt = int(m_gauge.group(2))
        if max_bt >= 50 and cur_bt <= max_bt:
            st.bloodtithe_points = cur_bt
            st.max_bloodtithe = max_bt
    elif "bloodtithe" in joined or "chalice" in joined:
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
    if "defeat" in joined or "battle failed" in joined:
        if config.stop_on_defeat:
            return AutoPlayDecision("defeat", "halt", reason="Trận đấu thất bại (Defeat).")
        hit = _find_keyword_box(boxes, ("tap to continue", "continue", "confirm", "return"))
        if hit:
            return AutoPlayDecision("defeat", "click", hit[1], hit[0], "Thoát màn hình Defeat")

    # 3. Victory / Battle Result screen
    if "victory" in joined or "battle again" in joined or "replay" in joined:
        if not config.auto_replay or runs_done >= config.max_runs:
            hit_done = _find_keyword_box(boxes, ("tap to continue", "confirm", "return", "back"))
            if runs_done >= config.max_runs:
                return AutoPlayDecision(
                    "victory",
                    "done",
                    reason=f"Hoàn thành đủ {runs_done}/{config.max_runs} lượt farm.",
                )
            if hit_done:
                return AutoPlayDecision("victory", "click", hit_done[1], hit_done[0], "Hoàn tất lượt đánh")
            return AutoPlayDecision("victory", "done", reason="Đã xong trận (auto_replay tắt).")

        hit_replay = _find_keyword_box(boxes, ("replay", "battle again", "try again"), min_y=450)
        if hit_replay:
            return AutoPlayDecision(
                "victory",
                "click",
                hit_replay[1],
                hit_replay[0],
                f"Lặp lại ải ({runs_done}/{config.max_runs})",
            )
        hit_cont = _find_keyword_box(boxes, ("tap to continue", "continue", "confirm"))
        if hit_cont:
            return AutoPlayDecision("victory", "click", hit_cont[1], hit_cont[0], "Qua màn kết quả")

    # 4. Stage Prep screen (Start / Action)
    if any(k in joined for k in ("start", "enter", "action")) and any(
        k in joined for k in ("cost", "recommend", "insight", "enemy", "episode", "stage")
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

    # 5. Combat target-selection prompt (e.g. single-target buff/heal/attack)
    if any(tp in joined for tp in TARGET_PROMPT_KEYWORDS):
        side = pending_target_side or "enemy"
        xy = ALLY_TARGET_POINTS_1280[0] if side == "ally" else ENEMY_TARGET_POINTS_1280[0]
        return AutoPlayDecision(
            "combat_target",
            "click",
            target_xy=xy,
            label=f"Target-{side}",
            reason=f"Chọn mục tiêu ({side}) cho chiêu vừa bấm",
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

    # 5c. Pure Ollama AI mode (`ai_ollama`)
    if config.mode == "ai_ollama":
        return AutoPlayDecision("ai_turn", "wait", reason="Chuyển sang r1999-bot (Ollama) quyết định")

    # 6. Combat screen (match `Round 1/3`, `Round: 1/20`, `Wave: 1/1`, `Battle Intel`, or card bar HUD)
    if (
        re.search(r"\bround\s*:?\s*\d", joined)
        or "battle intel" in joined
        or "enemy actions" in joined
        or any(k in joined for k in ("auto", "moxie", "ap"))
    ):
        if config.mode != "bloodtithe":
            hit_auto = _find_keyword_box(boxes, ("auto",), max_y=140)
            if hit_auto and "manual" not in joined and hit_auto[1][0] >= 900:
                if norm_bgr is not None and is_auto_active(norm_bgr, hit_auto[2]):
                    return AutoPlayDecision("combat", "wait", reason="Auto in-game đang BẬT — chờ hết lượt")
                return AutoPlayDecision("combat", "click", hit_auto[1], "Auto", "Bật Auto in-game")

        if config.mode in ("smart_battle", "bloodtithe"):
            ai = battle_ai or CardBattleAI()
            hand = detect_hand_cards(norm_bgr) if norm_bgr is not None else []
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
                t_hint = "ally" if chosen_card and chosen_card.card_type in ("heal", "buff") else "enemy"
                xy = slot_center_xy(slot) if norm_bgr is not None else DEFAULT_CARD_SLOTS_1280[min(slot, len(DEFAULT_CARD_SLOTS_1280) - 1)]
                return AutoPlayDecision(
                    "combat",
                    "click",
                    xy,
                    f"CardSlot-{slot + 1}",
                    act.reason,
                    target_hint=t_hint,
                )
        return AutoPlayDecision("combat", "wait", reason="Đang trong trận, chờ lượt kế")

    # 6. Generic reward / continue popup
    hit_popup = _find_keyword_box(boxes, ("tap to continue", "confirm", "claim", "obtain"))
    if hit_popup:
        return AutoPlayDecision("popup_reward", "click", hit_popup[1], hit_popup[0], "Đóng popup nhận thưởng")

    return AutoPlayDecision("unknown", "wait", reason="Chưa nhận diện màn hình thao tác")


class Reverse1999AutoPlayer:
    """Background Auto-Play controller bound to an embedded or active Reverse: 1999 window."""

    def __init__(
        self,
        game_dir: Path,
        hwnd_provider: Callable[[], int | None],
        on_log: Callable[[str, str], None] | None = None,
        on_status: Callable[[dict[str, Any]], None] | None = None,
        on_cursor: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.game_dir = Path(game_dir)
        self.hwnd_provider = hwnd_provider
        self.on_log = on_log
        self.on_status = on_status
        self.on_cursor = on_cursor

        self.config = AutoPlayConfig()
        self.safety_guard = SafetyGuard.from_file(self.game_dir / "safety_policy.json")
        self.battle_ai = CardBattleAI()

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
        pending_target_side: str | None = None
        target_retry_idx = 0
        unknown_streak = 0
        stuck_clicks = 0
        vlm_provider: Any = None
        bt_state = BloodtitheState()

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
                decision = classify_screen_and_decide(
                    boxes,
                    self.config,
                    self._runs_done,
                    safety_guard=self.safety_guard,
                    battle_ai=self.battle_ai,
                    norm_bgr=norm,
                    pending_target_side=pending_target_side,
                    bloodtithe_state=bt_state,
                )

                # If we just clicked a card and the hand bar didn't change, the game is likely waiting for a target click
                cur_hand_crop = norm[550:690, 420:980]
                if (
                    pending_target_side is not None
                    and decision.screen_state == "combat"
                    and decision.label.startswith("CardSlot-")
                    and prev_hand_crop is not None
                    and frame_diff_ratio(prev_hand_crop, cur_hand_crop) < 0.025
                ):
                    use_ally = (pending_target_side == "ally") ^ (target_retry_idx >= 3)
                    pts = ALLY_TARGET_POINTS_1280 if use_ally else ENEMY_TARGET_POINTS_1280
                    txy = pts[target_retry_idx % len(pts)]
                    side_lbl = "ally" if use_ally else "enemy"
                    decision = AutoPlayDecision(
                        "combat_target",
                        "click",
                        target_xy=txy,
                        label=f"Target-{side_lbl}",
                        reason="Thẻ chưa tiêu thụ — tự động chọn mục tiêu trên sân",
                    )
                    target_retry_idx += 1
                elif decision.screen_state != "combat_target":
                    target_retry_idx = 0

                # Detect if previous click didn't change the screen at all (stuck on an unknown modal)
                cur_full_small = cv2.resize(norm, (320, 180), interpolation=cv2.INTER_AREA)
                if prev_full_small is not None and frame_diff_ratio(prev_full_small, cur_full_small) < 0.02:
                    stuck_clicks += 1
                else:
                    stuck_clicks = 0

                # Count a completed run once when entering victory from non-victory
                if decision.screen_state == "victory" and prev_screen != "victory":
                    self._runs_done += 1
                    bt_state = BloodtitheState()
                prev_screen = decision.screen_state
                self._last_screen = decision.screen_state

                if decision.screen_state == "unknown":
                    unknown_streak += 1
                else:
                    unknown_streak = 0

                # Prioritize Local Ollama (`r1999-bot`) when in `ai_ollama` mode OR when stuck on any modal/unknown
                need_ai = (
                    decision.screen_state == "ai_turn"
                    or (decision.screen_state == "unknown" and unknown_streak >= 2)
                    or stuck_clicks >= 2
                )
                if need_ai:
                    resolved_by_ai = False
                    if self.config.use_local_ai:
                        try:
                            ai_dec = ask_local_ollama_action(
                                boxes,
                                model_name=self.config.local_ai_model,
                                safety_guard=self.safety_guard,
                                bt_state=bt_state,
                            )
                            if ai_dec is not None:
                                decision = ai_dec
                                unknown_streak = 0
                                stuck_clicks = 0
                                resolved_by_ai = True
                        except Exception as ai_exc:
                            self._emit_log("WARN", f"Local AI ({self.config.local_ai_model}) lỗi: {ai_exc}")

                    if not resolved_by_ai and self.config.use_vlm_fallback and os.environ.get("GEMINI_API_KEY", "").strip():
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
                        if self.config.mode == "bloodtithe":
                            if "kích buff" in decision.reason.lower() or "buff" in decision.reason.lower():
                                bt_state.buff_ready = True
                            elif "golden burst" in decision.reason.lower():
                                bt_state.bloodtithe_points = 0
                                bt_state.buff_ready = False
                        if decision.label.startswith("CardSlot-"):
                            pending_target_side = decision.target_hint or "enemy"
                            prev_hand_crop = cur_hand_crop.copy()
                        else:
                            pending_target_side = None
                            prev_hand_crop = None

                self._emit_status()
            except Exception as exc:
                self._emit_log("WARN", f"Auto Play tick error: {exc}")

            self._stop_ev.wait(self.config.interval_sec)

        if self._status == "RUNNING":
            self._emit_status("IDLE")

"""Advise (Bond Counseling) State Machine with RapidFuzz matching and safe fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rapidfuzz import fuzz

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class AdviseMatch:
    """Result of matching an OCR'd dialogue against advise_answers.json."""

    matched: bool
    nikke_id: str | None
    selected_option_index: int  # 0 or 1
    question_score: float
    answer_score: float
    expected_points: int


class AdviseMatcher:
    """Matches Nikke name + question + 2 options against data/advise_answers.json."""

    def __init__(self, db_data: dict[str, Any], fuzzy_min: float = 70.0) -> None:
        self.db_data = db_data
        self.fuzzy_min = fuzzy_min

    @classmethod
    def from_file(cls, db_path: Path, fuzzy_min: float = 70.0) -> "AdviseMatcher":
        with db_path.open("r", encoding="utf-8") as fh:
            return cls(json.load(fh), fuzzy_min=fuzzy_min)

    def _find_nikke_id(self, ocr_name: str) -> str | None:
        clean = ocr_name.strip().lower()
        if not clean:
            return None
        best_id: str | None = None
        best_score = 0.0
        for nid, info in self.db_data.get("nikkes", {}).items():
            disp = info.get("display_name", nid).lower()
            # Prefer exact/near-exact full display name so "Anis: Sparkling Summer" stays distinct from "Anis"
            score = float(fuzz.ratio(clean, disp))
            if score > best_score:
                best_score = score
                best_id = nid
        return best_id if best_score >= 70.0 else None

    def choose_option(
        self,
        ocr_nikke_name: str,
        ocr_question: str,
        option_a: str,
        option_b: str,
    ) -> AdviseMatch:
        """Return index 0 or 1 for the +120 answer, or fallback to index 0 (+60) if unknown."""
        nid = self._find_nikke_id(ocr_nikke_name)
        if not nid:
            return AdviseMatch(False, None, 0, 0.0, 0.0, 60)

        dialogues = self.db_data["nikkes"][nid].get("dialogues", [])
        best_dlg: dict[str, Any] | None = None
        best_q_score = 0.0
        q_lower = ocr_question.lower()

        for dlg in dialogues:
            candidates = [dlg["question"], *dlg.get("aliases", [])]
            score = max(float(fuzz.token_set_ratio(q_lower, c.lower())) for c in candidates)
            if score > best_q_score:
                best_q_score = score
                best_dlg = dlg

        if not best_dlg or best_q_score < self.fuzzy_min:
            return AdviseMatch(False, nid, 0, best_q_score, 0.0, 60)

        target_ans = best_dlg["best_answer"].lower()
        score_a = float(fuzz.token_set_ratio(option_a.lower(), target_ans))
        score_b = float(fuzz.token_set_ratio(option_b.lower(), target_ans))
        if score_a >= score_b:
            return AdviseMatch(True, nid, 0, best_q_score, score_a, int(best_dlg.get("points", 120)))
        return AdviseMatch(True, nid, 1, best_q_score, score_b, int(best_dlg.get("points", 120)))


@dataclass(frozen=True)
class AdviseScreenSnapshot:
    """Structured reading of the current Advise UI frame."""

    attempts_remaining: int
    options_visible: bool  # True only after typewriter animation finishes
    rank_up_visible: bool = False
    nikke_name: str = ""
    question_text: str = ""
    option_a_text: str = ""
    option_b_text: str = ""
    next_nikke_xy: tuple[int, int] | None = (420, 310)
    advise_btn_xy: tuple[int, int] = (980, 620)
    option_a_xy: tuple[int, int] = (640, 470)
    option_b_xy: tuple[int, int] = (640, 560)
    rank_up_dismiss_xy: tuple[int, int] = (200, 120)


class AdviseFSM(BaseStateMachine):
    """Automates daily Advise counseling with typewriter wait, Rank-Up handling & DB miss logging."""

    mode_name = "advise"

    def __init__(
        self,
        ctx: BotContext,
        matcher: AdviseMatcher,
        screen_reader: Callable[[np.ndarray], AdviseScreenSnapshot],
    ) -> None:
        super().__init__(ctx, initial_state="NIKKE_LIST")
        self.matcher = matcher
        self.screen_reader = screen_reader

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        snap = self.screen_reader(frame_bgr)

        if snap.rank_up_visible:
            # Dismiss Bond Rank-Up celebration at safe blank margin (avoid clicking Bond Story!)
            self.ctx.input_ctrl.click(
                *snap.rank_up_dismiss_xy,
                target="advise_rank_up_dismiss",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("NEXT_CHECK", MachineStatus.CONTINUE, "dismiss_rank_up")

        if state == "NIKKE_LIST":
            if snap.attempts_remaining <= 0 or snap.next_nikke_xy is None:
                return StateStepResult("ADVISE_DONE", MachineStatus.COMPLETED, "advise_exhausted")
            self.ctx.input_ctrl.click(
                *snap.next_nikke_xy,
                target="advise_select_nikke",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            self.ctx.input_ctrl.click(
                *snap.advise_btn_xy,
                target="advise_start_btn",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("ADVISE_DIALOGUE", MachineStatus.CONTINUE, "open_advise_dialogue")

        if state == "ADVISE_DIALOGUE":
            # Wait until both answer buttons appear (ensures typewriter text finished)
            if not snap.options_visible:
                return StateStepResult("ADVISE_DIALOGUE", MachineStatus.CONTINUE, "wait_typewriter")
            return StateStepResult("ANSWER_SELECT", MachineStatus.CONTINUE, "dialogue_ready")

        if state == "ANSWER_SELECT":
            match = self.matcher.choose_option(
                snap.nikke_name, snap.question_text, snap.option_a_text, snap.option_b_text
            )
            if not match.matched:
                self.ctx.incident_logger.log_incident(
                    mode=self.mode_name,
                    state=state,
                    error_code="ADVISE_DB_MISS",
                    severity="INFO",
                    frame_bgr=frame_bgr,
                    diagnostics={
                        "nikke_name": snap.nikke_name,
                        "question": snap.question_text,
                        "option_a": snap.option_a_text,
                        "option_b": snap.option_b_text,
                        "question_score": match.question_score,
                    },
                )
            chosen_xy = snap.option_a_xy if match.selected_option_index == 0 else snap.option_b_xy
            self.ctx.input_ctrl.click(
                *chosen_xy,
                target=f"advise_option_{match.selected_option_index}",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("NEXT_CHECK", MachineStatus.CONTINUE, f"select_option:{match.selected_option_index}")

        if state == "NEXT_CHECK":
            if snap.attempts_remaining <= 0:
                return StateStepResult("ADVISE_DONE", MachineStatus.COMPLETED, "advise_complete")
            return StateStepResult("NIKKE_LIST", MachineStatus.CONTINUE, "next_advise")

        return StateStepResult("ADVISE_DONE", MachineStatus.COMPLETED, "advise_done")

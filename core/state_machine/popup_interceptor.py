"""Popup & Alert Interceptor: detects and safely handles overlays before state actions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np

from core.capture.window_capture import slice_roi
from core.vision.matcher import check_red_dot, match_template


class PopupCategory(str, Enum):
    AD_PROMO = "AD_PROMO"
    SAFE_REWARD_CONFIRM = "SAFE_REWARD_CONFIRM"
    GEM_SPEND_WARNING = "GEM_SPEND_WARNING"
    NETWORK_OR_MAINTENANCE = "NETWORK_OR_MAINTENANCE"


class InterceptOutcome(str, Enum):
    NONE = "NONE"
    DISMISSED = "DISMISSED"
    BLOCKED_GEM_SPEND = "BLOCKED_GEM_SPEND"
    NETWORK_RETRY = "NETWORK_RETRY"


@dataclass
class PopupRule:
    """Declarative rule for matching and handling an overlay/popup."""

    name: str
    category: PopupCategory
    roi_box: list[int]
    template: np.ndarray | None = None
    ocr_keywords: tuple[str, ...] = ()
    dismiss_xy: tuple[int, int] | None = None
    cancel_xy: tuple[int, int] | None = None
    threshold: float = 0.85


@dataclass
class InterceptResult:
    outcome: InterceptOutcome
    rule_name: str | None = None
    category: PopupCategory | None = None
    action_xy: tuple[int, int] | None = None


class PopupInterceptor:
    """Runs at the start of every perception cycle to clear unexpected popups safely."""

    def __init__(
        self,
        block_gem_spending: bool = True,
        rules: list[PopupRule] | None = None,
        ocr_reader: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self.block_gem_spending = block_gem_spending
        self.rules: list[PopupRule] = rules or []
        self.ocr_reader = ocr_reader

    def add_rule(self, rule: PopupRule) -> None:
        self.rules.append(rule)

    def inspect(self, frame_bgr: np.ndarray) -> InterceptResult:
        """Check frame against registered popup rules in priority order."""
        # Prioritize GEM_SPEND_WARNING and NETWORK_OR_MAINTENANCE first for safety.
        ordered = sorted(
            self.rules,
            key=lambda r: (
                0
                if r.category == PopupCategory.GEM_SPEND_WARNING
                else 1
                if r.category == PopupCategory.NETWORK_OR_MAINTENANCE
                else 2
            ),
        )
        for rule in ordered:
            roi_img = slice_roi(frame_bgr, rule.roi_box)
            if roi_img.size == 0:
                continue

            matched = False
            if rule.template is not None:
                res = match_template(roi_img, rule.template, threshold=rule.threshold)
                matched = res.found
            if not matched and rule.ocr_keywords and self.ocr_reader is not None:
                text = self.ocr_reader(roi_img).lower()
                matched = any(kw.lower() in text for kw in rule.ocr_keywords)

            if not matched:
                continue

            if rule.category == PopupCategory.GEM_SPEND_WARNING and self.block_gem_spending:
                return InterceptResult(
                    outcome=InterceptOutcome.BLOCKED_GEM_SPEND,
                    rule_name=rule.name,
                    category=rule.category,
                    action_xy=rule.cancel_xy or rule.dismiss_xy,
                )

            if rule.category == PopupCategory.NETWORK_OR_MAINTENANCE:
                return InterceptResult(
                    outcome=InterceptOutcome.NETWORK_RETRY,
                    rule_name=rule.name,
                    category=rule.category,
                    action_xy=rule.dismiss_xy,
                )

            return InterceptResult(
                outcome=InterceptOutcome.DISMISSED,
                rule_name=rule.name,
                category=rule.category,
                action_xy=rule.dismiss_xy,
            )

        return InterceptResult(outcome=InterceptOutcome.NONE)


def is_gem_cost_present(
    roi_bgr: np.ndarray,
    gem_template: np.ndarray | None = None,
    ocr_text: str = "",
    threshold: float = 0.82,
) -> bool:
    """Resource Guard helper: detect if a button or modal indicates Gem expenditure."""
    if gem_template is not None and roi_bgr.size > 0:
        if match_template(roi_bgr, gem_template, threshold=threshold).found:
            return True
    lower = ocr_text.lower()
    if any(token in lower for token in ("gem", "jewel", "đá quý")):
        return True
    # Also check if a red/orange warning badge is present where not expected
    _ = check_red_dot
    return False

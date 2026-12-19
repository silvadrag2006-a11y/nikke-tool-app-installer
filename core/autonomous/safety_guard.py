"""Safety guard preventing the autonomous explorer from spending currency or damaging state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RiskAssessment:
    level: str  # safe | caution | forbidden
    reason: str
    allowed_for_explore: bool


class SafetyGuard:
    """Classifies hotspots and screens against a per-game safety_policy.json."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        policy = policy or {}
        self.default_unknown_risk: str = str(policy.get("default_unknown_risk", "caution"))
        self.block_caution_during_explore: bool = bool(
            policy.get("block_caution_during_explore", True)
        )
        self.forbidden_keywords: tuple[str, ...] = tuple(
            k.strip().lower() for k in policy.get("forbidden_keywords", []) if k.strip()
        )
        self.caution_keywords: tuple[str, ...] = tuple(
            k.strip().lower() for k in policy.get("caution_keywords", []) if k.strip()
        )
        self.safe_keywords: tuple[str, ...] = tuple(
            k.strip().lower() for k in policy.get("safe_keywords", []) if k.strip()
        )
        self.forbidden_screen_types: set[str] = {
            s.strip().lower() for s in policy.get("forbidden_screen_types", []) if s.strip()
        }
        self.forbidden_roi_zones: list[dict[str, Any]] = list(
            policy.get("forbidden_roi_zones", [])
        )

    @classmethod
    def from_file(cls, policy_path: Path) -> SafetyGuard:
        policy_path = Path(policy_path)
        if not policy_path.exists():
            return cls()
        data = json.loads(policy_path.read_text(encoding="utf-8-sig"))
        return cls(data)

    @staticmethod
    def _point_in_box(px: float, py: float, box_norm: list[float]) -> bool:
        if len(box_norm) != 4:
            return False
        x1, y1, x2, y2 = box_norm
        return x1 <= px <= x2 and y1 <= py <= y2

    def is_screen_forbidden(self, screen_type: str) -> bool:
        return screen_type.strip().lower() in self.forbidden_screen_types

    def assess(
        self,
        text: str = "",
        semantic_role: str = "",
        screen_type: str = "",
        box_norm: list[float] | None = None,
        analyzer_risk: str = "",
        allow_caution: bool = False,
    ) -> RiskAssessment:
        """Assess risk level of interacting with a hotspot."""
        if self.is_screen_forbidden(screen_type):
            return RiskAssessment(
                level="forbidden",
                reason=f"screen_type '{screen_type}' is forbidden",
                allowed_for_explore=False,
            )

        if box_norm and len(box_norm) == 4:
            cx = (box_norm[0] + box_norm[2]) / 2.0
            cy = (box_norm[1] + box_norm[3]) / 2.0
            cur_screen = screen_type.strip().lower()
            for zone in self.forbidden_roi_zones:
                only = str(zone.get("screen_only", "")).strip().lower()
                if only and only != cur_screen:
                    continue
                if self._point_in_box(cx, cy, zone.get("box_norm", [])):
                    return RiskAssessment(
                        level="forbidden",
                        reason=f"inside forbidden zone '{zone.get('name', 'unnamed')}'",
                        allowed_for_explore=False,
                    )

        haystack = f"{text} {semantic_role}".strip().lower()

        for kw in self.forbidden_keywords:
            if kw in haystack:
                return RiskAssessment(
                    level="forbidden",
                    reason=f"matched forbidden keyword '{kw}'",
                    allowed_for_explore=False,
                )

        if analyzer_risk.strip().lower() == "forbidden":
            return RiskAssessment(
                level="forbidden",
                reason="analyzer classified hotspot as forbidden",
                allowed_for_explore=False,
            )

        # Never auto-confirm generic popups (e.g. "Exit game?" / "Return to title?").
        if screen_type.strip().lower() in ("popup", "notice_popup") and "confirm" in haystack:
            return RiskAssessment(
                level="forbidden",
                reason="never auto-click 'confirm' on popup/notice_popup",
                allowed_for_explore=False,
            )

        for kw in self.caution_keywords:
            if kw in haystack:
                allowed = allow_caution or not self.block_caution_during_explore
                return RiskAssessment(
                    level="caution",
                    reason=f"matched caution keyword '{kw}'",
                    allowed_for_explore=allowed,
                )

        if analyzer_risk.strip().lower() == "caution":
            allowed = allow_caution or not self.block_caution_during_explore
            return RiskAssessment(
                level="caution",
                reason="analyzer classified hotspot as caution",
                allowed_for_explore=allowed,
            )

        for kw in self.safe_keywords:
            if kw in haystack:
                return RiskAssessment(
                    level="safe",
                    reason=f"matched safe keyword '{kw}'",
                    allowed_for_explore=True,
                )

        if analyzer_risk.strip().lower() == "safe":
            return RiskAssessment(
                level="safe",
                reason="analyzer classified hotspot as safe",
                allowed_for_explore=True,
            )

        level = self.default_unknown_risk
        allowed = (level == "safe") or (
            level == "caution" and (allow_caution or not self.block_caution_during_explore)
        )
        return RiskAssessment(
            level=level,
            reason=f"default unknown risk '{level}'",
            allowed_for_explore=allowed,
        )

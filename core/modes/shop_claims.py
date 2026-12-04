"""Shop (Free / Credit Allowlist / Gem-Blocked) and Friend/Missions Batch Claims FSMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from core.state_machine.base import BaseStateMachine, BotContext, MachineStatus, StateStepResult


@dataclass(frozen=True)
class ShopItemCard:
    """Parsed shop item card."""

    item_id: str
    currency: str  # "free", "credit", "gem", "event_token"
    price: int
    sold_out: bool
    click_xy: tuple[int, int]


def is_shop_item_allowed(
    item: ShopItemCard,
    credit_allowlist: set[str] | None = None,
    gem_allowlist: set[str] | None = None,
    block_gem_spending: bool = True,
    current_credits: int | None = None,
    min_credit_reserve: int = 100_000,
) -> tuple[bool, str]:
    """Evaluate whether a shop item can be safely purchased under current rules."""
    if item.sold_out:
        return False, "sold_out"

    curr = item.currency.lower()
    if curr == "free" or item.price == 0:
        return True, "free_item"

    if curr == "gem":
        if block_gem_spending:
            return False, "blocked_gem_spending"
        if gem_allowlist and item.item_id in gem_allowlist:
            return True, "gem_allowlist"
        return False, "gem_not_in_allowlist"

    if curr == "credit":
        if credit_allowlist and item.item_id not in credit_allowlist:
            return False, "credit_not_in_allowlist"
        if current_credits is not None and (current_credits - item.price) < min_credit_reserve:
            return False, "below_credit_reserve"
        return True, "credit_allowed"

    return False, f"unsupported_currency:{curr}"


class ShopFSM(BaseStateMachine):
    """Buys daily Free items and allowlisted Credit items while strictly guarding Gems."""

    mode_name = "shop"

    def __init__(
        self,
        ctx: BotContext,
        item_scanner: Callable[[np.ndarray], list[ShopItemCard]],
        modal_currency_reader: Callable[[np.ndarray], str] | None = None,
        credit_allowlist: set[str] | None = None,
        gem_allowlist: set[str] | None = None,
    ) -> None:
        super().__init__(ctx, initial_state="SCAN_ITEMS")
        self.item_scanner = item_scanner
        self.modal_currency_reader = modal_currency_reader
        self.credit_allowlist = credit_allowlist or set()
        self.gem_allowlist = gem_allowlist or set()
        self._pending_item: ShopItemCard | None = None
        self._visited_ids: set[str] = set()

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        block_gems = bool(self.ctx.settings.get("safety", {}).get("block_gem_spending", True))

        if state == "SCAN_ITEMS":
            cards = self.item_scanner(frame_bgr)
            for card in cards:
                if card.item_id in self._visited_ids:
                    continue
                allowed, _ = is_shop_item_allowed(
                    card,
                    credit_allowlist=self.credit_allowlist,
                    gem_allowlist=self.gem_allowlist,
                    block_gem_spending=block_gems,
                )
                self._visited_ids.add(card.item_id)
                if allowed:
                    self._pending_item = card
                    self.ctx.input_ctrl.click(
                        *card.click_xy,
                        target=f"shop_item_{card.item_id}",
                        hwnd=self.ctx.hwnd,
                        client_origin=self.ctx.client_origin,
                        client_size=self.ctx.client_size,
                    )
                    return StateStepResult("PURCHASE_CONFIRM", MachineStatus.CONTINUE, f"open_item:{card.item_id}")

            return StateStepResult("SHOP_DONE", MachineStatus.COMPLETED, "shop_scan_complete")

        if state == "PURCHASE_CONFIRM":
            # Double-check currency on confirmation modal before clicking Buy!
            if self.modal_currency_reader is not None:
                modal_curr = self.modal_currency_reader(frame_bgr).lower()
                if modal_curr == "gem" and block_gems:
                    cancel_xy = (480, 520)
                    self.ctx.input_ctrl.click(
                        *cancel_xy,
                        target="shop_cancel_gem_modal",
                        hwnd=self.ctx.hwnd,
                        client_origin=self.ctx.client_origin,
                        client_size=self.ctx.client_size,
                    )
                    self.ctx.incident_logger.log_incident(
                        mode=self.mode_name,
                        state=state,
                        error_code="SHOP_MODAL_GEM_DETECTED",
                        severity="WARNING",
                        frame_bgr=frame_bgr,
                        diagnostics={"item_id": self._pending_item.item_id if self._pending_item else None},
                    )
                    self._pending_item = None
                    return StateStepResult("SCAN_ITEMS", MachineStatus.CONTINUE, "cancel_gem_modal")

            buy_xy = (780, 520)
            self.ctx.input_ctrl.click(
                *buy_xy,
                target="shop_confirm_purchase",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            self._pending_item = None
            return StateStepResult("SCAN_ITEMS", MachineStatus.CONTINUE, "confirm_purchase")

        return StateStepResult("SHOP_DONE", MachineStatus.COMPLETED, "shop_done")


class ClaimsFSM(BaseStateMachine):
    """Batch-claims Friend Points and Daily/Weekly/Pass missions at end of session."""

    mode_name = "claims"

    def __init__(self, ctx: BotContext) -> None:
        super().__init__(ctx, initial_state="FRIEND_POINTS")

    def handle_state(self, state: str, frame_bgr: np.ndarray) -> StateStepResult:
        _ = frame_bgr
        if state == "FRIEND_POINTS":
            self.ctx.input_ctrl.click(
                900,
                600,
                target="friends_send_receive_all",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("MISSION_BATCH_CLAIM", MachineStatus.CONTINUE, "friend_points_claimed")

        if state == "MISSION_BATCH_CLAIM":
            self.ctx.input_ctrl.click(
                1040,
                630,
                target="missions_claim_all",
                hwnd=self.ctx.hwnd,
                client_origin=self.ctx.client_origin,
                client_size=self.ctx.client_size,
            )
            return StateStepResult("CLAIMS_DONE", MachineStatus.COMPLETED, "missions_batch_claimed")

        return StateStepResult("CLAIMS_DONE", MachineStatus.COMPLETED, "claims_done")

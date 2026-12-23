"""Authoritative Deriv contract settlement polling and open portfolio reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.deriv.authentication import DerivAuthenticator
from src.utils.logger import get_logger, redact_sensitive

logger = get_logger("deriv.settlement")


@dataclass(frozen=True)
class ContractSettlement:
    contract_id: str
    finished: bool
    settlement_status: str  # OPEN | WIN | LOSS | REFUNDED | VOID
    profit: float
    sell_price: float
    entry_spot: Optional[float]
    exit_spot: Optional[float]
    actual_entry_timestamp: Optional[datetime]
    actual_expiry_timestamp: Optional[datetime]
    settled_at_utc: Optional[datetime]


class DerivSettlementTracker:
    """Queries Deriv `proposal_open_contract` so trade outcomes come strictly from Deriv settlements."""

    def __init__(self, authenticator: DerivAuthenticator):
        self.auth = authenticator

    async def check_contracts(self, contract_ids: List[str]) -> Dict[str, ContractSettlement]:
        if not contract_ids:
            return {}
        if not self.auth.verified:
            await self.auth.verify_demo_account(strict=False)
        if not self.auth.verified:
            return {}

        ws_url = await self.auth.mint_otp_ws_url()
        results: Dict[str, ContractSettlement] = {}
        now_utc = datetime.now(timezone.utc)

        async with self.auth._ws_connect_fn(ws_url, open_timeout=self.auth.settings.ws_open_timeout_seconds) as ws:
            for cid in contract_ids:
                try:
                    msg = await self.auth.ws_rpc(
                        ws,
                        {"proposal_open_contract": 1, "contract_id": int(cid)},
                        expected_type="proposal_open_contract",
                    )
                    if "error" in msg and msg["error"]:
                        logger.warning("Settlement check error for %s: %s", cid, msg["error"])
                        continue
                    c = msg.get("proposal_open_contract") or {}
                    raw_status = str(c.get("status") or "").lower()
                    finished = bool(c.get("is_expired")) or bool(c.get("is_sold")) or raw_status in (
                        "sold",
                        "won",
                        "lost",
                        "cancelled",
                        "void",
                    )
                    if not finished:
                        results[str(cid)] = ContractSettlement(
                            contract_id=str(cid),
                            finished=False,
                            settlement_status="OPEN",
                            profit=0.0,
                            sell_price=0.0,
                            entry_spot=float(c["entry_tick"]) if c.get("entry_tick") is not None else None,
                            exit_spot=None,
                            actual_entry_timestamp=(
                                datetime.fromtimestamp(float(c["date_start"]), tz=timezone.utc)
                                if c.get("date_start") is not None
                                else None
                            ),
                            actual_expiry_timestamp=(
                                datetime.fromtimestamp(float(c["date_expiry"]), tz=timezone.utc)
                                if c.get("date_expiry") is not None
                                else None
                            ),
                            settled_at_utc=None,
                        )
                        continue

                    profit = float(c.get("profit") or 0.0)
                    buy_price = float(c.get("buy_price") or 0.0)
                    sell_price = float(c.get("sell_price") or c.get("payout") or 0.0)
                    if raw_status in ("cancelled", "void"):
                        status = "VOID"
                    elif profit > 0:
                        status = "WIN"
                    elif profit < 0:
                        status = "LOSS"
                    elif buy_price > 0 and abs(sell_price - buy_price) < 1e-6:
                        status = "REFUNDED"
                    else:
                        status = "VOID"

                    results[str(cid)] = ContractSettlement(
                        contract_id=str(cid),
                        finished=True,
                        settlement_status=status,
                        profit=round(profit, 2),
                        sell_price=round(sell_price, 2),
                        entry_spot=float(c["entry_tick"]) if c.get("entry_tick") is not None else None,
                        exit_spot=float(c["exit_tick"]) if c.get("exit_tick") is not None else None,
                        actual_entry_timestamp=(
                            datetime.fromtimestamp(float(c["date_start"]), tz=timezone.utc)
                            if c.get("date_start") is not None
                            else None
                        ),
                        actual_expiry_timestamp=(
                            datetime.fromtimestamp(float(c["date_expiry"]), tz=timezone.utc)
                            if c.get("date_expiry") is not None
                            else None
                        ),
                        settled_at_utc=now_utc,
                    )
                except Exception as exc:
                    logger.warning("Failed checking contract %s: %s", cid, redact_sensitive(str(exc)))
        return results

    async def get_open_portfolio_ids(self) -> List[str]:
        if not self.auth.verified:
            return []
        ws_url = await self.auth.mint_otp_ws_url()
        async with self.auth._ws_connect_fn(ws_url, open_timeout=self.auth.settings.ws_open_timeout_seconds) as ws:
            msg = await self.auth.ws_rpc(ws, {"portfolio": 1}, expected_type="portfolio")
            contracts = ((msg.get("portfolio") or {}).get("contracts")) or []
            return [str(c.get("contract_id")) for c in contracts if c.get("contract_id")]


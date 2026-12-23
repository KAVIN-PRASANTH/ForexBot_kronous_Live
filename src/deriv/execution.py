"""Deriv demo contract purchase executor with lost-response portfolio reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Set

from src.deriv.authentication import DerivAuthenticator
from src.deriv.client import DerivAPIError
from src.deriv.proposals import DerivProposalService, ValidatedProposal
from src.utils.logger import get_logger, redact_sensitive

logger = get_logger("deriv.execution")


@dataclass(frozen=True)
class PurchaseReceipt:
    account_id: str
    currency: str
    contract_id: str
    proposal_id: str
    symbol: str
    contract_type: str
    direction: str
    duration: int
    duration_unit: str
    duration_seconds: int
    buy_price: float
    quoted_payout: float
    net_payout_rate: float
    actual_entry_price: Optional[float]
    actual_entry_timestamp: datetime
    actual_expiry_timestamp: datetime
    balance_after: Optional[float]
    recovered_after_timeout: bool = False


class DerivContractExecutor:
    """Executes verified demo contracts and reconciles lost buy responses before any retry."""

    def __init__(self, authenticator: DerivAuthenticator, proposals: DerivProposalService):
        self.auth = authenticator
        self.proposals = proposals

    async def _reconcile_lost_purchase(
        self,
        *,
        symbol: str,
        contract_type: str,
        stake: float,
        duration_seconds: int,
        attempt_started_utc: datetime,
        known_contract_ids: Set[str],
        proposal: ValidatedProposal,
    ) -> Optional[PurchaseReceipt]:
        """Inspect Deriv open portfolio if a `buy` response was lost or timed out."""
        try:
            ws_url = await self.auth.mint_otp_ws_url()
            async with self.auth._ws_connect_fn(
                ws_url, open_timeout=self.auth.settings.ws_open_timeout_seconds
            ) as ws:
                msg = await self.auth.ws_rpc(ws, {"portfolio": 1}, expected_type="portfolio")
                contracts = ((msg.get("portfolio") or {}).get("contracts")) or []
                for item in contracts:
                    cid = str(item.get("contract_id") or "")
                    if not cid or cid in known_contract_ids:
                        continue
                    if str(item.get("underlying_symbol") or item.get("symbol") or "") != symbol:
                        continue
                    if str(item.get("contract_type") or "") != contract_type:
                        continue
                    buy_price = float(item.get("buy_price") or 0.0)
                    if abs(buy_price - stake) > 0.05:
                        continue
                    start_epoch = item.get("date_start")
                    if start_epoch is not None:
                        start_dt = datetime.fromtimestamp(float(start_epoch), tz=timezone.utc)
                        if start_dt < attempt_started_utc - timedelta(seconds=10):
                            continue
                    else:
                        start_dt = attempt_started_utc
                    exp_epoch = item.get("expiry_time")
                    exp_dt = (
                        datetime.fromtimestamp(float(exp_epoch), tz=timezone.utc)
                        if exp_epoch is not None
                        else start_dt + timedelta(seconds=duration_seconds)
                    )
                    payout = float(item.get("payout") or proposal.payout)
                    logger.warning(
                        "Recovered unconfirmed Deriv demo contract #%s via portfolio reconciliation.", cid
                    )
                    return PurchaseReceipt(
                        account_id=proposal.account_id,
                        currency=proposal.currency,
                        contract_id=cid,
                        proposal_id=proposal.proposal_id,
                        symbol=symbol,
                        contract_type=contract_type,
                        direction="UP" if contract_type == "CALL" else "DOWN",
                        duration=proposal.duration,
                        duration_unit=proposal.duration_unit,
                        duration_seconds=duration_seconds,
                        buy_price=buy_price or proposal.ask_price,
                        quoted_payout=payout,
                        net_payout_rate=proposal.net_payout_rate,
                        actual_entry_price=proposal.spot,
                        actual_entry_timestamp=start_dt,
                        actual_expiry_timestamp=exp_dt,
                        balance_after=None,
                        recovered_after_timeout=True,
                    )
        except Exception as exc:
            logger.error("Portfolio reconciliation after buy timeout failed: %s", redact_sensitive(str(exc)))
        return None

    async def purchase_demo_contract(
        self,
        *,
        symbol: str,
        direction: str,
        stake: float,
        duration_seconds: int,
        known_contract_ids: Optional[Set[str]] = None,
        proposal_validator: Optional[Callable[[ValidatedProposal], None]] = None,
    ) -> PurchaseReceipt:
        acct = self.auth.assert_verified_demo()
        known_ids = set(known_contract_ids or set())
        ws_url = await self.auth.mint_otp_ws_url()
        deriv_sym = self.proposals.resolve_deriv_symbol(symbol)
        contract_type = "CALL" if direction.upper() in ("UP", "CALL") else "PUT"

        async with self.auth._ws_connect_fn(ws_url, open_timeout=self.auth.settings.ws_open_timeout_seconds) as ws:
            last_err: Optional[Exception] = None
            for attempt in range(2):
                proposal = await self.proposals.request_proposal_on_ws(
                    ws,
                    symbol=deriv_sym,
                    direction=direction,
                    stake=stake,
                    duration_seconds=duration_seconds,
                )
                if proposal_validator is not None:
                    proposal_validator(proposal)

                attempt_utc = datetime.now(timezone.utc)
                try:
                    b_msg = await self.auth.ws_rpc(
                        ws,
                        {"buy": proposal.proposal_id, "price": proposal.ask_price},
                        expected_type="buy",
                    )
                except (TimeoutError, ConnectionError, OSError) as exc:
                    recovered = await self._reconcile_lost_purchase(
                        symbol=deriv_sym,
                        contract_type=contract_type,
                        stake=proposal.ask_price,
                        duration_seconds=duration_seconds,
                        attempt_started_utc=attempt_utc,
                        known_contract_ids=known_ids,
                        proposal=proposal,
                    )
                    if recovered is not None:
                        return recovered
                    raise DerivAPIError(f"Buy response lost and not found in portfolio: {exc}") from exc

                if "error" in b_msg and b_msg["error"]:
                    err = b_msg["error"]
                    code = str(err.get("code", ""))
                    message = str(err.get("message", "Buy error"))
                    if attempt == 0 and (
                        code == "InvalidContractProposal" or "unknown contract proposal" in message.lower()
                    ):
                        last_err = DerivAPIError(message, code=code)
                        continue
                    raise DerivAPIError(f"Deriv buy failed ({code}): {message}", code=code)

                buy = b_msg.get("buy") or {}
                cid = str(buy.get("contract_id") or "")
                if not cid:
                    raise DerivAPIError("Deriv buy response missing contract_id.")

                start_epoch = buy.get("start_time")
                entry_dt = (
                    datetime.fromtimestamp(float(start_epoch), tz=timezone.utc)
                    if start_epoch is not None
                    else attempt_utc
                )
                expiry_dt = entry_dt + timedelta(seconds=int(duration_seconds))
                bal_after = float(buy["balance_after"]) if buy.get("balance_after") is not None else None
                if bal_after is not None:
                    self.auth.update_cached_balance(bal_after)

                buy_price = float(buy.get("buy_price") or proposal.ask_price)
                payout = float(buy.get("payout") or proposal.payout)
                entry_spot = float(buy["spot"]) if buy.get("spot") is not None else proposal.spot
                return PurchaseReceipt(
                    account_id=acct.account_id,
                    currency=acct.currency,
                    contract_id=cid,
                    proposal_id=proposal.proposal_id,
                    symbol=deriv_sym,
                    contract_type=contract_type,
                    direction="UP" if contract_type == "CALL" else "DOWN",
                    duration=proposal.duration,
                    duration_unit=proposal.duration_unit,
                    duration_seconds=int(duration_seconds),
                    buy_price=buy_price,
                    quoted_payout=payout,
                    net_payout_rate=round(((payout - buy_price) / buy_price), 4) if buy_price > 0 else proposal.net_payout_rate,
                    actual_entry_price=entry_spot,
                    actual_entry_timestamp=entry_dt,
                    actual_expiry_timestamp=expiry_dt,
                    balance_after=bal_after,
                    recovered_after_timeout=False,
                )

            raise last_err or DerivAPIError("Deriv demo purchase failed after proposal retry.")


"""Deriv contract duration validation and Rise/Fall proposal service."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from config.settings import Settings, get_settings
from src.deriv.authentication import DerivAuthenticator
from src.deriv.client import FRIENDLY_ALIASES, DerivAPIError, DerivWebSocketClient
from src.utils.logger import get_logger, redact_sensitive

logger = get_logger("deriv.proposals")

_DURATION_RE = re.compile(r"^(\d+)([smhd])$", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_deriv_duration_seconds(duration_str: str) -> Optional[int]:
    m = _DURATION_RE.match((duration_str or "").strip())
    if not m:
        return None
    return int(m.group(1)) * _UNIT_SECONDS[m.group(2).lower()]


def seconds_to_deriv_duration(seconds: int) -> Tuple[int, str]:
    secs = int(seconds)
    if secs < 15:
        raise ValueError("Deriv Rise/Fall duration must be at least 15 seconds.")
    if secs % 60 == 0:
        return secs // 60, "m"
    return secs, "s"


@dataclass(frozen=True)
class ValidatedProposal:
    account_id: str
    currency: str
    symbol: str
    contract_type: str
    duration: int
    duration_unit: str
    duration_seconds: int
    proposal_id: str
    ask_price: float
    payout: float
    net_payout_rate: float
    spot: Optional[float]
    longcode: Optional[str]


class DerivProposalService:
    """Validates symbol durations via `contracts_for` and requests live Deriv proposals."""

    def __init__(
        self,
        authenticator: DerivAuthenticator,
        *,
        public_client: Optional[DerivWebSocketClient] = None,
        settings: Optional[Settings] = None,
    ):
        self.auth = authenticator
        self.public_client = public_client
        self.settings = settings or authenticator.settings
        self._duration_bounds_cache: Dict[str, Tuple[int, int]] = {}

    @staticmethod
    def resolve_deriv_symbol(symbol: str) -> str:
        cleaned = symbol.strip()
        return FRIENDLY_ALIASES.get(cleaned.upper(), cleaned)

    async def get_intraday_duration_bounds(self, symbol: str) -> Optional[Tuple[int, int]]:
        deriv_sym = self.resolve_deriv_symbol(symbol)
        if deriv_sym in self._duration_bounds_cache:
            return self._duration_bounds_cache[deriv_sym]

        try:
            if self.public_client is not None and self.public_client.is_connected:
                resp = await self.public_client.request({"contracts_for": deriv_sym})
            else:
                async with self.auth._ws_connect_fn(
                    self.settings.deriv_ws_public_url,
                    open_timeout=self.settings.ws_open_timeout_seconds,
                ) as ws:
                    resp = await self.auth.ws_rpc(ws, {"contracts_for": deriv_sym}, expected_type="contracts_for")
        except Exception as exc:
            logger.debug("Could not fetch contracts_for for %s: %s", deriv_sym, redact_sensitive(str(exc)))
            return None

        available = (resp.get("contracts_for") or {}).get("available") or []
        mins: List[int] = []
        maxs: List[int] = []
        for item in available:
            if not isinstance(item, dict):
                continue
            if item.get("contract_type") not in ("CALL", "PUT") or item.get("expiry_type") != "intraday":
                continue
            mn = parse_deriv_duration_seconds(str(item.get("min_contract_duration", "")))
            mx = parse_deriv_duration_seconds(str(item.get("max_contract_duration", "")))
            if mn is not None and mx is not None:
                mins.append(mn)
                maxs.append(mx)

        if not mins:
            return None
        bounds = (min(mins), max(maxs))
        self._duration_bounds_cache[deriv_sym] = bounds
        return bounds

    async def validate_duration(self, symbol: str, duration_seconds: int) -> Tuple[int, str]:
        deriv_sym = self.resolve_deriv_symbol(symbol)
        dur_val, dur_unit = seconds_to_deriv_duration(duration_seconds)
        bounds = await self.get_intraday_duration_bounds(deriv_sym)
        if bounds is not None:
            min_s, max_s = bounds
            if duration_seconds < min_s or duration_seconds > max_s:
                raise ValueError(
                    f"Deriv Rise/Fall on {deriv_sym} requires intraday duration between {min_s}s and {max_s}s "
                    f"(requested {duration_seconds}s)."
                )
        elif deriv_sym.upper().startswith("FRX") and duration_seconds < 900:
            raise ValueError(
                f"Deriv Forex pairs ({deriv_sym}) require >= 900s (15m) Rise/Fall duration (got {duration_seconds}s)."
            )
        return dur_val, dur_unit

    async def request_proposal_on_ws(
        self,
        ws: Any,
        *,
        symbol: str,
        direction: str,
        stake: float,
        duration_seconds: int,
    ) -> ValidatedProposal:
        acct = self.auth.assert_verified_demo()
        contract_type = "CALL" if direction.upper() in ("UP", "CALL") else ("PUT" if direction.upper() in ("DOWN", "PUT") else "")
        if not contract_type:
            raise ValueError(f"Unsupported direction '{direction}'. Must be UP/CALL or DOWN/PUT.")

        deriv_sym = self.resolve_deriv_symbol(symbol)
        dur_val, dur_unit = await self.validate_duration(deriv_sym, duration_seconds)
        msg = await self.auth.ws_rpc(
            ws,
            {
                "proposal": 1,
                "amount": float(stake),
                "basis": "stake",
                "contract_type": contract_type,
                "currency": acct.currency,
                "duration": dur_val,
                "duration_unit": dur_unit,
                "underlying_symbol": deriv_sym,
            },
            expected_type="proposal",
        )
        if "error" in msg and msg["error"]:
            err = msg["error"]
            raise DerivAPIError(str(err.get("message", "Proposal rejected")), code=str(err.get("code", "ProposalError")))

        prop = msg.get("proposal") or {}
        proposal_id = str(prop.get("id") or "").strip()
        ask_price = float(prop.get("ask_price") or stake)
        payout = float(prop.get("payout") or 0.0)
        if not proposal_id or ask_price <= 0 or payout <= 0:
            raise DerivAPIError("Deriv proposal returned invalid id/ask_price/payout.")

        net_rate = (payout - ask_price) / ask_price
        spot_val = float(prop["spot"]) if prop.get("spot") is not None else None
        return ValidatedProposal(
            account_id=acct.account_id,
            currency=acct.currency,
            symbol=deriv_sym,
            contract_type=contract_type,
            duration=dur_val,
            duration_unit=dur_unit,
            duration_seconds=int(duration_seconds),
            proposal_id=proposal_id,
            ask_price=ask_price,
            payout=payout,
            net_payout_rate=round(net_rate, 4),
            spot=spot_val,
            longcode=prop.get("longcode"),
        )

    async def request_proposal(
        self,
        *,
        symbol: str,
        direction: str,
        stake: float,
        duration_seconds: int,
    ) -> ValidatedProposal:
        ws_url = await self.auth.mint_otp_ws_url()
        async with self.auth._ws_connect_fn(ws_url, open_timeout=self.settings.ws_open_timeout_seconds) as ws:
            return await self.request_proposal_on_ws(
                ws,
                symbol=symbol,
                direction=direction,
                stake=stake,
                duration_seconds=duration_seconds,
            )


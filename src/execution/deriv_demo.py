"""Strictly demo-only Deriv v1 Options Rise/Fall execution, risk checks, and settlement tracking."""
from __future__ import annotations

import itertools
import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import pandas as pd
import websockets

from config.settings import Settings, get_settings
from src.deriv.client import FRIENDLY_ALIASES, DerivAPIError, DerivWebSocketClient
from src.utils.logger import get_logger, redact_sensitive, register_secret
from src.utils.storage import append_jsonl, load_jsonl, write_jsonl

logger = get_logger("execution.deriv_demo")

_DURATION_RE = re.compile(r"^(\d+)([smhd])$", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_deriv_duration_seconds(duration_str: str) -> Optional[int]:
    """Convert Deriv duration strings like '15s', '15m', '1d' into seconds (returns None for ticks)."""
    m = _DURATION_RE.match((duration_str or "").strip())
    if not m:
        return None
    return int(m.group(1)) * _UNIT_SECONDS[m.group(2).lower()]


def seconds_to_deriv_duration(seconds: int) -> Tuple[int, str]:
    """Format duration in seconds to Deriv proposal `(duration, duration_unit)`."""
    secs = int(seconds)
    if secs < 15:
        raise ValueError("Deriv Rise/Fall duration must be at least 15 seconds.")
    if secs % 60 == 0:
        return secs // 60, "m"
    return secs, "s"


@dataclass(frozen=True)
class DerivDemoAccount:
    account_id: str
    account_type: str
    currency: str
    status: str
    balance: float


class DemoRiskGuard:
    """Capital-preserving, non-Martingale risk gate for demo contract execution."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def check(
        self,
        *,
        direction: str,
        predicted_pct_change: float,
        stake: float,
        balance: float,
        payout_rate: float,
        daily_trades: int,
        daily_pnl: float,
        consecutive_losses: int,
        open_contracts: int,
        is_duplicate_key: bool,
    ) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if direction not in ("UP", "DOWN"):
            reasons.append(f"Non-directional signal '{direction}' skipped")
        if abs(predicted_pct_change) < self.settings.demo_min_predicted_move_pct:
            reasons.append(
                f"Predicted move {abs(predicted_pct_change):.6f} < min {self.settings.demo_min_predicted_move_pct:.6f}"
            )
        if is_duplicate_key:
            reasons.append("Duplicate order key for this candle timestamp blocked")
        if stake <= 0:
            reasons.append("Stake must be positive")
        if stake > balance:
            reasons.append(f"Stake {stake:.2f} exceeds demo balance {balance:.2f}")
        if open_contracts >= self.settings.demo_max_open_contracts:
            reasons.append(f"Open contracts {open_contracts} >= limit {self.settings.demo_max_open_contracts}")
        if daily_trades >= self.settings.demo_max_daily_trades:
            reasons.append(f"Daily demo trades {daily_trades} >= limit {self.settings.demo_max_daily_trades}")
        if daily_pnl <= -abs(self.settings.demo_max_daily_loss):
            reasons.append(f"Daily demo loss {daily_pnl:.2f} breached cap -{self.settings.demo_max_daily_loss:.2f}")
        if consecutive_losses >= self.settings.demo_max_consecutive_losses:
            reasons.append(
                f"Consecutive losses {consecutive_losses} >= limit {self.settings.demo_max_consecutive_losses}"
            )
        if payout_rate < self.settings.demo_min_payout_rate:
            reasons.append(f"Payout rate {payout_rate:.4f} < min {self.settings.demo_min_payout_rate:.4f}")
        return len(reasons) == 0, reasons


class DerivDemoExecutor:
    """Strictly demo-only Deriv REST + OTP WebSocket Rise/Fall contract executor."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        http_client_factory: Optional[Callable[..., Any]] = None,
        ws_connect_fn: Optional[Callable[..., Any]] = None,
        public_client: Optional[DerivWebSocketClient] = None,
    ):
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        register_secret(self.settings.effective_deriv_token)

        self._http_client_factory = http_client_factory or httpx.AsyncClient
        self._ws_connect_fn = ws_connect_fn or websockets.connect
        self._public_client = public_client
        self._req_seq = itertools.count(1000)

        self.trades_jsonl = self.settings.trades_data_dir / "demo_trades.jsonl"
        self.trades_csv = self.settings.trades_data_dir / "demo_trades.csv"
        self._trades: List[Dict[str, Any]] = load_jsonl(self.trades_jsonl)
        self._order_keys = {str(t.get("client_order_key", "")) for t in self._trades if t.get("client_order_key")}
        self._risk = DemoRiskGuard(self.settings)

        self._cached_account: Optional[DerivDemoAccount] = None
        self._duration_bounds_cache: Dict[str, Tuple[int, int]] = {}

    def _headers(self) -> Dict[str, str]:
        self.settings.assert_demo_only()
        app_id = self.settings.deriv_app_id.strip()
        token = self.settings.effective_deriv_token
        if not app_id:
            raise PermissionError("DERIV_APP_ID is not configured in .env.")
        if not token:
            raise PermissionError("DERIV_AUTH_TOKEN / DERIV_API_TOKEN is not configured in .env.")
        return {
            "Deriv-App-ID": app_id,
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

    async def get_accounts(self) -> List[Dict[str, Any]]:
        headers = self._headers()
        url = f"{self.settings.deriv_rest_base.rstrip('/')}/trading/v1/options/accounts"
        async with self._http_client_factory(timeout=20.0) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code in (401, 403):
            raise PermissionError(f"Deriv authentication/authorization failed (HTTP {resp.status_code}).")
        if not resp.is_success:
            raise DerivAPIError(
                f"Deriv accounts lookup failed (HTTP {resp.status_code}): {redact_sensitive(resp.text[:250])}"
            )
        data = (resp.json() or {}).get("data")
        return data if isinstance(data, list) else []

    async def resolve_demo_account(self, refresh: bool = False) -> DerivDemoAccount:
        """Select an active demo account and strictly block any real-money account."""
        self.settings.assert_demo_only()
        if self._cached_account is not None and not refresh:
            return self._cached_account

        accounts = await self.get_accounts()
        if not accounts:
            raise DerivAPIError("No Options accounts returned by Deriv API.", code="NoAccounts")

        configured_id = (self.settings.deriv_account_id or "").strip()
        if configured_id:
            matched = next((a for a in accounts if str(a.get("account_id", "")).strip() == configured_id), None)
            if matched is None:
                raise DerivAPIError(f"Configured DERIV_ACCOUNT_ID '{configured_id}' not found.", code="AccountNotFound")
            if str(matched.get("account_type", "")).lower() != "demo":
                raise PermissionError(
                    f"Blocked non-demo account '{configured_id}' (account_type={matched.get('account_type')}). "
                    "Only demo accounts are permitted."
                )
            if str(matched.get("status", "")).lower() != "active":
                raise DerivAPIError(f"Configured demo account '{configured_id}' is not active.", code="AccountInactive")
            chosen = matched
        else:
            demo_accounts = [
                a
                for a in accounts
                if isinstance(a, dict)
                and a.get("account_id")
                and str(a.get("account_type", "")).lower() == "demo"
                and str(a.get("status", "")).lower() == "active"
            ]
            if not demo_accounts:
                raise PermissionError("No active Deriv Options demo account found on this profile.")
            chosen = next((a for a in demo_accounts if str(a.get("currency", "")).upper() == "USD"), demo_accounts[0])

        if str(chosen.get("account_type", "")).lower() != "demo":
            raise PermissionError("Blocked non-demo Deriv account.")

        acct = DerivDemoAccount(
            account_id=str(chosen["account_id"]),
            account_type="demo",
            currency=str(chosen.get("currency") or "USD"),
            status=str(chosen.get("status") or "active"),
            balance=float(chosen.get("balance") or 0.0),
        )
        self._cached_account = acct
        return acct

    async def get_authenticated_ws_url(self, account: DerivDemoAccount) -> str:
        self.settings.assert_demo_only()
        if account.account_type.lower() != "demo":
            raise PermissionError("Blocked OTP request for non-demo account.")

        headers = self._headers()
        url = f"{self.settings.deriv_rest_base.rstrip('/')}/trading/v1/options/accounts/{account.account_id}/otp"
        async with self._http_client_factory(timeout=20.0) as client:
            resp = await client.post(url, headers=headers)
        if resp.status_code in (401, 403):
            raise PermissionError(f"Deriv OTP failed (HTTP {resp.status_code}).")
        if not resp.is_success:
            raise DerivAPIError(f"Deriv OTP failed (HTTP {resp.status_code}): {redact_sensitive(resp.text[:250])}")

        ws_url = ((resp.json() or {}).get("data") or {}).get("url")
        if not ws_url:
            raise DerivAPIError("Deriv OTP response did not include an authenticated WebSocket URL.")
        return str(ws_url)

    async def _ws_rpc(self, ws: Any, payload: Dict[str, Any], expected_type: Optional[str] = None) -> Dict[str, Any]:
        req_id = next(self._req_seq)
        await ws.send(json.dumps({**payload, "req_id": req_id}))
        for _ in range(15):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("req_id") == req_id or (expected_type and msg.get("msg_type") == expected_type):
                return msg
        raise TimeoutError(f"Timed out waiting for Deriv response ({expected_type or req_id})")

    @staticmethod
    def resolve_deriv_symbol(symbol: str) -> str:
        cleaned = symbol.strip()
        return FRIENDLY_ALIASES.get(cleaned.upper(), cleaned)

    async def get_intraday_duration_bounds(self, symbol: str) -> Optional[Tuple[int, int]]:
        """Query Deriv `contracts_for` to find min/max intraday Rise/Fall duration in seconds."""
        deriv_sym = self.resolve_deriv_symbol(symbol)
        if deriv_sym in self._duration_bounds_cache:
            return self._duration_bounds_cache[deriv_sym]

        try:
            if self._public_client is not None and self._public_client.is_connected:
                resp = await self._public_client.request({"contracts_for": deriv_sym})
            else:
                async with self._ws_connect_fn(
                    self.settings.deriv_ws_public_url,
                    open_timeout=self.settings.ws_open_timeout_seconds,
                ) as ws:
                    resp = await self._ws_rpc(ws, {"contracts_for": deriv_sym}, expected_type="contracts_for")
        except Exception as exc:
            logger.debug("Could not query contracts_for for %s: %s", deriv_sym, redact_sensitive(str(exc)))
            return None

        available = (resp.get("contracts_for") or {}).get("available") or []
        mins: List[int] = []
        maxs: List[int] = []
        for item in available:
            if not isinstance(item, dict):
                continue
            if item.get("contract_type") not in ("CALL", "PUT"):
                continue
            if item.get("expiry_type") != "intraday":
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

    async def validate_duration_for_symbol(self, symbol: str, duration_seconds: int) -> Tuple[int, str]:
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
                f"Deriv Forex pairs ({deriv_sym}) require at least 900s (15m) Rise/Fall duration "
                f"(requested {duration_seconds}s)."
            )
        return dur_val, dur_unit

    async def get_demo_balance(self) -> DerivDemoAccount:
        acct = await self.resolve_demo_account(refresh=True)
        ws_url = await self.get_authenticated_ws_url(acct)
        async with self._ws_connect_fn(ws_url, open_timeout=self.settings.ws_open_timeout_seconds) as ws:
            msg = await self._ws_rpc(ws, {"balance": 1}, expected_type="balance")
            if "error" in msg and msg["error"]:
                err = msg["error"]
                raise DerivAPIError(str(err.get("message", "Balance error")), code=str(err.get("code", "DerivError")))
            bal = msg.get("balance") or {}
            updated = DerivDemoAccount(
                account_id=acct.account_id,
                account_type="demo",
                currency=str(bal.get("currency") or acct.currency),
                status=acct.status,
                balance=float(bal.get("balance", acct.balance)),
            )
            self._cached_account = updated
            return updated

    async def request_proposal(
        self,
        *,
        symbol: str,
        direction: str,
        stake: float,
        duration_seconds: int,
    ) -> Dict[str, Any]:
        self.settings.assert_demo_only()
        contract_type = "CALL" if direction.upper() in ("UP", "CALL") else ("PUT" if direction.upper() in ("DOWN", "PUT") else "")
        if not contract_type:
            raise ValueError(f"Unsupported trade direction '{direction}'. Must be UP/CALL or DOWN/PUT.")

        deriv_sym = self.resolve_deriv_symbol(symbol)
        dur_val, dur_unit = await self.validate_duration_for_symbol(deriv_sym, duration_seconds)
        acct = await self.resolve_demo_account()
        ws_url = await self.get_authenticated_ws_url(acct)

        async with self._ws_connect_fn(ws_url, open_timeout=self.settings.ws_open_timeout_seconds) as ws:
            msg = await self._ws_rpc(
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
                raise DerivAPIError(
                    str(err.get("message", "Proposal rejected")),
                    code=str(err.get("code", "ProposalError")),
                )
            prop = msg.get("proposal") or {}
            ask = float(prop.get("ask_price", stake))
            payout = float(prop.get("payout", 0.0))
            net_rate = ((payout - ask) / ask) if ask > 0 else 0.0
            return {
                "account_id": acct.account_id,
                "account_type": "demo",
                "currency": acct.currency,
                "symbol": deriv_sym,
                "contract_type": contract_type,
                "duration": dur_val,
                "duration_unit": dur_unit,
                "duration_seconds": int(duration_seconds),
                "proposal_id": prop.get("id"),
                "ask_price": ask,
                "payout": payout,
                "net_payout_rate": round(net_rate, 4),
                "spot": prop.get("spot"),
                "longcode": prop.get("longcode"),
            }

    async def place_demo_trade(
        self,
        *,
        symbol: str,
        direction: str,
        stake: Optional[float] = None,
        duration_seconds: Optional[int] = None,
        predicted_pct_change: float = 0.0,
        client_order_key: Optional[str] = None,
        prediction_timestamp: Optional[str] = None,
        reference_close: Optional[float] = None,
        predicted_close: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Validate risk limits and execute a Rise/Fall contract strictly on a Deriv demo account."""
        self.settings.assert_demo_only()
        order_key = client_order_key or f"{symbol}:{uuid.uuid4().hex[:12]}"
        stake_val = float(stake if stake is not None else self.settings.demo_stake)
        dur_secs = int(duration_seconds or self.settings.demo_duration_seconds or self.settings.candle_interval_seconds)

        acct = await self.get_demo_balance()
        stats = self.get_stats()

        # Pre-flight directional & duplicate risk gate before contacting proposal
        pre_ok, pre_reasons = self._risk.check(
            direction=direction.upper() if direction.upper() in ("UP", "DOWN") else ("UP" if direction.upper() == "CALL" else ("DOWN" if direction.upper() == "PUT" else direction.upper())),
            predicted_pct_change=predicted_pct_change,
            stake=stake_val,
            balance=acct.balance,
            payout_rate=max(self.settings.demo_min_payout_rate, 0.5),
            daily_trades=stats["daily_trades"],
            daily_pnl=stats["daily_pnl"],
            consecutive_losses=stats["consecutive_losses"],
            open_contracts=stats["open_contracts"],
            is_duplicate_key=order_key in self._order_keys,
        )
        if not pre_ok:
            return {"accepted": False, "status": "SKIPPED", "reasons": pre_reasons, "account_id": acct.account_id}

        deriv_sym = self.resolve_deriv_symbol(symbol)
        contract_type = "CALL" if direction.upper() in ("UP", "CALL") else "PUT"
        dur_val, dur_unit = await self.validate_duration_for_symbol(deriv_sym, dur_secs)
        ws_url = await self.get_authenticated_ws_url(acct)

        async with self._ws_connect_fn(ws_url, open_timeout=self.settings.ws_open_timeout_seconds) as ws:
            last_err: Optional[Exception] = None
            for attempt in range(2):
                p_msg = await self._ws_rpc(
                    ws,
                    {
                        "proposal": 1,
                        "amount": stake_val,
                        "basis": "stake",
                        "contract_type": contract_type,
                        "currency": acct.currency,
                        "duration": dur_val,
                        "duration_unit": dur_unit,
                        "underlying_symbol": deriv_sym,
                    },
                    expected_type="proposal",
                )
                if "error" in p_msg and p_msg["error"]:
                    err = p_msg["error"]
                    raise DerivAPIError(str(err.get("message", "Proposal error")), code=str(err.get("code", "ProposalError")))

                prop = p_msg.get("proposal") or {}
                proposal_id = prop.get("id")
                ask_price = float(prop.get("ask_price", stake_val))
                payout = float(prop.get("payout", 0.0))
                net_rate = ((payout - ask_price) / ask_price) if ask_price > 0 else 0.0
                if not proposal_id:
                    raise DerivAPIError("Deriv proposal returned without proposal id.")

                ok, reasons = self._risk.check(
                    direction="UP" if contract_type == "CALL" else "DOWN",
                    predicted_pct_change=predicted_pct_change,
                    stake=ask_price,
                    balance=acct.balance,
                    payout_rate=net_rate,
                    daily_trades=stats["daily_trades"],
                    daily_pnl=stats["daily_pnl"],
                    consecutive_losses=stats["consecutive_losses"],
                    open_contracts=stats["open_contracts"],
                    is_duplicate_key=order_key in self._order_keys,
                )
                if not ok:
                    return {"accepted": False, "status": "REJECTED", "reasons": reasons, "account_id": acct.account_id}

                b_msg = await self._ws_rpc(ws, {"buy": proposal_id, "price": ask_price}, expected_type="buy")
                if "error" in b_msg and b_msg["error"]:
                    err = b_msg["error"]
                    code = str(err.get("code", ""))
                    message = str(err.get("message", "Buy error"))
                    if attempt == 0 and (code == "InvalidContractProposal" or "unknown contract proposal" in message.lower()):
                        last_err = DerivAPIError(message, code=code)
                        continue
                    raise DerivAPIError(f"Deriv buy failed ({code}): {message}", code=code)

                buy = b_msg.get("buy") or {}
                now_utc = datetime.now(timezone.utc)
                expiry_utc = now_utc + timedelta(seconds=dur_secs)
                balance_after = float(buy.get("balance_after", acct.balance - ask_price))
                self._cached_account = DerivDemoAccount(
                    account_id=acct.account_id,
                    account_type="demo",
                    currency=acct.currency,
                    status=acct.status,
                    balance=balance_after,
                )

                rec: Dict[str, Any] = {
                    "order_id": f"DEMO-{uuid.uuid4().hex[:10].upper()}",
                    "client_order_key": order_key,
                    "account_id": acct.account_id,
                    "account_type": "demo",
                    "currency": acct.currency,
                    "contract_id": str(buy.get("contract_id")),
                    "symbol": deriv_sym,
                    "contract_type": contract_type,
                    "direction": "UP" if contract_type == "CALL" else "DOWN",
                    "duration": dur_val,
                    "duration_unit": dur_unit,
                    "duration_seconds": dur_secs,
                    "stake": ask_price,
                    "buy_price": float(buy.get("buy_price", ask_price)),
                    "payout": float(buy.get("payout", payout)),
                    "net_payout_rate": round(net_rate, 4),
                    "balance_after": balance_after,
                    "reference_close": reference_close,
                    "predicted_close": predicted_close,
                    "prediction_timestamp": prediction_timestamp,
                    "entry_timestamp": now_utc.isoformat(),
                    "expiry_timestamp": expiry_utc.isoformat(),
                    "status": "OPEN",
                    "profit": 0.0,
                    "sell_price": None,
                    "settled_at_utc": None,
                }
                self._trades.append(rec)
                self._order_keys.add(order_key)
                append_jsonl(self.trades_jsonl, rec)
                pd.DataFrame(self._trades).to_csv(self.trades_csv, index=False)
                logger.info(
                    "Placed DEMO %s %s contract_id=%s stake=%.2f %s payout=%.2f",
                    contract_type,
                    deriv_sym,
                    rec["contract_id"],
                    rec["buy_price"],
                    acct.currency,
                    rec["payout"],
                )
                return {"accepted": True, **rec}

            raise last_err or DerivAPIError("Deriv demo buy failed after proposal retry.")

    async def settle_open_trades(self, force_check_all: bool = False) -> List[Dict[str, Any]]:
        """Query Deriv for open demo contracts and persist settled WIN/LOSS/TIE results."""
        open_trades = [t for t in self._trades if t.get("status") == "OPEN" and t.get("contract_id")]
        if not open_trades:
            return []

        now_utc = datetime.now(timezone.utc)
        due = []
        for t in open_trades:
            if force_check_all:
                due.append(t)
                continue
            exp_raw = t.get("expiry_timestamp")
            if not exp_raw:
                due.append(t)
                continue
            exp_dt = datetime.fromisoformat(str(exp_raw))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            if now_utc >= exp_dt:
                due.append(t)

        if not due:
            return []

        acct = await self.resolve_demo_account()
        ws_url = await self.get_authenticated_ws_url(acct)
        settled: List[Dict[str, Any]] = []

        async with self._ws_connect_fn(ws_url, open_timeout=self.settings.ws_open_timeout_seconds) as ws:
            for rec in due:
                cid = rec["contract_id"]
                try:
                    msg = await self._ws_rpc(
                        ws,
                        {"proposal_open_contract": 1, "contract_id": int(cid)},
                        expected_type="proposal_open_contract",
                    )
                    if "error" in msg and msg["error"]:
                        logger.warning("Settlement check error for %s: %s", cid, msg["error"])
                        continue
                    c = msg.get("proposal_open_contract") or {}
                    finished = bool(c.get("is_expired")) or str(c.get("status", "")).lower() in ("sold", "won", "lost")
                    if not finished:
                        continue
                    profit = float(c.get("profit") or 0.0)
                    rec["status"] = "WIN" if profit > 0 else ("TIE" if profit == 0 else "LOSS")
                    rec["profit"] = round(profit, 2)
                    rec["sell_price"] = float(c.get("sell_price") or c.get("payout") or 0.0)
                    rec["settled_at_utc"] = datetime.now(timezone.utc).isoformat()
                    settled.append(dict(rec))
                    logger.info(
                        "Settled DEMO contract_id=%s -> %s (profit=%+.2f %s)",
                        cid,
                        rec["status"],
                        rec["profit"],
                        acct.currency,
                    )
                except Exception as exc:
                    logger.warning("Failed checking contract %s: %s", cid, redact_sensitive(str(exc)))

        if settled:
            write_jsonl(self.trades_jsonl, self._trades)
            pd.DataFrame(self._trades).to_csv(self.trades_csv, index=False)
            try:
                await self.get_demo_balance()
            except Exception:
                pass

        return settled

    def get_stats(self) -> Dict[str, Any]:
        today_str = datetime.now(timezone.utc).date().isoformat()
        open_count = sum(1 for t in self._trades if t.get("status") == "OPEN")
        wins = sum(1 for t in self._trades if t.get("status") == "WIN")
        losses = sum(1 for t in self._trades if t.get("status") == "LOSS")
        ties = sum(1 for t in self._trades if t.get("status") == "TIE")
        decided = wins + losses
        total_pnl = round(sum(float(t.get("profit") or 0.0) for t in self._trades if t.get("status") != "OPEN"), 2)

        daily_trades = 0
        daily_pnl = 0.0
        for t in self._trades:
            entry = str(t.get("entry_timestamp", ""))
            if entry.startswith(today_str):
                daily_trades += 1
                if t.get("status") != "OPEN":
                    daily_pnl += float(t.get("profit") or 0.0)

        consec_losses = 0
        for t in reversed(self._trades):
            st = t.get("status")
            if st == "LOSS":
                consec_losses += 1
            elif st == "WIN":
                break

        last_trade = self._trades[-1] if self._trades else None
        return {
            "account_id": self._cached_account.account_id if self._cached_account else None,
            "currency": self._cached_account.currency if self._cached_account else "USD",
            "balance": self._cached_account.balance if self._cached_account else None,
            "total_trades": len(self._trades),
            "open_contracts": open_count,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate_pct": round((wins / decided) * 100.0, 2) if decided > 0 else 0.0,
            "total_pnl": total_pnl,
            "daily_trades": daily_trades,
            "daily_pnl": round(daily_pnl, 2),
            "consecutive_losses": consec_losses,
            "last_trade": last_trade,
        }


"""Single-engine Deriv demo facade reusing modular shared Deriv auth, proposals, execution, and settlement."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import Settings, get_settings
from src.deriv.authentication import DerivAuthenticator, DerivDemoAccount
from src.deriv.client import DerivWebSocketClient
from src.deriv.execution import DerivContractExecutor
from src.deriv.proposals import DerivProposalService, parse_deriv_duration_seconds, seconds_to_deriv_duration
from src.deriv.settlement import DerivSettlementTracker
from src.execution.trade_tracker import EngineTradeLedger
from src.utils.logger import get_logger

logger = get_logger("execution.deriv_demo")


class DemoRiskGuard:
    """Flat-stake risk gate preserving backward compatibility with single-engine demo CLI tests."""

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
    """Single-engine demo executor delegating to shared Deriv auth/proposals/execution/settlement."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        http_client_factory: Optional[Callable[..., Any]] = None,
        ws_connect_fn: Optional[Callable[..., Any]] = None,
        public_client: Optional[DerivWebSocketClient] = None,
        engine_id: str = "KRONOS",
    ):
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.auth = DerivAuthenticator(
            self.settings,
            http_client_factory=http_client_factory,
            ws_connect_fn=ws_connect_fn,
        )
        self.proposals = DerivProposalService(self.auth, public_client=public_client, settings=self.settings)
        self.executor = DerivContractExecutor(self.auth, self.proposals)
        self.settlement = DerivSettlementTracker(self.auth)
        self.ledger = EngineTradeLedger(engine_id, self.settings.engine_trades_dir(engine_id), self.settings.engine_research_budget)
        self._risk = DemoRiskGuard(self.settings)

    async def resolve_demo_account(self, refresh: bool = False) -> DerivDemoAccount:
        acct = await self.auth.verify_demo_account(refresh=refresh, strict=True)
        assert acct is not None
        return acct

    async def get_intraday_duration_bounds(self, symbol: str) -> Optional[Tuple[int, int]]:
        return await self.proposals.get_intraday_duration_bounds(symbol)

    async def validate_duration_for_symbol(self, symbol: str, duration_seconds: int) -> Tuple[int, str]:
        return await self.proposals.validate_duration(symbol, duration_seconds)

    async def get_demo_balance(self) -> DerivDemoAccount:
        await self.resolve_demo_account(refresh=True)
        await self.auth.refresh_balance()
        return self.auth.assert_verified_demo()

    async def request_proposal(
        self,
        *,
        symbol: str,
        direction: str,
        stake: float,
        duration_seconds: int,
    ) -> Dict[str, Any]:
        await self.resolve_demo_account()
        prop = await self.proposals.request_proposal(
            symbol=symbol,
            direction=direction,
            stake=stake,
            duration_seconds=duration_seconds,
        )
        return {
            "account_id": prop.account_id,
            "account_type": "demo",
            "currency": prop.currency,
            "symbol": prop.symbol,
            "contract_type": prop.contract_type,
            "duration": prop.duration,
            "duration_unit": prop.duration_unit,
            "duration_seconds": prop.duration_seconds,
            "proposal_id": prop.proposal_id,
            "ask_price": prop.ask_price,
            "payout": prop.payout,
            "net_payout_rate": prop.net_payout_rate,
            "spot": prop.spot,
            "longcode": prop.longcode,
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
        self.settings.assert_demo_only()
        order_key = client_order_key or f"{symbol}:{uuid.uuid4().hex[:12]}"
        stake_val = float(stake if stake is not None else self.settings.demo_stake)
        dur_secs = int(duration_seconds or self.settings.effective_duration_seconds)

        acct = await self.get_demo_balance()
        stats = self.ledger.stats()
        norm_dir = (
            direction.upper()
            if direction.upper() in ("UP", "DOWN")
            else ("UP" if direction.upper() == "CALL" else ("DOWN" if direction.upper() == "PUT" else direction.upper()))
        )
        pre_ok, pre_reasons = self._risk.check(
            direction=norm_dir,
            predicted_pct_change=predicted_pct_change,
            stake=stake_val,
            balance=acct.balance,
            payout_rate=max(self.settings.demo_min_payout_rate, 0.5),
            daily_trades=stats["daily_trades"],
            daily_pnl=stats["daily_pnl"],
            consecutive_losses=stats["current_consecutive_losses"],
            open_contracts=stats["open_contracts"],
            is_duplicate_key=self.ledger.has_key(order_key),
        )
        if not pre_ok:
            return {"accepted": False, "status": "SKIPPED", "reasons": pre_reasons, "account_id": acct.account_id}

        def _validate_prop(prop) -> None:
            ok, reasons = self._risk.check(
                direction="UP" if prop.contract_type == "CALL" else "DOWN",
                predicted_pct_change=predicted_pct_change,
                stake=prop.ask_price,
                balance=acct.balance,
                payout_rate=prop.net_payout_rate,
                daily_trades=stats["daily_trades"],
                daily_pnl=stats["daily_pnl"],
                consecutive_losses=stats["current_consecutive_losses"],
                open_contracts=stats["open_contracts"],
                is_duplicate_key=self.ledger.has_key(order_key),
            )
            if not ok:
                raise ValueError("; ".join(reasons))

        receipt = await self.executor.purchase_demo_contract(
            symbol=symbol,
            direction=norm_dir,
            stake=stake_val,
            duration_seconds=dur_secs,
            known_contract_ids=self.ledger.known_contract_ids(),
            proposal_validator=_validate_prop,
        )
        trade_id = f"{self.ledger.engine_id}-{uuid.uuid4().hex[:10].upper()}"
        saved = self.ledger.record_trade(
            {
                "trade_id": trade_id,
                "order_id": trade_id,
                "client_order_key": order_key,
                "account_id": receipt.account_id,
                "account_type": "demo",
                "currency": receipt.currency,
                "contract_id": receipt.contract_id,
                "proposal_id": receipt.proposal_id,
                "symbol": receipt.symbol,
                "contract_type": receipt.contract_type,
                "direction": receipt.direction,
                "duration": receipt.duration,
                "duration_unit": receipt.duration_unit,
                "duration_seconds": receipt.duration_seconds,
                "stake": receipt.buy_price,
                "buy_price": receipt.buy_price,
                "quoted_payout": receipt.quoted_payout,
                "payout": receipt.quoted_payout,
                "net_payout_rate": receipt.net_payout_rate,
                "balance_after": receipt.balance_after,
                "reference_close": reference_close,
                "predicted_close": predicted_close,
                "prediction_timestamp": prediction_timestamp,
                "actual_entry_price": receipt.actual_entry_price,
                "actual_entry_timestamp": receipt.actual_entry_timestamp.isoformat(),
                "entry_timestamp": receipt.actual_entry_timestamp.isoformat(),
                "actual_expiry_timestamp": receipt.actual_expiry_timestamp.isoformat(),
                "expiry_timestamp": receipt.actual_expiry_timestamp.isoformat(),
                "settlement_status": "OPEN",
                "status": "OPEN",
                "realized_pnl": 0.0,
                "profit": 0.0,
                "sell_price": None,
                "settled_at_utc": None,
            }
        )
        return {"accepted": True, **saved}

    async def settle_open_trades(self, force_check_all: bool = False) -> List[Dict[str, Any]]:
        open_rows = self.ledger.open_records()
        if not open_rows:
            return []
        now_utc = datetime.now(timezone.utc)
        due_ids: List[str] = []
        for rec in open_rows:
            cid = str(rec.get("contract_id") or "")
            if not cid:
                continue
            if force_check_all or not rec.get("expiry_timestamp"):
                due_ids.append(cid)
                continue
            exp_dt = datetime.fromisoformat(str(rec["expiry_timestamp"]))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            if now_utc >= exp_dt:
                due_ids.append(cid)
        if not due_ids:
            return []
        await self.resolve_demo_account()
        settlements = await self.settlement.check_contracts(due_ids)
        settled_out: List[Dict[str, Any]] = []
        for s_info in settlements.values():
            if s_info.finished:
                row = self.ledger.apply_settlement(s_info)
                if row is not None:
                    settled_out.append(row)
        return settled_out

    def get_stats(self) -> Dict[str, Any]:
        st = self.ledger.stats()
        st["account_id"] = self.auth.account.account_id if self.auth.account else None
        st["currency"] = self.auth.account.currency if self.auth.account else "USD"
        st["balance"] = self.auth.account.balance if self.auth.account else None
        st["total_trades"] = st["purchased_contracts"]
        st["win_rate_pct"] = st["demo_win_rate_pct"]
        st["total_pnl"] = st["realized_pnl"]
        st["consecutive_losses"] = st["current_consecutive_losses"]
        return st


__all__ = [
    "DemoRiskGuard",
    "DerivDemoAccount",
    "DerivDemoExecutor",
    "parse_deriv_duration_seconds",
    "seconds_to_deriv_duration",
]

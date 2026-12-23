"""Safety policy enforcement, duplicate prevention, and per-engine/global exposure limits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from config.execution_config import EngineExecutionPolicy, GlobalExecutionPolicy
from src.deriv.authentication import DerivAuthenticator
from src.deriv.proposals import ValidatedProposal


@dataclass(frozen=True)
class TradeIntent:
    engine_id: str
    opportunity_id: str
    prediction_id: str
    symbol: str
    direction: str  # UP | DOWN | NEUTRAL | NO_TRADE
    predicted_pct_change: float
    target_expiry_ts: datetime
    stake: float
    duration_seconds: int
    reference_price: Optional[float] = None
    predicted_price: Optional[float] = None
    client_order_key: Optional[str] = None

    @property
    def idempotency_key(self) -> str:
        return self.client_order_key or f"{self.engine_id}:{self.opportunity_id}"


class ExecutionSafetyGate:
    """Enforces positive demo verification, fixed stakes, non-expired signals, and exposure caps."""

    def __init__(self, policy: GlobalExecutionPolicy, authenticator: DerivAuthenticator):
        self.policy = policy
        self.auth = authenticator

    def check_pre_proposal(
        self,
        intent: TradeIntent,
        *,
        engine_open_count: int,
        engine_daily_trades: int,
        engine_daily_pnl: float,
        engine_consecutive_losses: int,
        is_duplicate: bool,
        global_open_count: int,
        global_open_exposure: float,
        now_utc: Optional[datetime] = None,
    ) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        if self.policy.real_trading_enabled or self.policy.account_type.lower() != "demo":
            reasons.append("Real-money execution is strictly forbidden")
            return False, reasons

        eng_policy: Optional[EngineExecutionPolicy] = self.policy.engines.get(intent.engine_id)
        if eng_policy is None or not eng_policy.enabled:
            reasons.append(f"Engine {intent.engine_id} is disabled")
        elif not eng_policy.demo_execution_enabled:
            reasons.append(f"Demo execution disabled for {intent.engine_id}")

        if not self.auth.verified or self.auth.account is None:
            reasons.append(f"Deriv demo account not verified ({self.auth.verification_error or 'unverified'})")
        elif self.auth.account.account_type.lower() != "demo":
            reasons.append("Blocked non-demo account")

        if intent.direction not in ("UP", "DOWN"):
            reasons.append(f"Signal '{intent.direction}' is not actionable")

        exp = intent.target_expiry_ts
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if not self.policy.allow_expired_forecasts and now >= exp:
            reasons.append(f"Forecast expired (now={now.isoformat()} >= target={exp.isoformat()})")

        if abs(intent.predicted_pct_change) < self.policy.min_predicted_move_pct:
            reasons.append(
                f"Predicted move {abs(intent.predicted_pct_change):.6f} < min {self.policy.min_predicted_move_pct:.6f}"
            )

        if is_duplicate:
            reasons.append(f"Duplicate order prevented ({intent.idempotency_key})")

        if intent.stake <= 0:
            reasons.append("Stake must be positive")
        if self.auth.account is not None and intent.stake > self.auth.account.balance:
            reasons.append(f"Stake {intent.stake:.2f} exceeds shared demo balance {self.auth.account.balance:.2f}")

        if engine_open_count >= self.policy.max_open_trades_per_engine:
            reasons.append(
                f"Engine {intent.engine_id} open trades {engine_open_count} >= cap {self.policy.max_open_trades_per_engine}"
            )
        if global_open_count >= self.policy.max_total_open_trades:
            reasons.append(f"Global open trades {global_open_count} >= cap {self.policy.max_total_open_trades}")
        if global_open_exposure + intent.stake > self.policy.max_total_demo_exposure + 1e-9:
            reasons.append(
                f"Global demo exposure {global_open_exposure + intent.stake:.2f} > cap {self.policy.max_total_demo_exposure:.2f}"
            )

        if engine_daily_trades >= self.policy.max_daily_trades_per_engine:
            reasons.append(f"Engine {intent.engine_id} daily trades {engine_daily_trades} >= limit {self.policy.max_daily_trades_per_engine}")
        if engine_daily_pnl <= -abs(self.policy.max_daily_loss_per_engine):
            reasons.append(
                f"Engine {intent.engine_id} daily loss {engine_daily_pnl:.2f} breached cap -{self.policy.max_daily_loss_per_engine:.2f}"
            )
        if engine_consecutive_losses >= self.policy.max_consecutive_losses:
            reasons.append(
                f"Engine {intent.engine_id} consecutive losses {engine_consecutive_losses} >= limit {self.policy.max_consecutive_losses}"
            )

        return len(reasons) == 0, reasons

    def check_proposal(self, proposal: ValidatedProposal) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if proposal.net_payout_rate < self.policy.min_payout_rate:
            reasons.append(f"Payout rate {proposal.net_payout_rate:.4f} < min {self.policy.min_payout_rate:.4f}")
        if self.auth.account is not None and proposal.ask_price > self.auth.account.balance:
            reasons.append(f"Ask price {proposal.ask_price:.2f} exceeds shared demo balance")
        return len(reasons) == 0, reasons


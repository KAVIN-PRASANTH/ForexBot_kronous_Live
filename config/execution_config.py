"""Execution, exposure, and safety configuration for multi-engine Deriv demo trading."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class EngineExecutionPolicy:
    engine_id: str
    enabled: bool
    demo_execution_enabled: bool
    stake: float
    duration_seconds: int
    research_budget: float = 100.0


@dataclass(frozen=True)
class GlobalExecutionPolicy:
    account_type: str = "demo"
    real_trading_enabled: bool = False
    max_open_trades_per_engine: int = 1
    max_total_open_trades: int = 3
    max_total_demo_exposure: float = 3.0
    max_daily_trades_per_engine: int = 20
    max_daily_loss_per_engine: float = 25.0
    max_consecutive_losses: int = 5
    min_payout_rate: float = 0.50
    min_predicted_move_pct: float = 0.0
    allow_expired_forecasts: bool = False
    engines: Dict[str, EngineExecutionPolicy] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.engines is None:
            object.__setattr__(self, "engines", {})
        if self.real_trading_enabled:
            raise PermissionError("Real-money trading is strictly prohibited.")
        if self.account_type.strip().lower() not in ("demo", "public", "paper"):
            raise PermissionError(f"Unsupported account_type '{self.account_type}'.")


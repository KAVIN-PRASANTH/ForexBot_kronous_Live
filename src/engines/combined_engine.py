"""Engine 6 — Independent Combined agreement decision and demo trading engine."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional, Sequence

from src.engines.base_engine import BaseTradingEngine
from src.ensemble.decision import CombinedDecision, CombinedDecisionEngine
from src.execution.safety import TradeIntent
from src.forecasting.schemas import StandardForecast


class CombinedEngine(BaseTradingEngine):
    def __init__(
        self,
        *,
        engine_id: str = "COMBINED",
        decision_mode: str = "strict_agreement",
        min_agreement_count: Optional[int] = None,
        **kwargs: Any,
    ):
        eng = engine_id.strip().upper()
        super().__init__(eng, **kwargs)
        self.decision_engine = CombinedDecisionEngine(
            mode=decision_mode,
            min_agreement_count=min_agreement_count,
            engine_id=eng,
        )
        self.last_decision: Optional[CombinedDecision] = None

    async def process_forecasts(
        self,
        forecasts: Dict[str, Optional[StandardForecast]],
        *,
        now_utc: Optional[datetime] = None,
        expected_models: Optional[Sequence[str]] = None,
    ) -> tuple[CombinedDecision, Optional[Dict[str, Any]]]:
        decision = self.decision_engine.decide(
            forecasts,
            now_utc=now_utc,
            expected_models=expected_models,
        )
        self.last_decision = decision
        self.pred_eval.record_combined_decision(decision)

        if not self.policy.enabled or not self.policy.demo_execution_enabled:
            return decision, None
        if not decision.is_eligible_for_trade(now_utc) or decision.target_expiry_ts is None:
            return decision, None

        intent = TradeIntent(
            engine_id=self.engine_id,
            opportunity_id=decision.opportunity_id,
            prediction_id=decision.decision_id,
            symbol=decision.symbol,
            direction=decision.decision,
            predicted_pct_change=float(decision.predicted_pct_change or 0.0),
            target_expiry_ts=decision.target_expiry_ts,
            stake=self.policy.stake,
            duration_seconds=self.policy.duration_seconds,
            reference_price=decision.reference_price,
            predicted_price=decision.predicted_price,
        )
        order_res = await self.submit_intent(intent)
        return decision, order_res

    async def process_pair(
        self,
        kronos_forecast: Optional[StandardForecast],
        chronos_forecast: Optional[StandardForecast],
        *,
        now_utc: Optional[datetime] = None,
    ) -> tuple[CombinedDecision, Optional[Dict[str, Any]]]:
        return await self.process_forecasts(
            {"KRONOS": kronos_forecast, "CHRONOS": chronos_forecast},
            now_utc=now_utc,
            expected_models=("KRONOS", "CHRONOS"),
        )

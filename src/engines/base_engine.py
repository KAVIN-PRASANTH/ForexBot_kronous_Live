"""Base logical trading engine encapsulating prediction, trade evaluation, and order intent creation."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from config.execution_config import EngineExecutionPolicy
from config.settings import Settings
from src.evaluation.prediction_evaluator import EnginePredictionEvaluator
from src.evaluation.trade_evaluator import EngineTradeEvaluator
from src.execution.manager import ExecutionManager
from src.execution.safety import TradeIntent
from src.forecasting.schemas import StandardForecast


class BaseTradingEngine:
    def __init__(
        self,
        engine_id: str,
        *,
        symbol: str,
        interval_seconds: int,
        settings: Settings,
        policy: EngineExecutionPolicy,
        execution_manager: ExecutionManager,
    ):
        self.engine_id = engine_id.upper()
        self.symbol = symbol
        self.interval_seconds = int(interval_seconds)
        self.settings = settings
        self.policy = policy
        self.execution_manager = execution_manager
        self.pred_eval = EnginePredictionEvaluator(
            self.engine_id,
            symbol=symbol,
            interval_seconds=interval_seconds,
            settings=settings,
        )
        self.trade_eval = EngineTradeEvaluator(execution_manager.ledgers[self.engine_id])
        self.last_forecast: Optional[StandardForecast] = None
        self.last_order_result: Optional[Dict[str, Any]] = None

    def evaluate_closed_candles(self, candles_df: pd.DataFrame):
        return self.pred_eval.evaluate_against_candles(candles_df)

    async def process_forecast(self, forecast: StandardForecast) -> Optional[Dict[str, Any]]:
        self.last_forecast = forecast
        self.pred_eval.record_forecast(forecast)
        if not self.policy.enabled or not self.policy.demo_execution_enabled:
            return None
        if not forecast.is_eligible_for_trade():
            return None

        intent = TradeIntent(
            engine_id=self.engine_id,
            opportunity_id=forecast.opportunity_id,
            prediction_id=forecast.prediction_id,
            symbol=forecast.symbol,
            direction=str(forecast.predicted_direction),
            predicted_pct_change=float(forecast.predicted_pct_change or 0.0),
            target_expiry_ts=forecast.target_expiry_ts,
            stake=self.policy.stake,
            duration_seconds=self.policy.duration_seconds,
            reference_price=forecast.reference_price,
            predicted_price=forecast.predicted_price,
        )
        return await self.submit_intent(intent)

    async def submit_intent(self, intent: TradeIntent) -> Dict[str, Any]:
        res = await self.execution_manager.submit_trade_intent(intent)
        self.last_order_result = res
        return res

    def status_snapshot(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "enabled": self.policy.enabled,
            "demo_execution_enabled": self.policy.demo_execution_enabled,
            "prediction": self.pred_eval.summary(),
            "trading": self.trade_eval.summary(),
            "last_order_result": self.last_order_result,
        }

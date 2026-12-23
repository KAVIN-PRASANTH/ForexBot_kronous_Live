"""Engine 3 — Independent XGBoost forecasting and demo trading engine."""
from __future__ import annotations

from typing import Any

from src.engines.base_engine import BaseTradingEngine


class XGBoostEngine(BaseTradingEngine):
    def __init__(self, **kwargs: Any):
        super().__init__("XGBOOST", **kwargs)


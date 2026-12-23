"""Engine 5 — Independent CatBoost forecasting and demo trading engine."""
from __future__ import annotations

from typing import Any

from src.engines.base_engine import BaseTradingEngine


class CatBoostEngine(BaseTradingEngine):
    def __init__(self, **kwargs: Any):
        super().__init__("CATBOOST", **kwargs)


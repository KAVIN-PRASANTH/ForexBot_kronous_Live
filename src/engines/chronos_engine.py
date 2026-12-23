"""Engine 2 — Independent Amazon Chronos forecasting and demo trading engine."""
from __future__ import annotations

from typing import Any

from src.engines.base_engine import BaseTradingEngine


class ChronosEngine(BaseTradingEngine):
    def __init__(self, **kwargs: Any):
        super().__init__("CHRONOS", **kwargs)

"""Engine 1 — Independent Kronos forecasting and demo trading engine."""
from __future__ import annotations

from typing import Any

from src.engines.base_engine import BaseTradingEngine


class KronosEngine(BaseTradingEngine):
    def __init__(self, **kwargs: Any):
        super().__init__("KRONOS", **kwargs)

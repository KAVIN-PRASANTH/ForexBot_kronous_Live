"""Independent per-engine demo trade evaluator reading strictly from Deriv-settled ledgers."""
from __future__ import annotations

from typing import Any, Dict

from src.execution.trade_tracker import EngineTradeLedger


class EngineTradeEvaluator:
    """Computes authoritative demo trade win rates and PnL solely from settled Deriv records."""

    def __init__(self, ledger: EngineTradeLedger):
        self.ledger = ledger

    def summary(self) -> Dict[str, Any]:
        return self.ledger.stats()


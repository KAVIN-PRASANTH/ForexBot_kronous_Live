"""Engine 7 — High-Vote majority consensus engine executing trades on the winning model majority."""
from __future__ import annotations

from typing import Any, Optional

from src.engines.combined_engine import CombinedEngine


class HighVoteEngine(CombinedEngine):
    def __init__(self, *, min_agreement_count: Optional[int] = 3, **kwargs: Any):
        super().__init__(
            engine_id="HIGH_VOTE",
            decision_mode="majority_vote",
            min_agreement_count=min_agreement_count,
            **kwargs,
        )


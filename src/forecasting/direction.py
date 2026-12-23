"""Experimental binary directional signal classification decoupled from price forecasting."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Literal

DirectionLabel = Literal["UP", "DOWN", "NEUTRAL"]


@dataclass(frozen=True)
class DirectionSignal:
    direction: DirectionLabel
    predicted_close: float
    reference_close: float
    price_delta: float
    pct_change: float
    threshold_pct: float
    note: str = "Experimental directional classification only; not a win probability."

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class DirectionClassifier:
    """Converts a predicted close vs observed reference close into UP / DOWN / NEUTRAL."""

    def __init__(self, neutral_threshold_pct: float = 0.0, tie_epsilon: float = 1e-9):
        if neutral_threshold_pct < 0:
            raise ValueError("neutral_threshold_pct must be >= 0")
        self.neutral_threshold_pct = float(neutral_threshold_pct)
        self.tie_epsilon = float(tie_epsilon)

    def classify(self, predicted_close: float, reference_close: float) -> DirectionSignal:
        if not (math.isfinite(predicted_close) and math.isfinite(reference_close)) or reference_close <= 0:
            raise ValueError("predicted_close and reference_close must be finite positive numbers.")

        delta = float(predicted_close) - float(reference_close)
        pct_change = delta / float(reference_close)
        effective_band = max(self.neutral_threshold_pct, self.tie_epsilon)

        if abs(pct_change) <= effective_band or abs(delta) <= self.tie_epsilon:
            direction: DirectionLabel = "NEUTRAL"
        elif delta > 0:
            direction = "UP"
        else:
            direction = "DOWN"

        return DirectionSignal(
            direction=direction,
            predicted_close=float(predicted_close),
            reference_close=float(reference_close),
            price_delta=delta,
            pct_change=pct_change,
            threshold_pct=self.neutral_threshold_pct,
        )


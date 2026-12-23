"""Standardized forecasting request and output schemas across all model predictors."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

import pandas as pd

DirectionLabel = Literal["UP", "DOWN", "NEUTRAL"]


class PredictionStatus(str, Enum):
    OK = "OK"
    FAILED = "FAILED"
    STALE = "STALE"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class ForecastRequest:
    opportunity_id: str
    symbol: str
    timeframe: str
    interval_seconds: int
    candles_df: pd.DataFrame
    cutoff_candle_open_ts: datetime
    cutoff_candle_close_ts: datetime
    target_candle_open_ts: datetime
    target_expiry_ts: datetime
    reference_price: float
    context_length: int
    prediction_length: int = 1
    created_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    deadline_utc: Optional[datetime] = None


@dataclass
class StandardForecast:
    prediction_id: str
    opportunity_id: str
    engine_id: str
    model_name: str
    model_version: str
    device: str
    symbol: str
    timeframe: str
    interval_seconds: int
    context_length: int
    prediction_length: int
    historical_cutoff_open_ts: datetime
    historical_cutoff_close_ts: datetime
    target_candle_open_ts: datetime
    target_expiry_ts: datetime
    prediction_created_ts: datetime
    reference_price: float
    predicted_price: Optional[float]
    predicted_direction: Optional[DirectionLabel]
    predicted_pct_change: Optional[float]
    inference_latency_ms: float
    queue_delay_ms: float = 0.0
    status: PredictionStatus = PredictionStatus.OK
    uncertainty: Optional[Dict[str, Any]] = None
    predicted_open: Optional[float] = None
    predicted_high: Optional[float] = None
    predicted_low: Optional[float] = None
    predicted_close: Optional[float] = None
    horizon_rows: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None

    def is_expired(self, now_utc: Optional[datetime] = None) -> bool:
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        exp = self.target_expiry_ts
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return now >= exp

    def is_eligible_for_trade(self, now_utc: Optional[datetime] = None) -> bool:
        return (
            self.status == PredictionStatus.OK
            and self.predicted_direction in ("UP", "DOWN")
            and self.predicted_price is not None
            and not self.is_expired(now_utc)
        )

    def to_record(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        for k in (
            "historical_cutoff_open_ts",
            "historical_cutoff_close_ts",
            "target_candle_open_ts",
            "target_expiry_ts",
            "prediction_created_ts",
        ):
            v = payload.get(k)
            if isinstance(v, datetime):
                payload[k] = v.isoformat()
        # Preserve legacy field aliases cleanly for backward compatibility
        payload["input_data_timestamp"] = payload["historical_cutoff_open_ts"]
        payload["prediction_timestamp"] = payload["target_candle_open_ts"]
        payload["expiry_timestamp"] = payload["target_expiry_ts"]
        payload["reference_close"] = self.reference_price
        payload["created_at_utc"] = payload["prediction_created_ts"]
        return payload


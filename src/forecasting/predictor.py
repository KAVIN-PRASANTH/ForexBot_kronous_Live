"""Backward-compatible single-model Kronos forecast facade wrapping KronosPredictorAdapter."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import Settings, get_settings
from src.forecasting.kronos.loader import LoadedKronos
from src.forecasting.kronos.predictor import KronosPredictorAdapter
from src.forecasting.schemas import ForecastRequest
from src.market_data.dispatcher import MarketSnapshot
from src.utils.logger import get_logger

logger = get_logger("forecasting.predictor")


@dataclass
class ForecastResult:
    symbol: str
    interval_seconds: int
    model_name: str
    device: str
    context_length: int
    prediction_length: int
    sample_count: int
    input_data_timestamp: datetime
    prediction_timestamp: datetime
    expiry_timestamp: datetime
    reference_close: float
    predicted_open: float
    predicted_high: float
    predicted_low: float
    predicted_close: float
    inference_latency_ms: float
    created_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    horizon_rows: List[Dict[str, Any]] = field(default_factory=list)

    def to_record(self) -> Dict[str, Any]:
        payload = asdict(self)
        for key in ("input_data_timestamp", "prediction_timestamp", "expiry_timestamp", "created_at_utc"):
            val = payload[key]
            if isinstance(val, datetime):
                payload[key] = val.isoformat()
        return payload


class KronosForecastService:
    """Backward-compatible wrapper around KronosPredictorAdapter."""

    def __init__(self, loaded_kronos: LoadedKronos, settings: Optional[Settings] = None):
        self.loaded = loaded_kronos
        self.settings = settings or get_settings()
        self._adapter = KronosPredictorAdapter(settings=self.settings, loaded=loaded_kronos)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kronos-infer")
        self._infer_lock = asyncio.Lock()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    @property
    def is_busy(self) -> bool:
        return self._infer_lock.locked()

    def predict_sync(
        self,
        candles_df: pd.DataFrame,
        *,
        symbol: str,
        interval_seconds: int,
        context_length: Optional[int] = None,
        prediction_length: Optional[int] = None,
        sample_count: Optional[int] = None,
        **_kwargs: Any,
    ) -> ForecastResult:
        pred_len = int(prediction_length or self.settings.prediction_length)
        snap = MarketSnapshot.from_candles_df(
            candles_df,
            symbol=symbol,
            interval_seconds=interval_seconds,
            prediction_length=pred_len,
        )
        req = ForecastRequest(
            opportunity_id=snap.opportunity_id,
            symbol=symbol,
            timeframe=snap.timeframe,
            interval_seconds=interval_seconds,
            candles_df=snap.candles_df,
            cutoff_candle_open_ts=snap.cutoff_candle_open_ts,
            cutoff_candle_close_ts=snap.cutoff_candle_close_ts,
            target_candle_open_ts=snap.target_candle_open_ts,
            target_expiry_ts=snap.target_expiry_ts,
            reference_price=snap.reference_price,
            context_length=int(context_length or self.settings.effective_kronos_context),
            prediction_length=pred_len,
        )
        std = self._adapter.predict(req, sample_count=sample_count)
        return ForecastResult(
            symbol=symbol,
            interval_seconds=interval_seconds,
            model_name=std.model_name,
            device=std.device,
            context_length=std.context_length,
            prediction_length=std.prediction_length,
            sample_count=int(sample_count or self.settings.sample_count),
            input_data_timestamp=std.historical_cutoff_open_ts,
            prediction_timestamp=std.target_candle_open_ts,
            expiry_timestamp=std.target_expiry_ts,
            reference_close=std.reference_price,
            predicted_open=float(std.predicted_open or std.predicted_price or 0.0),
            predicted_high=float(std.predicted_high or std.predicted_price or 0.0),
            predicted_low=float(std.predicted_low or std.predicted_price or 0.0),
            predicted_close=float(std.predicted_close or std.predicted_price or 0.0),
            inference_latency_ms=std.inference_latency_ms,
            created_at_utc=std.prediction_created_ts,
            horizon_rows=std.horizon_rows,
        )

    async def predict_async(
        self,
        candles_df: pd.DataFrame,
        *,
        symbol: str,
        interval_seconds: int,
        skip_if_busy: bool = True,
        **kwargs: Any,
    ) -> Optional[ForecastResult]:
        if skip_if_busy and self._infer_lock.locked():
            logger.warning("Skipping overlapping Kronos inference request for %s.", symbol)
            return None
        async with self._infer_lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._executor,
                lambda: self.predict_sync(
                    candles_df,
                    symbol=symbol,
                    interval_seconds=interval_seconds,
                    **kwargs,
                ),
            )

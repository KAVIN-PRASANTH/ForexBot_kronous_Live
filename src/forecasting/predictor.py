"""Non-blocking Kronos prediction service running on a dedicated single-flight executor."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import torch

from config.settings import Settings, get_settings
from src.forecasting.kronos_loader import LoadedKronos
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
    """Runs Kronos inference off the asyncio loop and prevents overlapping inference requests."""

    def __init__(self, loaded_kronos: LoadedKronos, settings: Optional[Settings] = None):
        self.loaded = loaded_kronos
        self.settings = settings or get_settings()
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
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> ForecastResult:
        """Synchronously generate a Kronos forecast from historical OHLC candles."""
        if candles_df is None or candles_df.empty:
            raise ValueError("Cannot generate Kronos prediction from an empty candle DataFrame.")

        req_ctx = int(context_length or self.settings.historical_candle_count)
        effective_ctx = min(req_ctx, self.loaded.max_context, len(candles_df))
        if effective_ctx < 8:
            raise ValueError(f"Need at least 8 completed candles for inference, got {len(candles_df)}.")

        pred_len = int(prediction_length or self.settings.prediction_length)
        samples = int(sample_count or self.settings.sample_count)
        temp = float(temperature if temperature is not None else self.settings.sampling_temperature)
        p_val = float(top_p if top_p is not None else self.settings.sampling_top_p)
        k_val = int(top_k if top_k is not None else self.settings.sampling_top_k)

        window = candles_df.iloc[-effective_ctx:].copy().reset_index(drop=True)
        window["timestamp"] = pd.to_datetime(window["timestamp"], utc=True)

        # Preserve only genuine columns; let Kronos handle missing volume/amount natively
        input_cols = ["open", "high", "low", "close"]
        if "volume" in window.columns and window["volume"].notna().all():
            input_cols.append("volume")
            if "amount" in window.columns and window["amount"].notna().all():
                input_cols.append("amount")

        x_df = window[input_cols].copy()
        x_timestamp = pd.Series(window["timestamp"].dt.tz_convert("UTC"))
        last_input_ts = window["timestamp"].iloc[-1].to_pydatetime()
        reference_close = float(window["close"].iloc[-1])

        future_timestamps = [
            last_input_ts + timedelta(seconds=interval_seconds * step)
            for step in range(1, pred_len + 1)
        ]
        y_timestamp = pd.Series(pd.to_datetime(future_timestamps, utc=True))

        t0 = time.perf_counter()
        with torch.no_grad():
            pred_df = self.loaded.predictor.predict(  # type: ignore[attr-defined]
                df=x_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=temp,
                top_k=k_val,
                top_p=p_val,
                sample_count=samples,
                verbose=False,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        horizon_rows: List[Dict[str, Any]] = []
        for idx, (ts_val, row) in enumerate(pred_df.iterrows(), start=1):
            ts_dt = pd.Timestamp(ts_val).to_pydatetime()
            horizon_rows.append(
                {
                    "step": idx,
                    "timestamp": ts_dt.isoformat(),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                }
            )

        target_row = pred_df.iloc[-1]
        pred_open = float(target_row["open"])
        pred_high = float(target_row["high"])
        pred_low = float(target_row["low"])
        pred_close = float(target_row["close"])
        target_ts = future_timestamps[-1]
        expiry_ts = target_ts + timedelta(seconds=interval_seconds)

        return ForecastResult(
            symbol=symbol,
            interval_seconds=interval_seconds,
            model_name=self.loaded.model_short_name,
            device=self.loaded.device,
            context_length=effective_ctx,
            prediction_length=pred_len,
            sample_count=samples,
            input_data_timestamp=last_input_ts,
            prediction_timestamp=target_ts,
            expiry_timestamp=expiry_ts,
            reference_close=reference_close,
            predicted_open=pred_open,
            predicted_high=max(pred_high, pred_open, pred_close),
            predicted_low=min(pred_low, pred_open, pred_close),
            predicted_close=pred_close,
            inference_latency_ms=round(latency_ms, 2),
            horizon_rows=horizon_rows,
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
        """Run Kronos prediction in background executor without overlapping requests."""
        if skip_if_busy and self._infer_lock.locked():
            logger.warning("Skipping overlapping Kronos inference request for %s (previous inference running).", symbol)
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


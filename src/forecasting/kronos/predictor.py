"""Standardized BasePredictor adapter for the official Kronos foundation model."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pandas as pd
import torch

from config.settings import Settings, get_settings
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.direction import DirectionClassifier
from src.forecasting.kronos.loader import LoadedKronos, load_kronos_once, unload_kronos_cache
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.utils.logger import get_logger

logger = get_logger("forecasting.kronos.predictor")


class KronosPredictorAdapter(BasePredictor):
    engine_id = "KRONOS"
    model_key = "kronos"

    def __init__(self, settings: Optional[Settings] = None, loaded: Optional[LoadedKronos] = None):
        self.settings = settings or get_settings()
        self.loaded: Optional[LoadedKronos] = loaded
        self.classifier = DirectionClassifier(self.settings.direction_neutral_threshold_pct)

    def load_model(self) -> None:
        if self.loaded is None:
            self.loaded = load_kronos_once(self.settings)

    def unload_model(self) -> None:
        self.loaded = None
        unload_kronos_cache()

    def health_check(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "model_key": self.model_key,
            "loaded": self.loaded is not None,
            "model_name": self.loaded.model_short_name if self.loaded else self.settings.model_short_name,
            "model_version": self.loaded.model_repo if self.loaded else self.settings.kronos_model,
            "device": self.loaded.device if self.loaded else self.settings.effective_kronos_device,
            "load_time_seconds": self.loaded.load_time_seconds if self.loaded else None,
        }

    def predict(self, request: ForecastRequest, *, sample_count: Optional[int] = None) -> StandardForecast:
        if self.loaded is None:
            self.load_model()
        assert self.loaded is not None

        df = request.candles_df
        if df is None or df.empty:
            raise ValueError("KronosPredictorAdapter received empty candles_df.")

        effective_ctx = min(
            int(request.context_length or self.settings.effective_kronos_context),
            self.loaded.max_context,
            len(df),
        )
        if effective_ctx < 8:
            raise ValueError(f"Kronos requires at least 8 completed candles, got {len(df)}.")

        pred_len = max(1, int(request.prediction_length or self.settings.prediction_length))
        samples = int(sample_count or self.settings.sample_count)
        window = df.iloc[-effective_ctx:].copy().reset_index(drop=True)
        window["timestamp"] = pd.to_datetime(window["timestamp"], utc=True)

        input_cols = ["open", "high", "low", "close"]
        if "volume" in window.columns and window["volume"].notna().all():
            input_cols.append("volume")
            if "amount" in window.columns and window["amount"].notna().all():
                input_cols.append("amount")

        x_df = window[input_cols].copy()
        x_timestamp = pd.Series(window["timestamp"].dt.tz_convert("UTC"))
        last_open_ts = window["timestamp"].iloc[-1].to_pydatetime()
        ref_close = float(request.reference_price or window["close"].iloc[-1])

        future_timestamps = [
            last_open_ts + timedelta(seconds=request.interval_seconds * step)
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
                T=self.settings.sampling_temperature,
                top_k=self.settings.sampling_top_k,
                top_p=self.settings.sampling_top_p,
                sample_count=samples,
                verbose=False,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        horizon_rows = []
        for idx, (ts_val, row) in enumerate(pred_df.iterrows(), start=1):
            horizon_rows.append(
                {
                    "step": idx,
                    "timestamp": pd.Timestamp(ts_val).to_pydatetime().isoformat(),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                }
            )

        target_row = pred_df.iloc[-1]
        pred_open = float(target_row["open"])
        pred_close = float(target_row["close"])
        pred_high = max(float(target_row["high"]), pred_open, pred_close)
        pred_low = min(float(target_row["low"]), pred_open, pred_close)

        sig = self.classifier.classify(pred_close, ref_close)
        now_utc = datetime.now(timezone.utc)
        status = PredictionStatus.STALE if now_utc >= request.target_expiry_ts else PredictionStatus.OK

        return StandardForecast(
            prediction_id=f"{self.engine_id}:{request.opportunity_id}:{uuid.uuid4().hex[:8]}",
            opportunity_id=request.opportunity_id,
            engine_id=self.engine_id,
            model_name=self.loaded.model_short_name,
            model_version=self.loaded.model_repo,
            device=self.loaded.device,
            symbol=request.symbol,
            timeframe=request.timeframe,
            interval_seconds=request.interval_seconds,
            context_length=effective_ctx,
            prediction_length=pred_len,
            historical_cutoff_open_ts=request.cutoff_candle_open_ts,
            historical_cutoff_close_ts=request.cutoff_candle_close_ts,
            target_candle_open_ts=request.target_candle_open_ts,
            target_expiry_ts=request.target_expiry_ts,
            prediction_created_ts=now_utc,
            reference_price=ref_close,
            predicted_price=pred_close,
            predicted_direction=sig.direction,
            predicted_pct_change=sig.pct_change,
            inference_latency_ms=latency_ms,
            status=status,
            uncertainty=None,
            predicted_open=pred_open,
            predicted_high=pred_high,
            predicted_low=pred_low,
            predicted_close=pred_close,
            horizon_rows=horizon_rows,
        )

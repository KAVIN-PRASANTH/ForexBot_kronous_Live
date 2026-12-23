"""Standardized BasePredictor adapter for Amazon Chronos-3 probabilistic forecasting."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from config.settings import Settings, get_settings
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.chronos.loader import LoadedChronos, load_chronos_once, unload_chronos_cache
from src.forecasting.direction import DirectionClassifier
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.utils.logger import get_logger

logger = get_logger("forecasting.chronos.predictor")


class ChronosPredictorAdapter(BasePredictor):
    engine_id = "CHRONOS"
    model_key = "chronos"

    def __init__(self, settings: Optional[Settings] = None, loaded: Optional[LoadedChronos] = None):
        self.settings = settings or get_settings()
        self.loaded: Optional[LoadedChronos] = loaded
        self.classifier = DirectionClassifier(self.settings.direction_neutral_threshold_pct)

    def load_model(self) -> None:
        if self.loaded is None:
            self.loaded = load_chronos_once(self.settings)

    def unload_model(self) -> None:
        self.loaded = None
        unload_chronos_cache()

    def health_check(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "model_key": self.model_key,
            "loaded": self.loaded is not None,
            "model_name": self.loaded.model_short_name if self.loaded else self.settings.chronos_config.short_name,
            "model_version": self.loaded.model_repo if self.loaded else self.settings.chronos_model,
            "device": self.loaded.device if self.loaded else self.settings.chronos_device,
            "load_time_seconds": self.loaded.load_time_seconds if self.loaded else None,
        }

    def predict(self, request: ForecastRequest) -> StandardForecast:
        if self.loaded is None:
            self.load_model()
        assert self.loaded is not None

        df = request.candles_df
        if df is None or df.empty:
            raise ValueError("ChronosPredictorAdapter received empty candles_df.")

        cfg = self.settings.chronos_config
        effective_ctx = min(
            int(request.context_length or cfg.context_length),
            self.loaded.max_context,
            len(df),
        )
        if effective_ctx < 8:
            raise ValueError(f"Chronos requires at least 8 completed candles, got {len(df)}.")

        pred_len = max(1, int(request.prediction_length or cfg.prediction_length))
        window = df.iloc[-effective_ctx:].copy().reset_index(drop=True)
        close_arr = window["close"].to_numpy(dtype=np.float32)
        ref_close = float(request.reference_price or close_arr[-1])

        if cfg.use_ohlc_covariates and all(c in window.columns for c in ("open", "high", "low")):
            model_inputs: Any = [
                {
                    "target": close_arr,
                    "past_covariates": {
                        "open": window["open"].to_numpy(dtype=np.float32),
                        "high": window["high"].to_numpy(dtype=np.float32),
                        "low": window["low"].to_numpy(dtype=np.float32),
                    },
                }
            ]
        else:
            model_inputs = [torch.tensor(close_arr, dtype=torch.float32)]

        quantile_levels: List[float] = list(cfg.quantile_levels)
        t0 = time.perf_counter()
        pipe = self.loaded.pipeline
        try:
            q_list, m_list = pipe.predict_quantiles(  # type: ignore[attr-defined]
                model_inputs,
                prediction_length=pred_len,
                quantile_levels=quantile_levels,
                cross_learning=cfg.cross_learning,
                context_upsampling=cfg.context_upsampling,
            )
        except TypeError:
            # Fallback signature for Chronos-2 / Chronos-Bolt / original Chronos pipelines
            q_list, m_list = pipe.predict_quantiles(  # type: ignore[attr-defined]
                [torch.tensor(close_arr, dtype=torch.float32)],
                prediction_length=pred_len,
                quantile_levels=quantile_levels,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        q_tensor = q_list[0] if isinstance(q_list, list) else q_list
        m_tensor = m_list[0] if isinstance(m_list, list) else m_list
        q_np = q_tensor.detach().cpu().numpy()
        m_np = m_tensor.detach().cpu().numpy()

        # Shape may be (n_variates=1, horizon, n_q) or (horizon, n_q)
        if q_np.ndim == 3:
            q_np = q_np[0]
        if m_np.ndim >= 2:
            m_np = m_np.reshape(-1)

        target_median = float(m_np[-1])
        target_qs = q_np[-1]
        q_map: Dict[str, float] = {
            f"q{int(round(lvl * 100)):02d}": float(val)
            for lvl, val in zip(quantile_levels, target_qs)
        }
        if "q25" in q_map and "q75" in q_map:
            q_map["iqr"] = round(q_map["q75"] - q_map["q25"], 6)
        if "q10" in q_map and "q90" in q_map:
            q_map["spread_80"] = round(q_map["q90"] - q_map["q10"], 6)

        sig = self.classifier.classify(target_median, ref_close)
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
            predicted_price=target_median,
            predicted_direction=sig.direction,
            predicted_pct_change=sig.pct_change,
            inference_latency_ms=latency_ms,
            status=status,
            uncertainty=q_map,
            predicted_close=target_median,
        )


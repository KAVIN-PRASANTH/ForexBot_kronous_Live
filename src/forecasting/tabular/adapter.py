"""Shared BasePredictor adapter and thread-safe singleton loader helpers for GBDT models."""
from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import pandas as pd

from config.settings import Settings, get_settings
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.direction import DirectionClassifier
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.forecasting.tabular.trainer import (
    TrainedTabularBundle,
    load_trained_bundle,
    predict_from_bundle,
    train_tabular_model,
)
from src.utils.logger import get_logger

logger = get_logger("forecasting.tabular.adapter")

_GBDT_CACHE_LOCK = threading.Lock()
_GBDT_LOADED_CACHE: Dict[Tuple[str, str, str, int, int], TrainedTabularBundle] = {}


def load_gbdt_once(
    model_key: str,
    settings: Optional[Settings] = None,
    *,
    symbol: Optional[str] = None,
    interval_seconds: Optional[int] = None,
    prediction_length: Optional[int] = None,
    bootstrap_df: Optional[pd.DataFrame] = None,
) -> Optional[TrainedTabularBundle]:
    """Load persisted GBDT artifact once per cache key, optionally training from bootstrap_df if absent."""
    cfg = settings or get_settings()
    sym = symbol or cfg.deriv_symbol or "R_100"
    iv = int(interval_seconds or cfg.candle_interval_seconds)
    plen = int(prediction_length or cfg.prediction_length)
    cache_key = (model_key.strip().lower(), str(cfg.model_cache_dir(model_key)), sym, iv, plen)

    with _GBDT_CACHE_LOCK:
        cached = _GBDT_LOADED_CACHE.get(cache_key)
        if cached is not None:
            return cached

        bundle = load_trained_bundle(
            model_key,
            settings=cfg,
            symbol=sym,
            interval_seconds=iv,
            prediction_length=plen,
        )
        if bundle is not None:
            _GBDT_LOADED_CACHE[cache_key] = bundle
            return bundle

        if bootstrap_df is not None and len(bootstrap_df) >= 100:
            _, bundle = train_tabular_model(
                model_key,
                bootstrap_df,
                settings=cfg,
                symbol=sym,
                interval_seconds=iv,
                prediction_length=plen,
                save_artifacts=True,
            )
            _GBDT_LOADED_CACHE[cache_key] = bundle
            return bundle

    return None


def unload_gbdt_cache(model_key: Optional[str] = None) -> None:
    with _GBDT_CACHE_LOCK:
        if model_key is None:
            _GBDT_LOADED_CACHE.clear()
        else:
            norm = model_key.strip().lower()
            for k in [k for k in _GBDT_LOADED_CACHE if k[0] == norm]:
                _GBDT_LOADED_CACHE.pop(k, None)


class BaseGBDTPredictorAdapter(BasePredictor):
    engine_id: str = "GBDT"
    model_key: str = "gbdt"
    short_name: str = "GBDT"

    def __init__(self, settings: Optional[Settings] = None, loaded: Optional[TrainedTabularBundle] = None):
        self.settings = settings or get_settings()
        self.loaded: Optional[TrainedTabularBundle] = loaded
        self.classifier = DirectionClassifier(self.settings.direction_neutral_threshold_pct)
        self._ephemeral_trained: bool = False

    def load_model(self, bootstrap_df: Optional[pd.DataFrame] = None) -> None:
        if self.loaded is None:
            self.loaded = load_gbdt_once(self.model_key, self.settings, bootstrap_df=bootstrap_df)

    def fit_in_memory(
        self,
        candles_df: pd.DataFrame,
        *,
        symbol: str = "R_100",
        interval_seconds: int = 60,
        prediction_length: int = 1,
    ) -> None:
        """Chronological in-memory training strictly from historical slice (e.g. walk-forward folds)."""
        _, bundle = train_tabular_model(
            self.model_key,
            candles_df,
            settings=self.settings,
            symbol=symbol,
            interval_seconds=interval_seconds,
            prediction_length=prediction_length,
            save_artifacts=False,
        )
        self.loaded = bundle
        self._ephemeral_trained = True

    def unload_model(self) -> None:
        self.loaded = None
        unload_gbdt_cache(self.model_key)

    def health_check(self) -> Dict[str, object]:
        gcfg = self.settings.gbdt_config(self.model_key)
        return {
            "engine_id": self.engine_id,
            "model_key": self.model_key,
            "loaded": self.loaded is not None,
            "model_name": self.loaded.model_name if self.loaded else self.short_name,
            "model_version": self.loaded.model_version if self.loaded else gcfg.model_key,
            "device": self.loaded.device if self.loaded else gcfg.device,
            "load_time_seconds": self.loaded.load_time_seconds if self.loaded else None,
            "val_directional_acc_pct": (self.loaded.metadata.get("val_directional_acc_pct") if self.loaded else None),
            "trained_in_memory": bool(self.loaded.trained_in_memory) if self.loaded else False,
        }

    def predict(self, request: ForecastRequest) -> StandardForecast:
        df = request.candles_df
        if df is None or df.empty:
            raise ValueError(f"{self.short_name} received empty candles_df.")

        if self.loaded is None:
            self.load_model()
        if self.loaded is None:
            # Cold-start causal fallback fit strictly from historical context window in request
            if len(df) < 100:
                raise RuntimeError(
                    f"No persisted {self.short_name} weights found and only {len(df)} bars provided (need >= 100 to train)."
                )
            self.fit_in_memory(
                df,
                symbol=request.symbol,
                interval_seconds=request.interval_seconds,
                prediction_length=request.prediction_length,
            )

        assert self.loaded is not None
        gcfg = self.settings.gbdt_config(self.model_key)
        effective_ctx = min(int(request.context_length or gcfg.context_length), len(df))
        if effective_ctx < 20:
            raise ValueError(f"{self.short_name} requires at least 20 candles, got {len(df)}.")

        window = df.iloc[-effective_ctx:].copy().reset_index(drop=True)
        window["timestamp"] = pd.to_datetime(window["timestamp"], utc=True)
        ref_close = float(request.reference_price or window["close"].iloc[-1])

        t0 = time.perf_counter()
        pred_close, _, uncertainty = predict_from_bundle(
            self.loaded,
            window,
            interval_seconds=request.interval_seconds,
            reference_price=ref_close,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        sig = self.classifier.classify(pred_close, ref_close)
        now_utc = datetime.now(timezone.utc)
        status = PredictionStatus.STALE if now_utc >= request.target_expiry_ts else PredictionStatus.OK

        return StandardForecast(
            prediction_id=f"{self.engine_id}:{request.opportunity_id}:{uuid.uuid4().hex[:8]}",
            opportunity_id=request.opportunity_id,
            engine_id=self.engine_id,
            model_name=self.loaded.model_name,
            model_version=self.loaded.model_version,
            device=self.loaded.device,
            symbol=request.symbol,
            timeframe=request.timeframe,
            interval_seconds=request.interval_seconds,
            context_length=effective_ctx,
            prediction_length=max(1, int(request.prediction_length)),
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
            uncertainty=uncertainty,
            predicted_open=ref_close,
            predicted_high=max(ref_close, pred_close),
            predicted_low=min(ref_close, pred_close),
            predicted_close=pred_close,
        )


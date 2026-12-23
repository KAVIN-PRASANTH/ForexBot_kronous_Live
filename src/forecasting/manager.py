"""Concurrent bounded inference orchestrator with per-model isolation and stale rejection."""
from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Awaitable, Callable, Dict, Iterable, Optional

from config.settings import Settings, get_settings
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.registry import PredictorRegistry
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.market_data.dispatcher import MarketSnapshot
from src.utils.logger import get_logger

logger = get_logger("forecasting.manager")


class ForecastManager:
    """Runs enabled predictors concurrently (or sequentially) without blocking the event loop."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        predictors: Optional[Dict[str, BasePredictor]] = None,
        registry: Optional[PredictorRegistry] = None,
    ):
        self.settings = settings or get_settings()
        self.registry = registry or PredictorRegistry()
        if predictors is not None:
            self.predictors: Dict[str, BasePredictor] = {k.lower(): v for k, v in predictors.items()}
        else:
            self.predictors = self.registry.create_enabled(self.settings.enabled_model_list, self.settings)

        self._executors: Dict[str, ThreadPoolExecutor] = {
            k: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"infer-{k}")
            for k in self.predictors
        }
        self._locks: Dict[str, asyncio.Lock] = {k: asyncio.Lock() for k in self.predictors}

    def load_all(self) -> Dict[str, dict]:
        """Load all enabled models once at startup and return health telemetry."""
        health: Dict[str, dict] = {}
        for key, predictor in self.predictors.items():
            try:
                predictor.load_model()
                health[key] = predictor.health_check()
            except Exception as exc:
                logger.error("Failed loading model '%s': %s", key, exc, exc_info=True)
                health[key] = {"model_key": key, "loaded": False, "error": str(exc)}
        return health

    def close(self) -> None:
        for ex in self._executors.values():
            ex.shutdown(wait=False, cancel_futures=True)
        for pred in self.predictors.values():
            try:
                pred.unload_model()
            except Exception:
                pass

    def _context_length_for(self, key: str) -> int:
        if key == "kronos":
            return self.settings.effective_kronos_context
        if key == "chronos":
            return self.settings.chronos_context_length
        if key in ("xgboost", "lightgbm", "catboost"):
            return self.settings.gbdt_config(key).context_length
        return self.settings.historical_candle_count

    def _build_request(self, key: str, snapshot: MarketSnapshot) -> ForecastRequest:
        return ForecastRequest(
            opportunity_id=snapshot.opportunity_id,
            symbol=snapshot.symbol,
            timeframe=snapshot.timeframe,
            interval_seconds=snapshot.interval_seconds,
            candles_df=snapshot.snapshot_copy_df(),
            cutoff_candle_open_ts=snapshot.cutoff_candle_open_ts,
            cutoff_candle_close_ts=snapshot.cutoff_candle_close_ts,
            target_candle_open_ts=snapshot.target_candle_open_ts,
            target_expiry_ts=snapshot.target_expiry_ts,
            reference_price=snapshot.reference_price,
            context_length=self._context_length_for(key),
            prediction_length=snapshot.prediction_length,
            deadline_utc=snapshot.target_expiry_ts,
        )

    def _make_error_forecast(
        self,
        key: str,
        predictor: BasePredictor,
        req: ForecastRequest,
        *,
        status: PredictionStatus,
        reason: str,
        queue_delay_ms: float = 0.0,
    ) -> StandardForecast:
        hc = predictor.health_check()
        return StandardForecast(
            prediction_id=f"{predictor.engine_id}:{req.opportunity_id}:{uuid.uuid4().hex[:8]}",
            opportunity_id=req.opportunity_id,
            engine_id=predictor.engine_id,
            model_name=str(hc.get("model_name") or key),
            model_version=str(hc.get("model_version") or key),
            device=str(hc.get("device") or "unknown"),
            symbol=req.symbol,
            timeframe=req.timeframe,
            interval_seconds=req.interval_seconds,
            context_length=req.context_length,
            prediction_length=req.prediction_length,
            historical_cutoff_open_ts=req.cutoff_candle_open_ts,
            historical_cutoff_close_ts=req.cutoff_candle_close_ts,
            target_candle_open_ts=req.target_candle_open_ts,
            target_expiry_ts=req.target_expiry_ts,
            prediction_created_ts=datetime.now(timezone.utc),
            reference_price=req.reference_price,
            predicted_price=None,
            predicted_direction=None,
            predicted_pct_change=None,
            inference_latency_ms=0.0,
            queue_delay_ms=round(queue_delay_ms, 2),
            status=status,
            error_message=reason,
        )

    async def _run_one(
        self,
        key: str,
        snapshot: MarketSnapshot,
        *,
        timeout_seconds: Optional[float] = None,
        skip_if_busy: bool = True,
        allow_expired: bool = False,
        on_result: Optional[Callable[[str, StandardForecast], Any]] = None,
    ) -> StandardForecast:
        predictor = self.predictors[key]
        req = self._build_request(key, snapshot)
        lock = self._locks[key]
        executor = self._executors[key]

        async def _notify(fc: StandardForecast) -> StandardForecast:
            if on_result is not None:
                try:
                    cb_res = on_result(key, fc)
                    if inspect.isawaitable(cb_res):
                        await cb_res
                except Exception as cb_exc:
                    logger.debug("on_result callback failed for '%s': %s", key, cb_exc)
            return fc

        if skip_if_busy and lock.locked():
            logger.warning("Skipping overlapping inference for '%s' on %s.", key, snapshot.opportunity_id)
            return await _notify(
                self._make_error_forecast(
                    key, predictor, req, status=PredictionStatus.SKIPPED, reason="Previous inference still running"
                )
            )

        enqueued_t = time.perf_counter()
        async with lock:
            now_utc = datetime.now(timezone.utc)
            if not allow_expired and now_utc >= req.target_expiry_ts:
                return await _notify(
                    self._make_error_forecast(
                        key, predictor, req, status=PredictionStatus.STALE, reason="Opportunity already expired before inference"
                    )
                )

            loop = asyncio.get_running_loop()
            timeout = float(timeout_seconds or self.settings.inference_timeout_seconds)

            def _exec() -> tuple[StandardForecast, float]:
                q_delay = (time.perf_counter() - enqueued_t) * 1000.0
                res = predictor.predict(req)
                res.queue_delay_ms = round(q_delay, 2)
                return res, q_delay

            try:
                forecast, _ = await asyncio.wait_for(loop.run_in_executor(executor, _exec), timeout=timeout)
            except asyncio.TimeoutError:
                logger.error("Model '%s' exceeded inference deadline (%.1fs).", key, timeout)
                return await _notify(
                    self._make_error_forecast(
                        key,
                        predictor,
                        req,
                        status=PredictionStatus.FAILED,
                        reason=f"Inference timeout after {timeout:.1f}s",
                        queue_delay_ms=(time.perf_counter() - enqueued_t) * 1000.0,
                    )
                )
            except Exception as exc:
                logger.error("Model '%s' inference failed: %s", key, exc, exc_info=True)
                return await _notify(
                    self._make_error_forecast(
                        key,
                        predictor,
                        req,
                        status=PredictionStatus.FAILED,
                        reason=str(exc),
                        queue_delay_ms=(time.perf_counter() - enqueued_t) * 1000.0,
                    )
                )

            if not allow_expired and forecast.is_expired():
                forecast.status = PredictionStatus.STALE
                forecast.error_message = "Target timestamp passed during inference"
            elif allow_expired and forecast.status == PredictionStatus.STALE:
                forecast.status = PredictionStatus.OK
                forecast.error_message = None
            return await _notify(forecast)

    async def predict_all(
        self,
        snapshot: MarketSnapshot,
        *,
        model_keys: Optional[Iterable[str]] = None,
        timeout_seconds: Optional[float] = None,
        skip_if_busy: bool = True,
        allow_expired: bool = False,
        on_result: Optional[Callable[[str, StandardForecast], Any]] = None,
    ) -> Dict[str, StandardForecast]:
        keys = [k.lower() for k in (model_keys or self.predictors.keys()) if k.lower() in self.predictors]
        if not keys:
            return {}

        if self.settings.parallel_inference and len(keys) > 1:
            results = await asyncio.gather(
                *(
                    self._run_one(
                        k,
                        snapshot,
                        timeout_seconds=timeout_seconds,
                        skip_if_busy=skip_if_busy,
                        allow_expired=allow_expired,
                        on_result=on_result,
                    )
                    for k in keys
                )
            )
            return dict(zip(keys, results))

        out: Dict[str, StandardForecast] = {}
        for k in keys:
            out[k] = await self._run_one(
                k,
                snapshot,
                timeout_seconds=timeout_seconds,
                skip_if_busy=skip_if_busy,
                allow_expired=allow_expired,
                on_result=on_result,
            )
        return out


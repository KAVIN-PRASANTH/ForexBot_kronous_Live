"""Strict chronological walk-forward backtester (zero future leakage) with baselines."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from src.evaluation.metrics import compute_classification_metrics
from src.forecasting.direction import DirectionClassifier
from src.forecasting.predictor import KronosForecastService
from src.utils.logger import get_logger

logger = get_logger("evaluation.backtest")


class WalkForwardBacktester:
    """Evaluates Kronos forecasts sequentially using only candles strictly available at each step."""

    def __init__(
        self,
        forecast_service: KronosForecastService,
        *,
        settings: Optional[Settings] = None,
        classifier: Optional[DirectionClassifier] = None,
    ):
        self.forecast_service = forecast_service
        self.settings = settings or get_settings()
        self.classifier = classifier or DirectionClassifier(self.settings.direction_neutral_threshold_pct)

    def run(
        self,
        candles_df: pd.DataFrame,
        *,
        symbol: str,
        interval_seconds: int,
        context_length: Optional[int] = None,
        prediction_length: int = 1,
        sample_count: Optional[int] = None,
        step: int = 1,
        payout_rate: Optional[float] = None,
        tie_rule: str = "refund",
        momentum_lookback: int = 1,
        seed: int = 42,
        save_report: bool = True,
    ) -> Dict[str, Any]:
        """Run strict walk-forward evaluation across `candles_df`."""
        if candles_df is None or candles_df.empty:
            raise ValueError("Backtest requires non-empty candle DataFrame.")

        df = candles_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)

        ctx = int(context_length or self.settings.historical_candle_count)
        ctx = min(ctx, self.forecast_service.loaded.max_context)
        pred_len = max(1, int(prediction_length))
        stride = max(1, int(step))
        payout = float(payout_rate if payout_rate is not None else self.settings.default_payout_rate)

        min_required = ctx + pred_len
        if len(df) < min_required:
            raise ValueError(
                f"Need at least {min_required} candles (context={ctx} + pred_len={pred_len}), got {len(df)}."
            )

        rng = np.random.default_rng(seed)
        kronos_records: List[Dict[str, Any]] = []
        momentum_records: List[Dict[str, Any]] = []
        random_records: List[Dict[str, Any]] = []

        for end_idx in range(ctx, len(df) - pred_len + 1, stride):
            # Strict causal slice: only bars [end_idx - ctx .. end_idx - 1] exist at forecast time
            history_slice = df.iloc[end_idx - ctx : end_idx].copy().reset_index(drop=True)
            target_row = df.iloc[end_idx + pred_len - 1]

            # Safety assertion preventing future timestamp leakage
            last_hist_ts = history_slice["timestamp"].iloc[-1]
            target_ts = target_row["timestamp"]
            assert last_hist_ts < target_ts, "Leakage detected: history timestamp >= target timestamp"

            forecast = self.forecast_service.predict_sync(
                history_slice,
                symbol=symbol,
                interval_seconds=interval_seconds,
                context_length=ctx,
                prediction_length=pred_len,
                sample_count=sample_count,
            )
            ref_close = float(history_slice["close"].iloc[-1])
            actual_close = float(target_row["close"])

            pred_sig = self.classifier.classify(forecast.predicted_close, ref_close)
            actual_sig = self.classifier.classify(actual_close, ref_close)

            kronos_records.append(
                {
                    "symbol": symbol,
                    "interval_seconds": interval_seconds,
                    "entry_timestamp": forecast.input_data_timestamp.isoformat(),
                    "prediction_timestamp": target_ts.isoformat(),
                    "expiry_timestamp": forecast.expiry_timestamp.isoformat(),
                    "reference_close": ref_close,
                    "predicted_close": forecast.predicted_close,
                    "actual_close": actual_close,
                    "predicted_direction": pred_sig.direction,
                    "actual_direction": actual_sig.direction,
                    "abs_price_error": abs(forecast.predicted_close - actual_close),
                    "inference_latency_ms": forecast.inference_latency_ms,
                }
            )

            # Causal momentum baseline using strictly past bars
            lb = max(1, min(momentum_lookback, len(history_slice) - 1))
            prev_close = float(history_slice["close"].iloc[-1 - lb])
            mom_dir = "UP" if ref_close > prev_close else ("DOWN" if ref_close < prev_close else "NEUTRAL")
            momentum_records.append(
                {
                    "predicted_direction": mom_dir,
                    "actual_direction": actual_sig.direction,
                }
            )

            # Unbiased 50/50 random baseline
            rand_dir = "UP" if float(rng.random()) >= 0.5 else "DOWN"
            random_records.append(
                {
                    "predicted_direction": rand_dir,
                    "actual_direction": actual_sig.direction,
                }
            )

        kronos_metrics = compute_classification_metrics(kronos_records, payout_rate=payout, tie_rule=tie_rule)
        momentum_metrics = compute_classification_metrics(momentum_records, payout_rate=payout, tie_rule=tie_rule)
        random_metrics = compute_classification_metrics(random_records, payout_rate=payout, tie_rule=tie_rule)

        mae = float(np.mean([r["abs_price_error"] for r in kronos_records])) if kronos_records else 0.0
        rmse = float(np.sqrt(np.mean([r["abs_price_error"] ** 2 for r in kronos_records]))) if kronos_records else 0.0

        report: Dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "interval_seconds": interval_seconds,
            "model_name": self.forecast_service.loaded.model_short_name,
            "device": self.forecast_service.loaded.device,
            "context_length": ctx,
            "prediction_length": pred_len,
            "step": stride,
            "total_candles": len(df),
            "sample_size": len(kronos_records),
            "price_error": {"mae": round(mae, 6), "rmse": round(rmse, 6)},
            "kronos": kronos_metrics,
            "baselines": {
                "momentum": {
                    "lookback": momentum_lookback,
                    "directional_accuracy": momentum_metrics["directional_accuracy"],
                    "directional_accuracy_pct": momentum_metrics["directional_accuracy_pct"],
                    "binary_simulation": momentum_metrics["binary_simulation"],
                },
                "random": {
                    "directional_accuracy": random_metrics["directional_accuracy"],
                    "directional_accuracy_pct": random_metrics["directional_accuracy_pct"],
                    "theoretical_accuracy_pct": 50.0,
                    "binary_simulation": random_metrics["binary_simulation"],
                },
            },
        }

        if save_report:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_sym = symbol.replace("/", "_")
            report_path = self.settings.evaluation_data_dir / f"backtest_{safe_sym}_{interval_seconds}s_{stamp}.json"
            steps_path = self.settings.evaluation_data_dir / f"backtest_{safe_sym}_{interval_seconds}s_{stamp}.csv"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            pd.DataFrame(kronos_records).to_csv(steps_path, index=False)
            report["report_path"] = str(report_path)
            report["steps_csv_path"] = str(steps_path)

        return report


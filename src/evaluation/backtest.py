"""Strict chronological walk-forward backtester (zero future leakage) for single & multi-model engines."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from src.ensemble.decision import CombinedDecisionEngine
from src.evaluation.metrics import compute_classification_metrics
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.direction import DirectionClassifier
from src.forecasting.predictor import KronosForecastService
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.market_data.dispatcher import MarketSnapshot
from src.utils.logger import get_logger

logger = get_logger("evaluation.backtest")


class WalkForwardBacktester:
    """Single-model strict chronological walk-forward evaluator (backward-compatible)."""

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
        if candles_df is None or candles_df.empty:
            raise ValueError("Backtest requires non-empty candle DataFrame.")

        df = candles_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)

        ctx = min(int(context_length or self.settings.effective_kronos_context), self.forecast_service.loaded.max_context)
        pred_len = max(1, int(prediction_length))
        stride = max(1, int(step))
        payout = float(payout_rate if payout_rate is not None else self.settings.default_payout_rate)

        min_required = ctx + pred_len
        if len(df) < min_required:
            raise ValueError(f"Need at least {min_required} candles (context={ctx} + pred_len={pred_len}), got {len(df)}.")

        rng = np.random.default_rng(seed)
        kronos_records: List[Dict[str, Any]] = []
        momentum_records: List[Dict[str, Any]] = []
        random_records: List[Dict[str, Any]] = []

        for end_idx in range(ctx, len(df) - pred_len + 1, stride):
            history_slice = df.iloc[end_idx - ctx : end_idx].copy().reset_index(drop=True)
            target_row = df.iloc[end_idx + pred_len - 1]
            assert history_slice["timestamp"].iloc[-1] < target_row["timestamp"], "Leakage detected"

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
                    "prediction_timestamp": target_row["timestamp"].isoformat(),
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

            lb = max(1, min(momentum_lookback, len(history_slice) - 1))
            prev_close = float(history_slice["close"].iloc[-1 - lb])
            mom_dir = "UP" if ref_close > prev_close else ("DOWN" if ref_close < prev_close else "NEUTRAL")
            momentum_records.append({"predicted_direction": mom_dir, "actual_direction": actual_sig.direction})
            random_records.append(
                {"predicted_direction": "UP" if float(rng.random()) >= 0.5 else "DOWN", "actual_direction": actual_sig.direction}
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


class MultiModelWalkForwardBacktester:
    """Walk-forward evaluator comparing all active models, Combined decisions, and agreement-only subsets."""

    def __init__(
        self,
        predictors: Dict[str, BasePredictor],
        *,
        settings: Optional[Settings] = None,
    ):
        self.predictors = {k.lower(): v for k, v in predictors.items()}
        self.settings = settings or get_settings()
        self.classifier = DirectionClassifier(self.settings.direction_neutral_threshold_pct)
        self.decision_engine = CombinedDecisionEngine(
            mode=self.settings.combined_decision_mode,
            min_agreement_count=self.settings.combined_min_agreement_count,
        )
        self.high_vote_engine = CombinedDecisionEngine(
            mode="majority_vote",
            min_agreement_count=self.settings.high_vote_min_agreement_count,
            engine_id="HIGH_VOTE",
        )

    def run(
        self,
        candles_df: pd.DataFrame,
        *,
        symbol: str,
        interval_seconds: int,
        context_length: int = 400,
        prediction_length: int = 1,
        step: int = 5,
        payout_rate: Optional[float] = None,
        tie_rule: str = "refund",
        seed: int = 42,
        save_report: bool = True,
    ) -> Dict[str, Any]:
        if candles_df is None or candles_df.empty:
            raise ValueError("Multi-model backtest requires non-empty candles_df.")
        df = candles_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)

        ctx = int(context_length)
        pred_len = max(1, int(prediction_length))
        stride = max(1, int(step))
        payout = float(payout_rate if payout_rate is not None else self.settings.default_payout_rate)
        if len(df) < ctx + pred_len:
            raise ValueError(f"Need at least {ctx + pred_len} candles, got {len(df)}.")

        for key, pred in self.predictors.items():
            # Fit GBDTs strictly on pre-evaluation prefix [0..ctx-1] to prevent any future leakage
            if hasattr(pred, "fit_in_memory") and ctx >= 70:
                pred.fit_in_memory(
                    df.iloc[:ctx].copy().reset_index(drop=True),
                    symbol=symbol,
                    interval_seconds=interval_seconds,
                    prediction_length=pred_len,
                )
            else:
                pred.load_model()

        rng = np.random.default_rng(seed)
        per_engine_records: Dict[str, List[Dict[str, Any]]] = {
            k.upper(): [] for k in self.predictors.keys()
        }
        per_engine_records["COMBINED"] = []
        per_engine_records["HIGH_VOTE"] = []
        agreed_indices: List[int] = []
        momentum_records: List[Dict[str, Any]] = []
        random_records: List[Dict[str, Any]] = []
        step_rows: List[Dict[str, Any]] = []

        for opp_idx, end_idx in enumerate(range(ctx, len(df) - pred_len + 1, stride)):
            hist = df.iloc[end_idx - ctx : end_idx].copy().reset_index(drop=True)
            target_row = df.iloc[end_idx + pred_len - 1]
            assert hist["timestamp"].iloc[-1] < target_row["timestamp"], "Future data leakage detected"

            snap = MarketSnapshot.from_candles_df(
                hist,
                symbol=symbol,
                interval_seconds=interval_seconds,
                prediction_length=pred_len,
            )
            ref_close = snap.reference_price
            actual_close = float(target_row["close"])
            actual_sig = self.classifier.classify(actual_close, ref_close)

            req = ForecastRequest(
                opportunity_id=snap.opportunity_id,
                symbol=symbol,
                timeframe=snap.timeframe,
                interval_seconds=interval_seconds,
                candles_df=hist,
                cutoff_candle_open_ts=snap.cutoff_candle_open_ts,
                cutoff_candle_close_ts=snap.cutoff_candle_close_ts,
                target_candle_open_ts=snap.target_candle_open_ts,
                target_expiry_ts=snap.target_expiry_ts,
                reference_price=ref_close,
                context_length=ctx,
                prediction_length=pred_len,
            )

            step_forecasts: Dict[str, Optional[StandardForecast]] = {}
            total_latency = 0.0
            for key, pred in self.predictors.items():
                eng_id = key.upper()
                fc = pred.predict(req)
                if fc.predicted_price is not None:
                    fc.status = PredictionStatus.OK
                step_forecasts[eng_id] = fc
                total_latency += float(fc.inference_latency_ms or 0.0)
                per_engine_records[eng_id].append(
                    {
                        "predicted_direction": fc.predicted_direction or "NEUTRAL",
                        "actual_direction": actual_sig.direction,
                        "inference_latency_ms": fc.inference_latency_ms,
                    }
                )

            dec = self.decision_engine.decide(
                step_forecasts,
                now_utc=snap.cutoff_candle_close_ts,
                expected_models=list(step_forecasts.keys()),
            )
            comb_dir = dec.decision if dec.decision in ("UP", "DOWN") else "NEUTRAL"
            per_engine_records["COMBINED"].append(
                {
                    "predicted_direction": comb_dir,
                    "actual_direction": actual_sig.direction,
                    "inference_latency_ms": total_latency,
                }
            )
            hv_dec = self.high_vote_engine.decide(
                step_forecasts,
                now_utc=snap.cutoff_candle_close_ts,
                expected_models=list(step_forecasts.keys()),
            )
            per_engine_records["HIGH_VOTE"].append(
                {
                    "predicted_direction": hv_dec.decision if hv_dec.decision in ("UP", "DOWN") else "NEUTRAL",
                    "actual_direction": actual_sig.direction,
                    "inference_latency_ms": total_latency,
                }
            )
            if dec.decision in ("UP", "DOWN"):
                agreed_indices.append(opp_idx)

            prev_close = float(hist["close"].iloc[-2])
            mom_dir = "UP" if ref_close > prev_close else ("DOWN" if ref_close < prev_close else "NEUTRAL")
            momentum_records.append({"predicted_direction": mom_dir, "actual_direction": actual_sig.direction})
            random_records.append(
                {"predicted_direction": "UP" if float(rng.random()) >= 0.5 else "DOWN", "actual_direction": actual_sig.direction}
            )

            row_entry: Dict[str, Any] = {
                "opportunity_id": snap.opportunity_id,
                "target_timestamp": target_row["timestamp"].isoformat(),
                "reference_close": ref_close,
                "actual_close": actual_close,
                "actual_direction": actual_sig.direction,
            }
            for key in self.predictors.keys():
                fc = step_forecasts.get(key.upper())
                row_entry[f"{key}_pred"] = fc.predicted_price if fc else None
                row_entry[f"{key}_dir"] = fc.predicted_direction if fc else None
            row_entry["combined_decision"] = dec.decision
            row_entry["agreement_status"] = dec.agreement_status.value
            step_rows.append(row_entry)

        total_opps = len(step_rows)
        report: Dict[str, Any] = {
            "simulation_note": "Historical walk-forward simulation; kept strictly separate from actual Deriv demo execution.",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "interval_seconds": interval_seconds,
            "context_length": ctx,
            "prediction_length": pred_len,
            "step": stride,
            "total_opportunities": total_opps,
            "engines": {
                eng: {
                    **compute_classification_metrics(recs, payout_rate=payout, tie_rule=tie_rule),
                    "coverage_pct": round(
                        (sum(1 for r in recs if r["predicted_direction"] in ("UP", "DOWN")) / max(total_opps, 1)) * 100.0,
                        2,
                    ),
                }
                for eng, recs in per_engine_records.items()
                if recs
            },
            "agreement_subset_comparison": {
                "agreed_count": len(agreed_indices),
                "coverage_pct": round((len(agreed_indices) / max(total_opps, 1)) * 100.0, 2),
                "engines": {
                    eng: compute_classification_metrics([recs[i] for i in agreed_indices], payout_rate=payout, tie_rule=tie_rule)
                    for eng, recs in per_engine_records.items()
                    if recs and agreed_indices
                },
            },
            "baselines": {
                "momentum": compute_classification_metrics(momentum_records, payout_rate=payout, tie_rule=tie_rule),
                "random": compute_classification_metrics(random_records, payout_rate=payout, tie_rule=tie_rule),
            },
        }

        if save_report:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_sym = symbol.replace("/", "_")
            report_path = self.settings.evaluation_data_dir / f"multimodel_backtest_{safe_sym}_{interval_seconds}s_{stamp}.json"
            steps_path = self.settings.evaluation_data_dir / f"multimodel_backtest_{safe_sym}_{interval_seconds}s_{stamp}.csv"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            pd.DataFrame(step_rows).to_csv(steps_path, index=False)
            report["report_path"] = str(report_path)
            report["steps_csv_path"] = str(steps_path)

        return report

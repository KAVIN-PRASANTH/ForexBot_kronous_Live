"""Directional classification metrics, binary outcome simulation, and persistent evaluation tracker."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from src.forecasting.direction import DirectionClassifier, DirectionSignal
from src.forecasting.predictor import ForecastResult
from src.utils.logger import get_logger
from src.utils.storage import append_jsonl, load_jsonl, write_jsonl

logger = get_logger("evaluation.metrics")


def compute_classification_metrics(
    records: Iterable[Dict[str, Any]],
    *,
    payout_rate: float = 0.80,
    tie_rule: str = "refund",
) -> Dict[str, Any]:
    """Compute directional accuracy, precision, recall, confusion matrix, latency, and binary simulation."""
    rows = list(records)
    labels = ("UP", "DOWN", "NEUTRAL")
    confusion: Dict[str, Dict[str, int]] = {a: {p: 0 for p in labels} for a in labels}

    decided_correct = 0
    decided_incorrect = 0
    neutral_predictions = 0
    latencies: List[float] = []

    sim_wins = 0
    sim_losses = 0
    sim_ties = 0
    sim_net_units = 0.0

    for rec in rows:
        pred = str(rec.get("predicted_direction", "NEUTRAL")).upper()
        actual = str(rec.get("actual_direction", "NEUTRAL")).upper()
        if pred not in labels:
            pred = "NEUTRAL"
        if actual not in labels:
            actual = "NEUTRAL"

        confusion[actual][pred] += 1

        lat = rec.get("inference_latency_ms")
        if lat is not None and math.isfinite(float(lat)):
            latencies.append(float(lat))

        if pred == "NEUTRAL":
            neutral_predictions += 1
            continue

        if actual == "NEUTRAL":
            sim_ties += 1
            if tie_rule == "loss":
                decided_incorrect += 1
                sim_net_units -= 1.0
            elif tie_rule == "split":
                sim_net_units += (payout_rate - 1.0) * 0.5
            continue

        if pred == actual:
            decided_correct += 1
            sim_wins += 1
            sim_net_units += payout_rate
        else:
            decided_incorrect += 1
            sim_losses += 1
            sim_net_units -= 1.0

    evaluated_directional = decided_correct + decided_incorrect
    directional_accuracy = (decided_correct / evaluated_directional) if evaluated_directional > 0 else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    for cls in ("UP", "DOWN"):
        tp = confusion[cls][cls]
        fp = sum(confusion[a][cls] for a in labels if a != cls)
        fn = sum(confusion[cls][p] for p in labels if p != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(sum(confusion[cls].values())),
        }

    break_even = 1.0 / (1.0 + payout_rate) if payout_rate > 0 else 1.0
    sim_decided = sim_wins + sim_losses
    sim_win_rate = (sim_wins / sim_decided) if sim_decided > 0 else 0.0
    sim_ev_per_unit = (sim_net_units / evaluated_directional) if evaluated_directional > 0 else 0.0

    latency_stats = {
        "count": len(latencies),
        "avg_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "median_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }

    return {
        "sample_size": len(rows),
        "evaluated_directional": evaluated_directional,
        "correct_predictions": decided_correct,
        "incorrect_predictions": decided_incorrect,
        "neutral_predictions": neutral_predictions,
        "directional_accuracy": round(directional_accuracy, 4),
        "directional_accuracy_pct": round(directional_accuracy * 100.0, 2),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "latency_ms": latency_stats,
        "binary_simulation": {
            "payout_rate": payout_rate,
            "tie_rule": tie_rule,
            "break_even_win_rate": round(break_even, 4),
            "wins": sim_wins,
            "losses": sim_losses,
            "ties": sim_ties,
            "win_rate": round(sim_win_rate, 4),
            "net_units": round(sim_net_units, 4),
            "expected_value_per_unit": round(sim_ev_per_unit, 4),
            "disclaimer": "Directional accuracy is not profitability; simulated binary outcomes depend on payout, ties, and timing.",
        },
    }


class EvaluationTracker:
    """Persists predictions and evaluates them against observed completed candles across restarts."""

    def __init__(
        self,
        *,
        symbol: str,
        interval_seconds: int,
        settings: Optional[Settings] = None,
        classifier: Optional[DirectionClassifier] = None,
    ):
        self.settings = settings or get_settings()
        self.symbol = symbol
        self.interval_seconds = int(interval_seconds)
        self.classifier = classifier or DirectionClassifier(self.settings.direction_neutral_threshold_pct)

        self.predictions_jsonl = self.settings.predictions_data_dir / "predictions.jsonl"
        self.predictions_csv = self.settings.predictions_data_dir / "predictions.csv"
        self.evaluations_jsonl = self.settings.evaluation_data_dir / "evaluations.jsonl"
        self.evaluations_csv = self.settings.evaluation_data_dir / "evaluations.csv"
        self.latency_jsonl = self.settings.evaluation_data_dir / "latency.jsonl"

        self._all_predictions: List[Dict[str, Any]] = load_jsonl(self.predictions_jsonl)
        self._all_evaluations: List[Dict[str, Any]] = load_jsonl(self.evaluations_jsonl)

        self._evaluated_keys = {
            self._record_key(r) for r in self._all_evaluations
        }
        self._prediction_keys = {
            self._record_key(r) for r in self._all_predictions
        }

    @staticmethod
    def _record_key(rec: Dict[str, Any]) -> tuple[str, int, str]:
        return (
            str(rec.get("symbol", "")),
            int(rec.get("interval_seconds", 0)),
            str(rec.get("prediction_timestamp", "")),
        )

    def _matches_scope(self, rec: Dict[str, Any]) -> bool:
        return (
            str(rec.get("symbol", "")) == self.symbol
            and int(rec.get("interval_seconds", 0)) == self.interval_seconds
        )

    def pending_predictions(self) -> List[Dict[str, Any]]:
        return [
            r
            for r in self._all_predictions
            if self._matches_scope(r) and self._record_key(r) not in self._evaluated_keys
        ]

    def scoped_evaluations(self) -> List[Dict[str, Any]]:
        return [r for r in self._all_evaluations if self._matches_scope(r)]

    def record_prediction(self, forecast: ForecastResult, direction: DirectionSignal) -> Dict[str, Any]:
        rec = forecast.to_record()
        rec["predicted_direction"] = direction.direction
        rec["predicted_delta"] = direction.price_delta
        rec["predicted_pct_change"] = direction.pct_change

        key = self._record_key(rec)
        if key not in self._prediction_keys:
            self._all_predictions.append(rec)
            self._prediction_keys.add(key)
            append_jsonl(self.predictions_jsonl, rec)
            pd.DataFrame(self._all_predictions).to_csv(self.predictions_csv, index=False)

        append_jsonl(
            self.latency_jsonl,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "symbol": forecast.symbol,
                "interval_seconds": forecast.interval_seconds,
                "model_name": forecast.model_name,
                "device": forecast.device,
                "inference_latency_ms": forecast.inference_latency_ms,
                "sample_count": forecast.sample_count,
                "context_length": forecast.context_length,
            },
        )
        return rec

    def evaluate_against_candles(self, candles_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Match pending predictions against observed completed candles and persist outcomes."""
        if candles_df is None or candles_df.empty:
            return []

        work = candles_df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        candle_by_ts: Dict[pd.Timestamp, float] = {
            pd.Timestamp(ts): float(close) for ts, close in zip(work["timestamp"], work["close"])
        }

        newly_evaluated: List[Dict[str, Any]] = []
        for pred in self.pending_predictions():
            pred_ts = pd.Timestamp(pred["prediction_timestamp"])
            if pred_ts.tzinfo is None:
                pred_ts = pred_ts.tz_localize("UTC")
            else:
                pred_ts = pred_ts.tz_convert("UTC")

            observed_close = candle_by_ts.get(pred_ts)
            if observed_close is None:
                continue

            ref_close = float(pred["reference_close"])
            actual_sig = self.classifier.classify(observed_close, ref_close)
            pred_dir = str(pred["predicted_direction"]).upper()
            is_correct: Optional[bool]
            if pred_dir == "NEUTRAL" or actual_sig.direction == "NEUTRAL":
                is_correct = None
            else:
                is_correct = pred_dir == actual_sig.direction

            eval_rec = {
                "symbol": pred["symbol"],
                "interval_seconds": pred["interval_seconds"],
                "model_name": pred["model_name"],
                "entry_timestamp": pred["input_data_timestamp"],
                "prediction_timestamp": pred["prediction_timestamp"],
                "expiry_timestamp": pred["expiry_timestamp"],
                "reference_close": ref_close,
                "predicted_close": float(pred["predicted_close"]),
                "actual_close": observed_close,
                "predicted_direction": pred_dir,
                "actual_direction": actual_sig.direction,
                "is_correct": is_correct,
                "abs_price_error": abs(float(pred["predicted_close"]) - observed_close),
                "inference_latency_ms": float(pred["inference_latency_ms"]),
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            key = self._record_key(eval_rec)
            self._evaluated_keys.add(key)
            self._all_evaluations.append(eval_rec)
            append_jsonl(self.evaluations_jsonl, eval_rec)
            newly_evaluated.append(eval_rec)

        if newly_evaluated:
            pd.DataFrame(self._all_evaluations).to_csv(self.evaluations_csv, index=False)
            # Rewrite predictions CSV/JSONL if needed is unnecessary; evaluations store settled outcomes
            write_jsonl(self.evaluations_jsonl, self._all_evaluations)

        return newly_evaluated

    def summary(self) -> Dict[str, Any]:
        return compute_classification_metrics(
            self.scoped_evaluations(),
            payout_rate=self.settings.default_payout_rate,
        )


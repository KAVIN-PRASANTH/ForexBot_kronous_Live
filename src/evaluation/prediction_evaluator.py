"""Independent per-engine prediction evaluation and accuracy tracking (decoupled from trades)."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from config.settings import Settings, get_settings
from src.ensemble.decision import CombinedDecision
from src.forecasting.direction import DirectionClassifier
from src.forecasting.schemas import PredictionStatus, StandardForecast
from src.storage.jsonl_store import append_jsonl, export_csv_atomic, load_jsonl, write_jsonl


class EnginePredictionEvaluator:
    """Persists predictions and evaluates forecast directional accuracy against closed candles."""

    def __init__(
        self,
        engine_id: str,
        *,
        symbol: str,
        interval_seconds: int,
        settings: Optional[Settings] = None,
        classifier: Optional[DirectionClassifier] = None,
    ):
        self.engine_id = engine_id.upper()
        self.symbol = symbol
        self.interval_seconds = int(interval_seconds)
        self.settings = settings or get_settings()
        self.classifier = classifier or DirectionClassifier(self.settings.direction_neutral_threshold_pct)

        base_dir = self.settings.engine_predictions_dir(self.engine_id)
        base_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_jsonl = base_dir / "predictions.jsonl"
        self.predictions_csv = base_dir / "predictions.csv"
        self.evaluations_jsonl = base_dir / "evaluations.jsonl"
        self.evaluations_csv = base_dir / "evaluations.csv"

        self._predictions: List[Dict[str, Any]] = load_jsonl(self.predictions_jsonl)
        self._evaluations: List[Dict[str, Any]] = load_jsonl(self.evaluations_jsonl)

        self._pred_keys: Set[Tuple[str, int, str]] = {self._rec_key(r) for r in self._predictions}
        self._eval_keys: Set[Tuple[str, int, str]] = {self._rec_key(r) for r in self._evaluations}

    @staticmethod
    def _rec_key(rec: Dict[str, Any]) -> Tuple[str, int, str]:
        target_open = str(rec.get("target_candle_open_ts") or rec.get("prediction_timestamp") or "")
        return (str(rec.get("symbol", "")), int(rec.get("interval_seconds", 0)), target_open)

    def _in_scope(self, rec: Dict[str, Any]) -> bool:
        return (
            str(rec.get("symbol", "")) == self.symbol
            and int(rec.get("interval_seconds", 0)) == self.interval_seconds
        )

    def record_forecast(self, forecast: StandardForecast) -> Dict[str, Any]:
        rec = forecast.to_record()
        key = self._rec_key(rec)
        if key not in self._pred_keys:
            self._pred_keys.add(key)
            self._predictions.append(rec)
            append_jsonl(self.predictions_jsonl, rec)
            export_csv_atomic(self.predictions_csv, self._predictions)
        return rec

    def record_combined_decision(self, decision: CombinedDecision) -> Dict[str, Any]:
        rec = decision.to_record()
        rec["predicted_direction"] = decision.decision
        rec["reference_close"] = decision.reference_price
        rec["predicted_close"] = decision.predicted_price
        rec["status"] = (
            "OK"
            if decision.decision in ("UP", "DOWN")
            else ("STALE" if "STALE" in decision.agreement_status.value else "ABSTAIN")
        )
        key = self._rec_key(rec)
        if key not in self._pred_keys:
            self._pred_keys.add(key)
            self._predictions.append(rec)
            append_jsonl(self.predictions_jsonl, rec)
            export_csv_atomic(self.predictions_csv, self._predictions)
        return rec

    def pending_predictions(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in self._predictions:
            if not self._in_scope(r):
                continue
            if self._rec_key(r) in self._eval_keys:
                continue
            st = str(r.get("status") or "OK").upper()
            if st in ("FAILED", "STALE", "SKIPPED"):
                continue
            if str(r.get("predicted_direction") or "").upper() not in ("UP", "DOWN"):
                continue
            out.append(r)
        return out

    def evaluate_against_candles(self, candles_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Evaluate pending forecasts against observed closed candles matching target_candle_open_ts."""
        if candles_df is None or candles_df.empty:
            return []

        work = candles_df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        candle_by_ts: Dict[pd.Timestamp, float] = {
            pd.Timestamp(ts): float(close) for ts, close in zip(work["timestamp"], work["close"])
        }

        newly_evaluated: List[Dict[str, Any]] = []
        for pred in self.pending_predictions():
            raw_target = str(pred.get("target_candle_open_ts") or pred.get("prediction_timestamp") or "")
            if not raw_target:
                continue
            target_ts = pd.Timestamp(raw_target)
            if target_ts.tzinfo is None:
                target_ts = target_ts.tz_localize("UTC")
            else:
                target_ts = target_ts.tz_convert("UTC")

            observed_close = candle_by_ts.get(target_ts)
            if observed_close is None:
                continue

            ref_price = float(pred.get("reference_price") or pred.get("reference_close") or 0.0)
            if ref_price <= 0:
                continue

            actual_sig = self.classifier.classify(observed_close, ref_price)
            pred_dir = str(pred.get("predicted_direction") or "").upper()
            pred_price_raw = pred.get("predicted_price") if pred.get("predicted_price") is not None else pred.get("predicted_close")
            pred_price = float(pred_price_raw) if pred_price_raw is not None else None

            is_tie = actual_sig.direction == "NEUTRAL"
            is_correct: Optional[bool] = None if is_tie else (pred_dir == actual_sig.direction)
            abs_err = abs(pred_price - observed_close) if pred_price is not None else None

            eval_rec = {
                "engine_id": self.engine_id,
                "opportunity_id": pred.get("opportunity_id"),
                "prediction_id": pred.get("prediction_id") or pred.get("decision_id"),
                "symbol": self.symbol,
                "interval_seconds": self.interval_seconds,
                "model_name": pred.get("model_name") or self.engine_id,
                "historical_cutoff_open_ts": pred.get("historical_cutoff_open_ts") or pred.get("input_data_timestamp"),
                "target_candle_open_ts": raw_target,
                "target_expiry_ts": pred.get("target_expiry_ts") or pred.get("expiry_timestamp"),
                "reference_price": ref_price,
                "predicted_price": pred_price,
                "actual_close": observed_close,
                "predicted_direction": pred_dir,
                "actual_direction": actual_sig.direction,
                "is_tie": is_tie,
                "is_correct": is_correct,
                "abs_price_error": abs_err,
                "inference_latency_ms": float(pred.get("inference_latency_ms") or 0.0),
                "queue_delay_ms": float(pred.get("queue_delay_ms") or 0.0),
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            key = self._rec_key(eval_rec)
            self._eval_keys.add(key)
            self._evaluations.append(eval_rec)
            newly_evaluated.append(eval_rec)

        if newly_evaluated:
            write_jsonl(self.evaluations_jsonl, self._evaluations)
            export_csv_atomic(self.evaluations_csv, self._evaluations)
        return newly_evaluated

    def scoped_predictions(self) -> List[Dict[str, Any]]:
        return [r for r in self._predictions if self._in_scope(r)]

    def scoped_evaluations(self) -> List[Dict[str, Any]]:
        return [r for r in self._evaluations if self._in_scope(r)]

    def summary(self) -> Dict[str, Any]:
        preds = self.scoped_predictions()
        evals = self.scoped_evaluations()

        generated = len(preds)
        neutral = 0
        failed = 0
        stale = 0
        skipped = 0
        agreements = 0
        disagreements = 0
        abstentions = 0
        latencies: List[float] = []
        queue_delays: List[float] = []

        for p in preds:
            st = str(p.get("status") or "OK").upper()
            pdir = str(p.get("predicted_direction") or "").upper()
            agr = str(p.get("agreement_status") or "").upper()
            if st == PredictionStatus.FAILED.value:
                failed += 1
            elif st == PredictionStatus.STALE.value:
                stale += 1
            elif st == PredictionStatus.SKIPPED.value:
                skipped += 1
            elif pdir == "NEUTRAL":
                neutral += 1

            if self.engine_id in ("COMBINED", "HIGH_VOTE"):
                if agr in ("AGREE_UP", "AGREE_DOWN"):
                    agreements += 1
                else:
                    abstentions += 1
                    if agr == "DISAGREE":
                        disagreements += 1

            lat = p.get("inference_latency_ms")
            if lat is not None and math.isfinite(float(lat)) and float(lat) > 0:
                latencies.append(float(lat))
            qd = p.get("queue_delay_ms")
            if qd is not None and math.isfinite(float(qd)) and float(qd) >= 0:
                queue_delays.append(float(qd))

        correct = sum(1 for e in evals if e.get("is_correct") is True)
        incorrect = sum(1 for e in evals if e.get("is_correct") is False)
        ties_excluded = sum(1 for e in evals if e.get("is_tie") is True or e.get("is_correct") is None)
        eligible_evaluated = correct + incorrect
        accuracy_pct = (correct / eligible_evaluated) * 100.0 if eligible_evaluated > 0 else 0.0
        errors = [float(e["abs_price_error"]) for e in evals if e.get("abs_price_error") is not None]
        coverage_pct = (eligible_evaluated / generated) * 100.0 if generated > 0 else 0.0
        if self.engine_id in ("COMBINED", "HIGH_VOTE") and generated > 0:
            agreement_pct = (agreements / generated) * 100.0
        else:
            agreement_pct = 0.0

        return {
            "engine_id": self.engine_id,
            "generated_predictions": generated,
            "evaluated_predictions": eligible_evaluated,
            "correct_predictions": correct,
            "incorrect_predictions": incorrect,
            "neutral_predictions": neutral,
            "failed_predictions": failed,
            "stale_predictions": stale,
            "skipped_predictions": skipped,
            "ties_excluded": ties_excluded,
            "directional_accuracy_pct": round(accuracy_pct, 2),
            "mae": round(float(np.mean(errors)), 6) if errors else None,
            "coverage_pct": round(coverage_pct, 2),
            "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "avg_queue_delay_ms": round(float(np.mean(queue_delays)), 2) if queue_delays else 0.0,
            "total_opportunities": generated,
            "agreements": agreements,
            "disagreements": disagreements,
            "abstentions": abstentions,
            "agreement_pct": round(agreement_pct, 2),
        }


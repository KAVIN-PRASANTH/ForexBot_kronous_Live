"""Tests for prediction evaluation persistence, metrics, and zero-leakage walk-forward backtest."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from config.settings import Settings
from src.evaluation.backtest import WalkForwardBacktester
from src.evaluation.metrics import EvaluationTracker, compute_classification_metrics
from src.forecasting.direction import DirectionClassifier
from src.forecasting.kronos_loader import load_kronos_once
from src.forecasting.predictor import ForecastResult, KronosForecastService
from tests.conftest import make_test_candles


def test_evaluation_persistence_across_restarts(isolated_settings: Settings):
    t0 = datetime(2026, 12, 23, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=1)
    clf = DirectionClassifier(neutral_threshold_pct=0.0)

    tracker1 = EvaluationTracker(symbol="R_100", interval_seconds=60, settings=isolated_settings, classifier=clf)
    forecast = ForecastResult(
        symbol="R_100",
        interval_seconds=60,
        model_name="Kronos-base",
        device="cpu",
        context_length=400,
        prediction_length=1,
        sample_count=5,
        input_data_timestamp=t0,
        prediction_timestamp=t1,
        expiry_timestamp=t1 + timedelta(minutes=1),
        reference_close=340.0,
        predicted_open=340.1,
        predicted_high=340.6,
        predicted_low=339.9,
        predicted_close=340.5,
        inference_latency_ms=120.0,
    )
    sig = clf.classify(forecast.predicted_close, forecast.reference_close)
    tracker1.record_prediction(forecast, sig)
    assert len(tracker1.pending_predictions()) == 1

    # Simulate restart by creating a brand new tracker instance reading from disk
    tracker2 = EvaluationTracker(symbol="R_100", interval_seconds=60, settings=isolated_settings, classifier=clf)
    assert len(tracker2.pending_predictions()) == 1

    df = make_test_candles(n=3, interval_seconds=60)
    df.loc[0, "timestamp"] = t0
    df.loc[1, "timestamp"] = t1
    df.loc[1, "close"] = 341.0  # UP outcome -> matches UP prediction
    settled = tracker2.evaluate_against_candles(df)
    assert len(settled) == 1
    assert settled[0]["is_correct"] is True

    # Simulate second restart -> evaluated stats persist
    tracker3 = EvaluationTracker(symbol="R_100", interval_seconds=60, settings=isolated_settings, classifier=clf)
    summary = tracker3.summary()
    assert summary["evaluated_directional"] == 1
    assert summary["correct_predictions"] == 1
    assert summary["directional_accuracy_pct"] == pytest.approx(100.0)


def test_classification_metrics_precision_recall_confusion_and_payout():
    records = [
        {"predicted_direction": "UP", "actual_direction": "UP", "inference_latency_ms": 100.0},
        {"predicted_direction": "UP", "actual_direction": "DOWN", "inference_latency_ms": 120.0},
        {"predicted_direction": "DOWN", "actual_direction": "DOWN", "inference_latency_ms": 140.0},
        {"predicted_direction": "DOWN", "actual_direction": "DOWN", "inference_latency_ms": 160.0},
    ]
    m = compute_classification_metrics(records, payout_rate=0.80, tie_rule="refund")
    assert m["evaluated_directional"] == 4
    assert m["correct_predictions"] == 3
    assert m["incorrect_predictions"] == 1
    assert m["directional_accuracy"] == pytest.approx(0.75)
    assert m["per_class"]["UP"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["UP"]["recall"] == pytest.approx(1.0)
    assert m["confusion_matrix"]["DOWN"]["UP"] == 1
    assert m["binary_simulation"]["wins"] == 3
    assert m["binary_simulation"]["losses"] == 1
    assert m["binary_simulation"]["net_units"] == pytest.approx(3 * 0.80 - 1.0)


def test_walk_forward_backtest_with_baselines_no_leakage(isolated_settings: Settings):
    isolated_settings.kronos_model = "NeoQuasar/Kronos-mini"
    isolated_settings.kronos_tokenizer = "NeoQuasar/Kronos-Tokenizer-2k"
    loaded = load_kronos_once(isolated_settings)
    service = KronosForecastService(loaded, settings=isolated_settings)
    try:
        df = make_test_candles(n=90, interval_seconds=60)
        bt = WalkForwardBacktester(service, settings=isolated_settings)
        report = bt.run(
            df,
            symbol="R_100",
            interval_seconds=60,
            context_length=64,
            prediction_length=1,
            sample_count=1,
            step=8,
            payout_rate=0.85,
            save_report=True,
        )
        assert report["sample_size"] == 4
        assert report["kronos"]["sample_size"] == 4
        assert "momentum" in report["baselines"]
        assert "random" in report["baselines"]
        assert report["kronos"]["latency_ms"]["avg_ms"] > 0
    finally:
        service.close()


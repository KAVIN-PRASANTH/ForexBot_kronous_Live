"""Tests for Kronos model loading, official sample inference, async non-blocking execution, and direction."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
import pytest

from config.settings import Settings
from src.forecasting.direction import DirectionClassifier
from src.forecasting.kronos_loader import detect_compute_device, load_kronos_once
from src.forecasting.predictor import KronosForecastService
from tests.conftest import make_test_candles


def test_device_detection_cpu_fallback():
    dev, cuda_ok, _ = detect_compute_device("cuda:0")
    if not cuda_ok:
        assert dev == "cpu"
    auto_dev, _, _ = detect_compute_device("auto")
    assert auto_dev in ("cpu", "cuda:0", "mps")


def test_kronos_singleton_loading_and_official_sample_inference(isolated_settings: Settings):
    # Use Kronos-small for fast validation, plus verify singleton reuse
    isolated_settings.kronos_model = "NeoQuasar/Kronos-small"
    isolated_settings.kronos_tokenizer = "NeoQuasar/Kronos-Tokenizer-base"

    loaded1 = load_kronos_once(isolated_settings)
    loaded2 = load_kronos_once(isolated_settings)
    assert loaded1 is loaded2
    assert loaded1.load_time_seconds >= 0.0

    sample_csv = Path(__file__).resolve().parents[1] / "repositories" / "Kronos" / "tests" / "data" / "regression_input.csv"
    df = pd.read_csv(sample_csv)
    df["timestamp"] = pd.to_datetime(df["timestamps"], utc=True)

    service = KronosForecastService(loaded1, settings=isolated_settings)
    try:
        res = service.predict_sync(
            df.iloc[:400][["timestamp", "open", "high", "low", "close", "volume", "amount"]],
            symbol="SAMPLE_REG",
            interval_seconds=300,
            context_length=400,
            prediction_length=1,
            sample_count=1,
        )
        assert res.predicted_close > 0
        assert res.inference_latency_ms > 0
        assert res.model_name == "Kronos-small"
        assert res.prediction_timestamp == df.iloc[400]["timestamp"].to_pydatetime()
    finally:
        service.close()


@pytest.mark.asyncio
async def test_kronos_base_non_blocking_async_prediction_and_overlap_guard(isolated_settings: Settings):
    isolated_settings.kronos_model = "NeoQuasar/Kronos-base"
    isolated_settings.kronos_tokenizer = "NeoQuasar/Kronos-Tokenizer-base"

    loaded = load_kronos_once(isolated_settings)
    service = KronosForecastService(loaded, settings=isolated_settings)
    candles = make_test_candles(n=400, interval_seconds=60)

    # Confirm event loop remains responsive during inference
    ticks_during_infer = 0

    async def ticker():
        nonlocal ticks_during_infer
        for _ in range(5):
            await asyncio.sleep(0.05)
            ticks_during_infer += 1

    try:
        t_task = asyncio.create_task(ticker())
        f1_task = asyncio.create_task(
            service.predict_async(
                candles,
                symbol="R_100",
                interval_seconds=60,
                context_length=400,
                prediction_length=1,
                sample_count=1,
                skip_if_busy=True,
            )
        )
        # Allow f1_task to acquire lock, then attempt overlapping call
        await asyncio.sleep(0.02)
        f2 = await service.predict_async(
            candles,
            symbol="R_100",
            interval_seconds=60,
            context_length=400,
            prediction_length=1,
            sample_count=1,
            skip_if_busy=True,
        )
        f1 = await f1_task
        await t_task

        assert f1 is not None
        assert f1.predicted_close > 0
        assert f1.inference_latency_ms > 0
        assert ticks_during_infer >= 1
        assert f2 is None
    finally:
        service.close()


def test_direction_classifier_decoupled_logic():
    clf = DirectionClassifier(neutral_threshold_pct=0.001)
    up = clf.classify(predicted_close=100.5, reference_close=100.0)
    assert up.direction == "UP"

    down = clf.classify(predicted_close=99.5, reference_close=100.0)
    assert down.direction == "DOWN"

    neutral = clf.classify(predicted_close=100.05, reference_close=100.0)
    assert neutral.direction == "NEUTRAL"


"""Tests for candle validation, UTC alignment, tick aggregation, and rolling buffer."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.market_data.candle_builder import Candle, CandleBuilder, aggregate_ticks_dataframe, floor_utc_timestamp
from src.market_data.rolling_buffer import RollingCandleBuffer
from src.market_data.validator import validate_and_clean_candles


def test_utc_timestamp_alignment():
    ts = datetime(2026, 12, 23, 14, 2, 47, tzinfo=timezone.utc)
    assert floor_utc_timestamp(ts, 60) == datetime(2026, 12, 23, 14, 2, 0, tzinfo=timezone.utc)
    assert floor_utc_timestamp(ts, 300) == datetime(2026, 12, 23, 14, 0, 0, tzinfo=timezone.utc)
    assert floor_utc_timestamp(ts, 30) == datetime(2026, 12, 23, 14, 2, 30, tzinfo=timezone.utc)


@pytest.mark.parametrize("interval_sec", [30, 60, 300])
def test_candle_aggregation_ohlc_and_incomplete_suppression(interval_sec: int):
    builder = CandleBuilder(symbol="R_100", interval_seconds=interval_sec)
    t0 = datetime(2026, 12, 23, 12, 0, 5, tzinfo=timezone.utc)

    # Ticks inside first interval -> no closed candle emitted yet
    assert builder.process_tick(t0, 100.0) == []
    assert builder.process_tick(t0 + timedelta(seconds=5), 103.5) == []
    assert builder.process_tick(t0 + timedelta(seconds=10), 98.2) == []
    assert builder.process_tick(t0 + timedelta(seconds=15), 101.4) == []
    inc = builder.get_incomplete_candle()
    assert inc is not None and inc.close == pytest.approx(101.4)

    # Duplicate tick ignored
    assert builder.process_tick(t0 + timedelta(seconds=15), 101.4) == []
    assert builder.duplicate_ticks_ignored == 1

    # Tick crossing interval boundary closes first candle
    t_next = floor_utc_timestamp(t0, interval_sec) + timedelta(seconds=interval_sec + 2)
    closed = builder.process_tick(t_next, 102.0)
    assert len(closed) == 1
    c = closed[0]
    assert c.timestamp == floor_utc_timestamp(t0, interval_sec)
    assert c.open == pytest.approx(100.0)
    assert c.high == pytest.approx(103.5)
    assert c.low == pytest.approx(98.2)
    assert c.close == pytest.approx(101.4)
    assert c.tick_count == 4

    # Late tick belonging to closed bucket is ignored without mutating closed history
    assert builder.process_tick(t0 + timedelta(seconds=20), 999.0) == []
    assert builder.late_ticks_ignored == 1


def test_candle_builder_missing_interval_detection_and_flush():
    builder = CandleBuilder(symbol="R_100", interval_seconds=60)
    t0 = datetime(2026, 12, 23, 10, 0, 10, tzinfo=timezone.utc)
    builder.process_tick(t0, 200.0)
    # Jump 3 minutes forward -> 2 missing 1m intervals
    closed = builder.process_tick(t0 + timedelta(minutes=3), 205.0)
    assert len(closed) == 1
    assert builder.missing_intervals_detected == 2

    # Elapsed flush closes open bucket when wall clock passes boundary
    assert builder.flush_if_elapsed(t0 + timedelta(minutes=3, seconds=30)) is None
    flushed = builder.flush_if_elapsed(t0 + timedelta(minutes=4, seconds=0))
    assert flushed is not None and flushed.close == pytest.approx(205.0)


def test_validator_dedup_sort_gap_and_no_volume_fabrication():
    t0 = datetime(2026, 12, 23, 9, 0, 0, tzinfo=timezone.utc)
    raw = pd.DataFrame(
        [
            {"timestamp": t0 + timedelta(minutes=2), "open": 102, "high": 103, "low": 101, "close": 102.5},
            {"timestamp": t0, "open": 100, "high": 101, "low": 99, "close": 100.5},
            {"timestamp": t0, "open": 100, "high": 101, "low": 99, "close": 100.2},  # duplicate
            {"timestamp": t0 + timedelta(minutes=4), "open": -1, "high": 105, "low": 99, "close": 104},  # invalid negative
        ]
    )
    cleaned, report = validate_and_clean_candles(raw, symbol="R_100", interval_seconds=60)
    assert report.is_valid is True
    assert report.out_of_order_fixed == 1
    assert report.duplicates_removed == 1
    assert report.dropped_invalid_rows == 1
    assert report.missing_intervals == 1  # gap at t0 + 1m
    assert list(cleaned.columns) == ["timestamp", "open", "high", "low", "close"]
    assert cleaned.iloc[0]["close"] == pytest.approx(100.2)


def test_rolling_buffer_bounded_capacity_and_merge():
    buf = RollingCandleBuffer(symbol="R_100", interval_seconds=60, max_candles=5)
    t0 = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {"timestamp": t0 + timedelta(minutes=i), "open": 100 + i, "high": 101 + i, "low": 99 + i, "close": 100.5 + i}
            for i in range(6)
        ]
    )
    buf.initialize(df)
    assert len(buf) == 5
    assert buf.latest_close() == pytest.approx(105.5)

    # Append same timestamp updates/keeps bounded; newer timestamp advances
    assert buf.append_candle(Candle(t0 + timedelta(minutes=6), 106, 107, 105, 106.5)) is True
    assert len(buf) == 5
    assert buf.latest_close() == pytest.approx(106.5)


def test_aggregate_ticks_dataframe_30s():
    t0 = datetime(2026, 12, 23, 8, 0, 1, tzinfo=timezone.utc)
    ticks = pd.DataFrame(
        {
            "timestamp": [t0, t0 + timedelta(seconds=10), t0 + timedelta(seconds=31), t0 + timedelta(seconds=62)],
            "price": [10.0, 12.0, 11.5, 13.0],
        }
    )
    candles = aggregate_ticks_dataframe(ticks, interval_seconds=30, drop_incomplete_last=True, now_utc=t0 + timedelta(seconds=65))
    assert len(candles) == 2
    assert candles.iloc[0]["high"] == pytest.approx(12.0)
    assert candles.iloc[1]["close"] == pytest.approx(11.5)


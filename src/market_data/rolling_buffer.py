"""Thread-safe rolling historical candle buffer for Kronos context construction."""
from __future__ import annotations

import threading
from typing import Optional

import pandas as pd

from src.market_data.candle_builder import Candle
from src.market_data.validator import ValidationReport, validate_and_clean_candles


class RollingCandleBuffer:
    """Maintains a chronological, deduplicated rolling window of completed UTC candles."""

    def __init__(self, symbol: str, interval_seconds: int, max_candles: int = 600, is_24_7: Optional[bool] = None):
        if max_candles < 1:
            raise ValueError("max_candles must be >= 1")
        self.symbol = symbol
        self.interval_seconds = int(interval_seconds)
        self.max_candles = int(max_candles)
        self.is_24_7 = is_24_7
        self._lock = threading.RLock()
        self._df = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])
        self.last_report: Optional[ValidationReport] = None

    def initialize(self, df: pd.DataFrame, drop_incomplete_last: bool = False) -> ValidationReport:
        with self._lock:
            cleaned, report = validate_and_clean_candles(
                df,
                symbol=self.symbol,
                interval_seconds=self.interval_seconds,
                is_24_7=self.is_24_7,
                drop_incomplete_last=drop_incomplete_last,
            )
            if len(cleaned) > self.max_candles:
                cleaned = cleaned.iloc[-self.max_candles :].reset_index(drop=True)
            self._df = cleaned
            self.last_report = report
            return report

    def merge_candles(self, df: pd.DataFrame, drop_incomplete_last: bool = False) -> ValidationReport:
        with self._lock:
            if df is None or df.empty:
                return self.last_report or ValidationReport(self.symbol, self.interval_seconds, len(self._df))
            combined = df if self._df.empty else pd.concat([self._df, df], ignore_index=True)
            return self.initialize(combined, drop_incomplete_last=drop_incomplete_last)

    def append_candle(self, candle: Candle) -> bool:
        """Append a completed candle; returns True if it advances or updates the latest bar."""
        row = pd.DataFrame(
            [
                {
                    "timestamp": pd.Timestamp(candle.timestamp).tz_convert("UTC")
                    if pd.Timestamp(candle.timestamp).tzinfo
                    else pd.Timestamp(candle.timestamp, tz="UTC"),
                    "open": float(candle.open),
                    "high": float(candle.high),
                    "low": float(candle.low),
                    "close": float(candle.close),
                }
            ]
        )
        with self._lock:
            prev_ts = self.latest_timestamp()
            self.merge_candles(row, drop_incomplete_last=False)
            new_ts = self.latest_timestamp()
            return prev_ts is None or (new_ts is not None and new_ts > prev_ts)

    def __len__(self) -> int:
        with self._lock:
            return len(self._df)

    def to_dataframe(self, last_n: Optional[int] = None) -> pd.DataFrame:
        with self._lock:
            if self._df.empty:
                return self._df.copy()
            if last_n is not None and last_n > 0 and len(self._df) > last_n:
                return self._df.iloc[-last_n:].reset_index(drop=True).copy()
            return self._df.copy()

    def latest_close(self) -> Optional[float]:
        with self._lock:
            if self._df.empty:
                return None
            return float(self._df["close"].iloc[-1])

    def latest_timestamp(self) -> Optional[pd.Timestamp]:
        with self._lock:
            if self._df.empty:
                return None
            return pd.Timestamp(self._df["timestamp"].iloc[-1])


"""Live tick-to-candle aggregation engine with UTC boundaries and late/duplicate tick handling."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Deque, Dict, List, Optional, Tuple

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("market_data.candle_builder")


def floor_utc_timestamp(ts: datetime, interval_seconds: int) -> datetime:
    """Align any datetime to the left boundary of its UTC candle interval."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    epoch = int(math.floor(ts.timestamp()))
    aligned_epoch = (epoch // interval_seconds) * interval_seconds
    return datetime.fromtimestamp(aligned_epoch, tz=timezone.utc)


@dataclass
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    tick_count: int = 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "tick_count": self.tick_count,
        }


class CandleBuilder:
    """Builds closed UTC OHLC candles from live streaming ticks without emitting incomplete bars."""

    def __init__(self, symbol: str, interval_seconds: int = 60, dedup_window: int = 512):
        if interval_seconds < 1:
            raise ValueError("interval_seconds must be >= 1")
        self.symbol = symbol
        self.interval_seconds = int(interval_seconds)
        self._current: Optional[Candle] = None
        self._last_closed_bucket: Optional[datetime] = None
        self._last_tick_ts: Optional[datetime] = None
        self._seen_ticks: Deque[Tuple[float, float]] = deque(maxlen=dedup_window)
        self._seen_set: set[Tuple[float, float]] = set()

        # Diagnostics counters
        self.ticks_processed: int = 0
        self.duplicate_ticks_ignored: int = 0
        self.late_ticks_ignored: int = 0
        self.missing_intervals_detected: int = 0

    def _remember_tick(self, ts_epoch: float, price: float) -> bool:
        key = (round(ts_epoch, 6), float(price))
        if key in self._seen_set:
            return False
        if len(self._seen_ticks) == self._seen_ticks.maxlen:
            evicted = self._seen_ticks.popleft()
            self._seen_set.discard(evicted)
        self._seen_ticks.append(key)
        self._seen_set.add(key)
        return True

    def process_tick(self, timestamp: datetime, price: float) -> List[Candle]:
        """Consume one tick and return any newly completed candles (0 or 1)."""
        if not math.isfinite(price) or price <= 0:
            logger.warning("Ignoring invalid tick price %s for %s", price, self.symbol)
            return []

        ts = timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp.astimezone(timezone.utc)
        ts_epoch = ts.timestamp()

        if not self._remember_tick(ts_epoch, price):
            self.duplicate_ticks_ignored += 1
            return []

        bucket_ts = floor_utc_timestamp(ts, self.interval_seconds)

        # Late tick belonging to an already-closed candle
        if self._last_closed_bucket is not None and bucket_ts <= self._last_closed_bucket:
            self.late_ticks_ignored += 1
            logger.debug(
                "Ignored late tick for %s at %s (already closed <= %s)",
                self.symbol,
                ts.isoformat(),
                self._last_closed_bucket.isoformat(),
            )
            return []

        # Out-of-order tick inside the same open bucket with older timestamp than latest tick
        if self._last_tick_ts is not None and ts < self._last_tick_ts and self._current and bucket_ts == self._current.timestamp:
            self.late_ticks_ignored += 1
            return []

        self.ticks_processed += 1
        self._last_tick_ts = max(self._last_tick_ts, ts) if self._last_tick_ts else ts
        completed: List[Candle] = []

        if self._current is None:
            self._current = Candle(
                timestamp=bucket_ts,
                open=float(price),
                high=float(price),
                low=float(price),
                close=float(price),
                tick_count=1,
            )
            return completed

        if bucket_ts == self._current.timestamp:
            self._current.high = max(self._current.high, float(price))
            self._current.low = min(self._current.low, float(price))
            self._current.close = float(price)
            self._current.tick_count += 1
            return completed

        # New bucket reached -> close current candle
        closed = self._current
        self._last_closed_bucket = closed.timestamp
        completed.append(closed)

        gap_sec = (bucket_ts - closed.timestamp).total_seconds()
        if gap_sec > self.interval_seconds:
            missed = max(0, int(round(gap_sec / self.interval_seconds)) - 1)
            if missed > 0:
                self.missing_intervals_detected += missed
                logger.warning(
                    "Detected %d missing %ds interval(s) on %s between %s and %s",
                    missed,
                    self.interval_seconds,
                    self.symbol,
                    closed.timestamp.isoformat(),
                    bucket_ts.isoformat(),
                )

        self._current = Candle(
            timestamp=bucket_ts,
            open=float(price),
            high=float(price),
            low=float(price),
            close=float(price),
            tick_count=1,
        )
        return completed

    def flush_if_elapsed(self, now_utc: Optional[datetime] = None) -> Optional[Candle]:
        """Close the active candle if current UTC time has passed its interval boundary."""
        if self._current is None:
            return None
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        bucket_end = self._current.timestamp + timedelta(seconds=self.interval_seconds)
        if now >= bucket_end:
            closed = self._current
            self._last_closed_bucket = closed.timestamp
            self._current = None
            return closed
        return None

    def get_incomplete_candle(self) -> Optional[Candle]:
        """Return the in-progress candle for UI display only (never use for closed inference)."""
        return self._current

    def reset_for_backfill(self, latest_closed_timestamp: Optional[datetime]) -> None:
        if latest_closed_timestamp is not None:
            aligned = floor_utc_timestamp(latest_closed_timestamp, self.interval_seconds)
            if self._last_closed_bucket is None or aligned > self._last_closed_bucket:
                self._last_closed_bucket = aligned
            if self._current is not None and self._current.timestamp <= self._last_closed_bucket:
                self._current = None


def aggregate_ticks_dataframe(
    ticks_df: pd.DataFrame,
    interval_seconds: int,
    symbol: str = "UNKNOWN",
    drop_incomplete_last: bool = True,
    now_utc: Optional[datetime] = None,
) -> pd.DataFrame:
    """Convert a DataFrame of ticks (`timestamp`, `price`) into UTC OHLC candles."""
    if ticks_df is None or ticks_df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])

    work = ticks_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    work = work.dropna(subset=["timestamp", "price"]).sort_values("timestamp")
    work = work[work["price"] > 0]
    if work.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])

    builder = CandleBuilder(symbol=symbol, interval_seconds=interval_seconds)
    rows: List[Dict[str, object]] = []
    for ts, price in zip(work["timestamp"], work["price"]):
        for closed in builder.process_tick(ts.to_pydatetime(), float(price)):
            rows.append(
                {
                    "timestamp": closed.timestamp,
                    "open": closed.open,
                    "high": closed.high,
                    "low": closed.low,
                    "close": closed.close,
                }
            )

    if not drop_incomplete_last:
        inc = builder.get_incomplete_candle()
        if inc is not None:
            rows.append(
                {
                    "timestamp": inc.timestamp,
                    "open": inc.open,
                    "high": inc.high,
                    "low": inc.low,
                    "close": inc.close,
                }
            )
    else:
        flushed = builder.flush_if_elapsed(now_utc=now_utc)
        if flushed is not None:
            rows.append(
                {
                    "timestamp": flushed.timestamp,
                    "open": flushed.open,
                    "high": flushed.high,
                    "low": flushed.low,
                    "close": flushed.close,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])
    return pd.DataFrame(rows).drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)


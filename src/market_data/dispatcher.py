"""Immutable market snapshot creation and multi-engine shared dispatch."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, List

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("market_data.dispatcher")


def format_timeframe(interval_seconds: int) -> str:
    if interval_seconds % 60 == 0:
        mins = interval_seconds // 60
        return f"{mins}m"
    return f"{interval_seconds}s"


@dataclass(frozen=True)
class MarketSnapshot:
    """Immutable snapshot of completed UTC candles broadcast to all forecasting engines."""

    opportunity_id: str
    symbol: str
    timeframe: str
    interval_seconds: int
    prediction_length: int
    cutoff_candle_open_ts: datetime
    cutoff_candle_close_ts: datetime
    target_candle_open_ts: datetime
    target_expiry_ts: datetime
    reference_price: float
    candles_df: pd.DataFrame
    created_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_candles_df(
        cls,
        candles_df: pd.DataFrame,
        *,
        symbol: str,
        interval_seconds: int,
        prediction_length: int = 1,
    ) -> "MarketSnapshot":
        if candles_df is None or candles_df.empty:
            raise ValueError("Cannot build MarketSnapshot from empty candles_df.")
        df_copy = candles_df.copy().reset_index(drop=True)
        df_copy["timestamp"] = pd.to_datetime(df_copy["timestamp"], utc=True)

        cutoff_open = df_copy["timestamp"].iloc[-1].to_pydatetime()
        cutoff_close = cutoff_open + timedelta(seconds=interval_seconds)
        target_open = cutoff_open + timedelta(seconds=interval_seconds * prediction_length)
        target_expiry = target_open + timedelta(seconds=interval_seconds)
        ref_price = float(df_copy["close"].iloc[-1])

        opp_id = f"{symbol}:{interval_seconds}:{target_open.strftime('%Y%m%dT%H%M%SZ')}"
        return cls(
            opportunity_id=opp_id,
            symbol=symbol,
            timeframe=format_timeframe(interval_seconds),
            interval_seconds=int(interval_seconds),
            prediction_length=int(prediction_length),
            cutoff_candle_open_ts=cutoff_open,
            cutoff_candle_close_ts=cutoff_close,
            target_candle_open_ts=target_open,
            target_expiry_ts=target_expiry,
            reference_price=ref_price,
            candles_df=df_copy,
        )

    def snapshot_copy_df(self) -> pd.DataFrame:
        return self.candles_df.copy()


SnapshotConsumer = Callable[[MarketSnapshot], Awaitable[None]]


class MarketDataDispatcher:
    """Broadcasts a single shared MarketSnapshot per completed candle to registered consumers."""

    def __init__(self) -> None:
        self._consumers: List[SnapshotConsumer] = []

    def subscribe(self, consumer: SnapshotConsumer) -> None:
        if consumer not in self._consumers:
            self._consumers.append(consumer)

    async def dispatch(self, snapshot: MarketSnapshot) -> None:
        if not self._consumers:
            return
        results = await asyncio.gather(
            *(consumer(snapshot) for consumer in self._consumers),
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, Exception):
                logger.error("MarketSnapshot consumer raised exception: %s", res, exc_info=res)


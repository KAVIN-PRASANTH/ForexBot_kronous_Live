"""Live Deriv market feed orchestrating historical init, tick aggregation, and gap backfill."""
from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable, Optional

import pandas as pd

from config.settings import Settings, get_settings
from src.deriv.client import DerivWebSocketClient, SymbolInfo
from src.deriv.historical import DerivHistoricalFetcher
from src.market_data.candle_builder import Candle, CandleBuilder
from src.market_data.rolling_buffer import RollingCandleBuffer
from src.market_data.validator import ValidationReport
from src.utils.logger import get_logger, redact_sensitive
from src.utils.storage import save_candles_csv

logger = get_logger("deriv.live_feed")

ClosedCandleCallback = Callable[[Candle, RollingCandleBuffer], Awaitable[None]]
TickCallback = Callable[[datetime, float, Optional[Candle]], Awaitable[None]]


class DerivLiveFeed:
    """Coordinates historical startup load, live tick-to-candle aggregation, and reconnect backfill."""

    def __init__(
        self,
        client: DerivWebSocketClient,
        *,
        settings: Optional[Settings] = None,
        symbol: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        historical_count: Optional[int] = None,
    ):
        self.settings = settings or get_settings()
        self.client = client
        self.fetcher = DerivHistoricalFetcher(client)
        self.requested_symbol = symbol if symbol is not None else self.settings.deriv_symbol
        self.interval_seconds = int(interval_seconds or self.settings.candle_interval_seconds)
        self.historical_count = int(historical_count or self.settings.historical_candle_count)

        self.symbol_info: Optional[SymbolInfo] = None
        self.symbol: str = ""
        self.buffer: Optional[RollingCandleBuffer] = None
        self.candle_builder: Optional[CandleBuilder] = None
        self.initial_report: Optional[ValidationReport] = None

        self.latest_tick_price: Optional[float] = None
        self.latest_tick_timestamp: Optional[datetime] = None
        self.backfill_count: int = 0
        self._stop_event = asyncio.Event()
        self._backfill_lock = asyncio.Lock()

    @property
    def historical_csv_path(self) -> Path:
        safe_sym = self.symbol.replace("/", "_")
        return self.settings.historical_data_dir / f"{safe_sym}_{self.interval_seconds}s_historical.csv"

    @property
    def live_csv_path(self) -> Path:
        safe_sym = self.symbol.replace("/", "_")
        return self.settings.historical_data_dir / f"{safe_sym}_{self.interval_seconds}s_live.csv"

    async def initialize(self) -> RollingCandleBuffer:
        """Connect to Deriv, resolve symbol, fetch completed historical candles, and seed buffer."""
        await self.client.connect()
        self.symbol_info = await self.client.resolve_symbol(self.requested_symbol)
        self.symbol = self.symbol_info.symbol
        logger.info(
            "Resolved Deriv symbol %s (%s | market=%s | open=%s)",
            self.symbol,
            self.symbol_info.display_name,
            self.symbol_info.market,
            self.symbol_info.is_available,
        )

        df, report = await self.fetcher.fetch_candles(
            self.symbol,
            interval_seconds=self.interval_seconds,
            count=self.historical_count,
            drop_incomplete_last=True,
            is_24_7=self.symbol_info.is_24_7,
        )
        self.initial_report = report
        buf_size = max(self.settings.rolling_buffer_size, self.historical_count + 50)
        self.buffer = RollingCandleBuffer(
            symbol=self.symbol,
            interval_seconds=self.interval_seconds,
            max_candles=buf_size,
            is_24_7=self.symbol_info.is_24_7,
        )
        self.buffer.initialize(df, drop_incomplete_last=False)
        self.candle_builder = CandleBuilder(symbol=self.symbol, interval_seconds=self.interval_seconds)

        latest_ts = self.buffer.latest_timestamp()
        if latest_ts is not None:
            self.candle_builder.reset_for_backfill(latest_ts.to_pydatetime())
            self.latest_tick_price = self.buffer.latest_close()
            self.latest_tick_timestamp = latest_ts.to_pydatetime()

        if not df.empty:
            save_candles_csv(df, self.historical_csv_path, merge_existing=True)

        self.client.add_reconnect_hook(self.backfill_missing_candles)
        return self.buffer

    async def backfill_missing_candles(self) -> int:
        """Fetch recent completed candles after reconnect or detected gap and merge into buffer."""
        if self.buffer is None or self.symbol_info is None:
            return 0
        async with self._backfill_lock:
            latest_ts = self.buffer.latest_timestamp()
            now_utc = datetime.now(timezone.utc)
            if latest_ts is None:
                bars_needed = self.historical_count
            else:
                gap_seconds = max(0.0, (now_utc - latest_ts.to_pydatetime()).total_seconds())
                bars_needed = min(self.historical_count, max(5, int(gap_seconds // self.interval_seconds) + 3))

            df, _ = await self.fetcher.fetch_candles(
                self.symbol,
                interval_seconds=self.interval_seconds,
                count=bars_needed,
                drop_incomplete_last=True,
                is_24_7=self.symbol_info.is_24_7,
            )
            if df.empty:
                return 0
            before_ts = self.buffer.latest_timestamp()
            self.buffer.merge_candles(df, drop_incomplete_last=False)
            after_ts = self.buffer.latest_timestamp()
            if self.candle_builder and after_ts is not None:
                self.candle_builder.reset_for_backfill(after_ts.to_pydatetime())
            save_candles_csv(df, self.live_csv_path, merge_existing=True)
            added = int((df["timestamp"] > before_ts).sum()) if before_ts is not None else len(df)
            if added > 0:
                self.backfill_count += added
                logger.info("Backfilled %d completed %ds candle(s) for %s.", added, self.interval_seconds, self.symbol)
            return added

    async def run(
        self,
        *,
        on_closed_candle: Optional[ClosedCandleCallback] = None,
        on_tick: Optional[TickCallback] = None,
        max_ticks: Optional[int] = None,
    ) -> None:
        """Stream live ticks, aggregate candles, backfill gaps, and invoke callbacks."""
        if self.buffer is None or self.candle_builder is None:
            await self.initialize()
        assert self.buffer is not None and self.candle_builder is not None

        self._stop_event.clear()
        tick_queue = await self.client.subscribe_ticks(self.symbol)
        seen_ticks = 0

        async def _emit_closed(closed: Candle) -> None:
            assert self.buffer is not None
            advanced = self.buffer.append_candle(closed)
            row_df = pd.DataFrame(
                [
                    {
                        "timestamp": closed.timestamp,
                        "open": closed.open,
                        "high": closed.high,
                        "low": closed.low,
                        "close": closed.close,
                    }
                ]
            )
            save_candles_csv(row_df, self.live_csv_path, merge_existing=True)
            if advanced and on_closed_candle is not None:
                await on_closed_candle(closed, self.buffer)

        try:
            while not self._stop_event.is_set():
                try:
                    event = await asyncio.wait_for(tick_queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    flushed = self.candle_builder.flush_if_elapsed()
                    if flushed is not None:
                        await _emit_closed(flushed)
                    continue

                ts = event["timestamp"]
                price = float(event["price"])
                self.latest_tick_timestamp = ts
                self.latest_tick_price = price
                seen_ticks += 1

                prev_missing = self.candle_builder.missing_intervals_detected
                closed_list = self.candle_builder.process_tick(ts, price)
                if self.candle_builder.missing_intervals_detected > prev_missing:
                    with contextlib.suppress(Exception):
                        await self.backfill_missing_candles()

                for closed in closed_list:
                    await _emit_closed(closed)

                if on_tick is not None:
                    await on_tick(ts, price, self.candle_builder.get_incomplete_candle())

                if max_ticks is not None and seen_ticks >= max_ticks:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Deriv live feed error: %s", redact_sensitive(str(exc)), exc_info=True)
            raise
        finally:
            await self.client.unsubscribe_ticks(self.symbol)

    def stop(self) -> None:
        self._stop_event.set()


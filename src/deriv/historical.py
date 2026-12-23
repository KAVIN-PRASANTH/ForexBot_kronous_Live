"""Historical tick and candle retrieval from Deriv public WebSocket API."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.deriv.client import DerivAPIError, DerivWebSocketClient
from src.market_data.candle_builder import aggregate_ticks_dataframe
from src.market_data.validator import ValidationReport, validate_and_clean_candles
from src.utils.logger import get_logger

logger = get_logger("deriv.historical")

NATIVE_CANDLE_GRANULARITIES = {60, 120, 180, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 86400}


class DerivHistoricalFetcher:
    """Fetches, validates, and formats historical Deriv OHLC data without fabricating volume."""

    def __init__(self, client: DerivWebSocketClient):
        self.client = client

    async def fetch_ticks(
        self,
        symbol: str,
        count: int = 1000,
        *,
        end: int | str = "latest",
        start: Optional[int] = None,
    ) -> pd.DataFrame:
        payload: Dict[str, Any] = {
            "ticks_history": symbol,
            "adjust_start_time": 1,
            "count": max(1, min(int(count), 5000)),
            "end": end,
            "style": "ticks",
        }
        if start is not None:
            payload["start"] = int(start)

        resp = await self.client.request(payload)
        history = resp.get("history")
        if not isinstance(history, dict):
            raise DerivAPIError("Deriv ticks_history response missing 'history' payload", code="InvalidResponse")

        times = history.get("times") or []
        prices = history.get("prices") or []
        if len(times) != len(prices):
            raise DerivAPIError("Mismatched times/prices lengths in Deriv history response", code="InvalidResponse")
        if not times:
            return pd.DataFrame(columns=["timestamp", "price"])

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(times, unit="s", utc=True),
                "price": pd.to_numeric(prices, errors="coerce"),
            }
        )
        return df.dropna(subset=["timestamp", "price"]).sort_values("timestamp").reset_index(drop=True)

    async def fetch_candles(
        self,
        symbol: str,
        interval_seconds: int = 60,
        count: int = 400,
        *,
        end: int | str = "latest",
        start: Optional[int] = None,
        drop_incomplete_last: bool = True,
        is_24_7: Optional[bool] = None,
    ) -> Tuple[pd.DataFrame, ValidationReport]:
        """Retrieve completed historical candles and validate ordering, duplicates, and gaps."""
        if interval_seconds not in NATIVE_CANDLE_GRANULARITIES:
            return await self._fetch_via_ticks(
                symbol=symbol,
                interval_seconds=interval_seconds,
                count=count,
                drop_incomplete_last=drop_incomplete_last,
                is_24_7=is_24_7,
            )

        target_count = max(1, int(count))
        request_total = target_count + (1 if drop_incomplete_last else 0)
        collected: List[Dict[str, Any]] = []
        end_cursor: int | str = end

        while len(collected) < request_total:
            remaining = request_total - len(collected)
            page_size = min(remaining, 1000)
            payload: Dict[str, Any] = {
                "ticks_history": symbol,
                "adjust_start_time": 1,
                "count": page_size,
                "granularity": int(interval_seconds),
                "style": "candles",
                "end": end_cursor,
            }
            if start is not None and end_cursor == end:
                payload["start"] = int(start)

            resp = await self.client.request(payload)
            candles = resp.get("candles")
            if candles is None:
                raise DerivAPIError("Deriv ticks_history response missing 'candles' field", code="InvalidResponse")
            if not isinstance(candles, list):
                raise DerivAPIError("Invalid 'candles' type in Deriv response", code="InvalidResponse")
            if not candles:
                break

            collected.extend(candles)
            if len(candles) < page_size:
                break
            earliest_epoch = int(candles[0]["epoch"])
            if isinstance(end_cursor, int) and earliest_epoch >= end_cursor:
                break
            end_cursor = earliest_epoch - 1

        if not collected:
            return validate_and_clean_candles(
                pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"]),
                symbol=symbol,
                interval_seconds=interval_seconds,
                is_24_7=is_24_7,
            )

        raw_df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime([c["epoch"] for c in collected], unit="s", utc=True),
                "open": [c["open"] for c in collected],
                "high": [c["high"] for c in collected],
                "low": [c["low"] for c in collected],
                "close": [c["close"] for c in collected],
            }
        )
        cleaned, report = validate_and_clean_candles(
            raw_df,
            symbol=symbol,
            interval_seconds=interval_seconds,
            is_24_7=is_24_7,
            drop_incomplete_last=drop_incomplete_last,
            now_utc=datetime.now(timezone.utc),
        )
        if len(cleaned) > target_count:
            cleaned = cleaned.iloc[-target_count:].reset_index(drop=True)
            report.total_candles = len(cleaned)
        return cleaned, report

    async def _fetch_via_ticks(
        self,
        *,
        symbol: str,
        interval_seconds: int,
        count: int,
        drop_incomplete_last: bool,
        is_24_7: Optional[bool],
    ) -> Tuple[pd.DataFrame, ValidationReport]:
        """Experimental sub-minute candle construction from historical ticks."""
        est_ticks = max(2000, min(5000, count * max(2, interval_seconds // 2)))
        end_cursor: int | str = "latest"
        tick_frames: List[pd.DataFrame] = []

        for _ in range(3):
            page = await self.fetch_ticks(symbol, count=min(est_ticks, 5000), end=end_cursor)
            if page.empty:
                break
            tick_frames.append(page)
            agg_preview = aggregate_ticks_dataframe(
                pd.concat(tick_frames, ignore_index=True),
                interval_seconds=interval_seconds,
                symbol=symbol,
                drop_incomplete_last=drop_incomplete_last,
            )
            if len(agg_preview) >= count:
                break
            earliest = int(page["timestamp"].iloc[0].timestamp())
            if isinstance(end_cursor, int) and earliest >= end_cursor:
                break
            end_cursor = earliest - 1

        if not tick_frames:
            return validate_and_clean_candles(
                pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"]),
                symbol=symbol,
                interval_seconds=interval_seconds,
                is_24_7=is_24_7,
            )

        all_ticks = pd.concat(tick_frames, ignore_index=True).drop_duplicates(subset=["timestamp", "price"])
        agg = aggregate_ticks_dataframe(
            all_ticks,
            interval_seconds=interval_seconds,
            symbol=symbol,
            drop_incomplete_last=drop_incomplete_last,
        )
        cleaned, report = validate_and_clean_candles(
            agg,
            symbol=symbol,
            interval_seconds=interval_seconds,
            is_24_7=is_24_7,
            drop_incomplete_last=drop_incomplete_last,
        )
        if len(cleaned) > count:
            cleaned = cleaned.iloc[-count:].reset_index(drop=True)
            report.total_candles = len(cleaned)
        return cleaned, report


"""Market data validation, tick-to-candle aggregation, rolling buffer, and shared snapshot dispatch."""

from src.market_data.candle_builder import Candle, CandleBuilder, aggregate_ticks_dataframe
from src.market_data.dispatcher import MarketDataDispatcher, MarketSnapshot, format_timeframe
from src.market_data.rolling_buffer import RollingCandleBuffer
from src.market_data.validator import ValidationReport, is_forex_weekend, validate_and_clean_candles

__all__ = [
    "Candle",
    "CandleBuilder",
    "MarketDataDispatcher",
    "MarketSnapshot",
    "RollingCandleBuffer",
    "ValidationReport",
    "aggregate_ticks_dataframe",
    "format_timeframe",
    "is_forex_weekend",
    "validate_and_clean_candles",
]

"""Market data normalization, UTC alignment, gap detection, and numerical validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    symbol: str
    interval_seconds: int
    total_candles: int
    missing_intervals: int = 0
    missing_ranges: List[Tuple[datetime, datetime]] = field(default_factory=list)
    duplicates_removed: int = 0
    out_of_order_fixed: int = 0
    dropped_invalid_rows: int = 0
    dropped_incomplete_last: bool = False
    is_valid: bool = True
    issues: List[str] = field(default_factory=list)


def is_forex_weekend(ts: datetime | pd.Timestamp) -> bool:
    """Forex markets close roughly Friday 22:00 UTC to Sunday 22:00 UTC."""
    wd = ts.weekday()
    if wd == 5:
        return True
    if wd == 4 and ts.hour >= 22:
        return True
    if wd == 6 and ts.hour < 22:
        return True
    return False


def infer_is_24_7(symbol: str, market: Optional[str] = None) -> bool:
    if market:
        return market.lower() in ("synthetic_index", "cryptocurrency")
    sym = symbol.upper()
    if sym.startswith(("FRX", "WLDAUD", "WLDEUR", "WLDGBP", "WLDUSD")):
        return False
    return True


def validate_and_clean_candles(
    df: pd.DataFrame,
    symbol: str,
    interval_seconds: int,
    *,
    is_24_7: Optional[bool] = None,
    drop_incomplete_last: bool = False,
    now_utc: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Validate OHLC data, align UTC timestamps, remove duplicates, and detect missing intervals.

    Preserves only genuine columns present in `df`; never fabricates fake market volume.
    """
    issues: List[str] = []
    if df is None or df.empty:
        return (
            pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"]),
            ValidationReport(
                symbol=symbol,
                interval_seconds=interval_seconds,
                total_candles=0,
                is_valid=False,
                issues=["Empty candle dataset"],
            ),
        )

    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    if "timestamp" not in work.columns:
        if "epoch" in work.columns:
            work["timestamp"] = pd.to_datetime(work["epoch"], unit="s", utc=True, errors="coerce")
        elif "timestamps" in work.columns:
            work["timestamp"] = pd.to_datetime(work["timestamps"], utc=True, errors="coerce")
        elif isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index().rename(columns={work.index.name or "index": "timestamp"})
        else:
            raise ValueError("Input DataFrame must contain a 'timestamp' or 'epoch' column.")

    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    bad_ts = int(work["timestamp"].isna().sum())
    if bad_ts:
        issues.append(f"Dropped {bad_ts} rows with invalid timestamps")
        work = work.dropna(subset=["timestamp"])

    required_ohlc = ["open", "high", "low", "close"]
    for col in required_ohlc:
        if col not in work.columns:
            raise ValueError(f"Missing required OHLC column '{col}'")
        work[col] = pd.to_numeric(work[col], errors="coerce")

    before_num = len(work)
    work = work.dropna(subset=required_ohlc)
    ohlc_vals = work[required_ohlc].to_numpy(dtype=np.float64)
    finite_pos = np.isfinite(ohlc_vals).all(axis=1) & (ohlc_vals > 0).all(axis=1)
    work = work[finite_pos]
    dropped_num = before_num - len(work)
    dropped_invalid = bad_ts + dropped_num
    if dropped_num:
        issues.append(f"Dropped {dropped_num} rows with non-finite or non-positive OHLC values")

    if work.empty:
        return (
            pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"]),
            ValidationReport(
                symbol=symbol,
                interval_seconds=interval_seconds,
                total_candles=0,
                dropped_invalid_rows=dropped_invalid,
                is_valid=False,
                issues=issues or ["No valid OHLC rows remaining"],
            ),
        )

    # Enforce OHLC envelope consistency
    work["high"] = np.maximum(work["high"], np.maximum(work["open"], work["close"]))
    work["low"] = np.minimum(work["low"], np.minimum(work["open"], work["close"]))

    # Detect chronological disorder before sorting
    ts_ns = work["timestamp"].astype("int64").to_numpy()
    out_of_order = int(np.sum(np.diff(ts_ns) < 0)) if len(ts_ns) > 1 else 0
    if out_of_order:
        issues.append(f"Reordered {out_of_order} out-of-order candles")

    work = work.sort_values("timestamp", kind="mergesort")
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    duplicates_removed = before_dedup - len(work)
    if duplicates_removed:
        issues.append(f"Removed {duplicates_removed} duplicate candles")

    # Optionally drop currently forming candle so only completed bars are retained
    dropped_incomplete = False
    if drop_incomplete_last and not work.empty:
        ref_now = now_utc or datetime.now(timezone.utc)
        last_open_ts = work["timestamp"].iloc[-1].to_pydatetime()
        if last_open_ts + timedelta(seconds=interval_seconds) > ref_now:
            work = work.iloc[:-1].reset_index(drop=True)
            dropped_incomplete = True

    # Detect missing intervals
    continuous_market = is_24_7 if is_24_7 is not None else infer_is_24_7(symbol)
    missing_intervals = 0
    missing_ranges: List[Tuple[datetime, datetime]] = []
    if len(work) > 1:
        ts_list = [ts.to_pydatetime() for ts in work["timestamp"]]
        for prev_ts, cur_ts in zip(ts_list[:-1], ts_list[1:]):
            delta = (cur_ts - prev_ts).total_seconds()
            if delta > interval_seconds * 1.5:
                if not continuous_market and (is_forex_weekend(prev_ts) or is_forex_weekend(cur_ts) or delta >= 36 * 3600):
                    continue
                gap_bars = max(0, int(round(delta / interval_seconds)) - 1)
                if gap_bars > 0:
                    missing_intervals += gap_bars
                    missing_ranges.append(
                        (
                            prev_ts + timedelta(seconds=interval_seconds),
                            cur_ts - timedelta(seconds=interval_seconds),
                        )
                    )
    if missing_intervals:
        issues.append(f"Detected {missing_intervals} missing candle intervals")

    keep_cols = ["timestamp", "open", "high", "low", "close"]
    for optional_col in ("volume", "amount"):
        if optional_col in work.columns and work[optional_col].notna().all():
            keep_cols.append(optional_col)

    cleaned = work[keep_cols].reset_index(drop=True)
    return cleaned, ValidationReport(
        symbol=symbol,
        interval_seconds=interval_seconds,
        total_candles=len(cleaned),
        missing_intervals=missing_intervals,
        missing_ranges=missing_ranges,
        duplicates_removed=duplicates_removed,
        out_of_order_fixed=out_of_order,
        dropped_invalid_rows=dropped_invalid,
        dropped_incomplete_last=dropped_incomplete,
        is_valid=len(cleaned) > 0,
        issues=issues,
    )


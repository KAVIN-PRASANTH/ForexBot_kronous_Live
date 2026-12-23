"""Strictly causal OHLC technical & temporal feature engineering (zero future leakage)."""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pandas as pd

FEATURE_NAMES: List[str] = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "bar_range_pct",
    "bar_body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "close_pos_in_range",
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_40",
    "vol_ratio_5_20",
    "sma_ratio_5",
    "sma_ratio_10",
    "sma_ratio_20",
    "sma_ratio_50",
    "ema_ratio_8_21",
    "rsi_14",
    "macd_pct",
    "macd_signal_pct",
    "bb_z_20",
    "atr_pct_14",
    "roc_10",
    "up_frac_5",
    "range_ratio_5_20",
    "sin_tod",
    "cos_tod",
    "sin_dow",
    "cos_dow",
]

WARMUP_BARS = 50


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0) / 100.0


def build_ohlc_features(candles_df: pd.DataFrame, interval_seconds: int = 60) -> pd.DataFrame:
    """Compute strictly causal features using only rows <= t (no future centering or volume fabrication)."""
    if candles_df is None or candles_df.empty:
        raise ValueError("Cannot extract features from empty candles_df.")

    df = candles_df.copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    o = pd.to_numeric(df["open"], errors="coerce").astype(float)
    h = pd.to_numeric(df["high"], errors="coerce").astype(float)
    l = pd.to_numeric(df["low"], errors="coerce").astype(float)
    c = pd.to_numeric(df["close"], errors="coerce").astype(float)

    safe_c = c.replace(0.0, np.nan)
    prev_c = c.shift(1).replace(0.0, np.nan)
    ret_1 = np.log(safe_c / prev_c).replace([np.inf, -np.inf], np.nan)

    feat = pd.DataFrame(index=df.index)
    feat["ret_1"] = ret_1
    for lag in (2, 3, 5, 10, 20):
        feat[f"ret_{lag}"] = (c / c.shift(lag).replace(0.0, np.nan) - 1.0)

    bar_span = (h - l).clip(lower=0.0)
    feat["bar_range_pct"] = bar_span / safe_c
    feat["bar_body_pct"] = (c - o) / safe_c
    feat["upper_wick_pct"] = (h - np.maximum(o, c)).clip(lower=0.0) / safe_c
    feat["lower_wick_pct"] = (np.minimum(o, c) - l).clip(lower=0.0) / safe_c
    feat["close_pos_in_range"] = np.where(bar_span > 1e-12, (c - l) / bar_span, 0.5)

    for w in (5, 10, 20, 40):
        feat[f"vol_{w}"] = ret_1.rolling(w, min_periods=min(3, w)).std().fillna(0.0)
    feat["vol_ratio_5_20"] = feat["vol_5"] / (feat["vol_20"] + 1e-8)

    for w in (5, 10, 20, 50):
        sma = c.rolling(w, min_periods=1).mean().replace(0.0, np.nan)
        feat[f"sma_ratio_{w}"] = (c / sma) - 1.0

    ema_8 = c.ewm(span=8, adjust=False).mean()
    ema_21 = c.ewm(span=21, adjust=False).mean().replace(0.0, np.nan)
    feat["ema_ratio_8_21"] = (ema_8 / ema_21) - 1.0

    feat["rsi_14"] = _compute_rsi(c, 14)

    ema_12 = c.ewm(span=12, adjust=False).mean()
    ema_26 = c.ewm(span=26, adjust=False).mean()
    macd = (ema_12 - ema_26) / safe_c
    feat["macd_pct"] = macd
    feat["macd_signal_pct"] = macd.ewm(span=9, adjust=False).mean()

    sma_20 = c.rolling(20, min_periods=2).mean()
    std_20 = c.rolling(20, min_periods=2).std().replace(0.0, np.nan)
    feat["bb_z_20"] = ((c - sma_20) / (2.0 * std_20)).clip(-4.0, 4.0).fillna(0.0)

    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    feat["atr_pct_14"] = (tr.rolling(14, min_periods=1).mean()) / safe_c
    feat["roc_10"] = feat["ret_10"]

    up_ind = (ret_1 > 0).astype(float)
    feat["up_frac_5"] = up_ind.rolling(5, min_periods=1).mean()
    range_5 = feat["bar_range_pct"].rolling(5, min_periods=1).mean()
    range_20 = feat["bar_range_pct"].rolling(20, min_periods=1).mean()
    feat["range_ratio_5_20"] = range_5 / (range_20 + 1e-8)

    ts_utc = df["timestamp"].dt.tz_convert("UTC")
    tod_sec = (ts_utc.dt.hour * 3600 + ts_utc.dt.minute * 60 + ts_utc.dt.second).astype(float)
    tod_angle = 2.0 * math.pi * (tod_sec / 86400.0)
    dow_angle = 2.0 * math.pi * (ts_utc.dt.day_of_week.astype(float) / 7.0)
    feat["sin_tod"] = np.sin(tod_angle)
    feat["cos_tod"] = np.cos(tod_angle)
    feat["sin_dow"] = np.sin(dow_angle)
    feat["cos_dow"] = np.cos(dow_angle)

    _ = interval_seconds
    return feat[FEATURE_NAMES].astype(np.float32)


def latest_feature_row(candles_df: pd.DataFrame, interval_seconds: int = 60) -> pd.DataFrame:
    """Return single-row causal feature vector for the latest completed candle."""
    feats = build_ohlc_features(candles_df, interval_seconds=interval_seconds)
    last = feats.iloc[[-1]].copy().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return last.astype(np.float32)


def build_supervised_dataset(
    candles_df: pd.DataFrame,
    interval_seconds: int = 60,
    prediction_length: int = 1,
    warmup_bars: int = WARMUP_BARS,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series]:
    """Build leakage-free supervised dataset mapping causal X[t] -> return & UP/DOWN at t+prediction_length."""
    df = candles_df.copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)

    pred_len = max(1, int(prediction_length))
    effective_warmup = min(warmup_bars, max(10, len(df) // 5))
    if len(df) < effective_warmup + pred_len + 20:
        raise ValueError(
            f"Need at least {effective_warmup + pred_len + 20} candles to build supervised dataset, got {len(df)}."
        )

    feats = build_ohlc_features(df, interval_seconds=interval_seconds)
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    future_close = close.shift(-pred_len)
    future_ret = (future_close - close) / close.replace(0.0, np.nan)
    target_ts = df["timestamp"].shift(-pred_len)

    valid_mask = (
        (pd.Series(np.arange(len(df))) >= effective_warmup)
        & future_ret.notna()
        & np.isfinite(future_ret)
        & target_ts.notna()
    )
    # Remove any rows whose causal features still have NaNs
    feats_clean = feats.replace([np.inf, -np.inf], np.nan)
    valid_mask &= feats_clean.notna().all(axis=1)

    X = feats_clean.loc[valid_mask, FEATURE_NAMES].reset_index(drop=True).astype(np.float32)
    y_ret = future_ret.loc[valid_mask].to_numpy(dtype=np.float32)
    y_dir = (y_ret > 0.0).astype(np.int32)
    ts_out = target_ts.loc[valid_mask].reset_index(drop=True)
    return X, y_ret, y_dir, ts_out


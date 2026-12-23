"""Singleton CatBoost artifact loader under `models/catboost`."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from config.settings import Settings
from src.forecasting.tabular.adapter import load_gbdt_once, unload_gbdt_cache
from src.forecasting.tabular.trainer import TrainedTabularBundle


def load_catboost_once(
    settings: Optional[Settings] = None,
    *,
    symbol: Optional[str] = None,
    interval_seconds: Optional[int] = None,
    bootstrap_df: Optional[pd.DataFrame] = None,
) -> Optional[TrainedTabularBundle]:
    return load_gbdt_once(
        "catboost",
        settings=settings,
        symbol=symbol,
        interval_seconds=interval_seconds,
        bootstrap_df=bootstrap_df,
    )


def unload_catboost_cache() -> None:
    unload_gbdt_cache("catboost")


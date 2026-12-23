"""Standardized BasePredictor adapter for CatBoost."""
from __future__ import annotations

from src.forecasting.tabular.adapter import BaseGBDTPredictorAdapter


class CatBoostPredictorAdapter(BaseGBDTPredictorAdapter):
    engine_id = "CATBOOST"
    model_key = "catboost"
    short_name = "CatBoost"


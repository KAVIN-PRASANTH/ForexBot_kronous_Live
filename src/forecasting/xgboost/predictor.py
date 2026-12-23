"""Standardized BasePredictor adapter for XGBoost."""
from __future__ import annotations

from src.forecasting.tabular.adapter import BaseGBDTPredictorAdapter


class XGBoostPredictorAdapter(BaseGBDTPredictorAdapter):
    engine_id = "XGBOOST"
    model_key = "xgboost"
    short_name = "XGBoost"


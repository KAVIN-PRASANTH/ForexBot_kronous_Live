"""Standardized BasePredictor adapter for LightGBM."""
from __future__ import annotations

from src.forecasting.tabular.adapter import BaseGBDTPredictorAdapter


class LightGBMPredictorAdapter(BaseGBDTPredictorAdapter):
    engine_id = "LIGHTGBM"
    model_key = "lightgbm"
    short_name = "LightGBM"


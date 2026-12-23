"""Extensible model predictor registry (Kronos, Chronos, and future TimesFM / GBDT adapters)."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional

from config.settings import Settings, get_settings
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.catboost.predictor import CatBoostPredictorAdapter
from src.forecasting.chronos.predictor import ChronosPredictorAdapter
from src.forecasting.kronos.predictor import KronosPredictorAdapter
from src.forecasting.lightgbm.predictor import LightGBMPredictorAdapter
from src.forecasting.xgboost.predictor import XGBoostPredictorAdapter

PredictorFactory = Callable[[Settings], BasePredictor]


class PredictorRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, PredictorFactory] = {
            "kronos": lambda s: KronosPredictorAdapter(settings=s),
            "chronos": lambda s: ChronosPredictorAdapter(settings=s),
            "xgboost": lambda s: XGBoostPredictorAdapter(settings=s),
            "lightgbm": lambda s: LightGBMPredictorAdapter(settings=s),
            "catboost": lambda s: CatBoostPredictorAdapter(settings=s),
        }

    def register(self, model_key: str, factory: PredictorFactory) -> None:
        self._factories[model_key.strip().lower()] = factory

    def available_models(self) -> List[str]:
        return sorted(self._factories.keys())

    def create(self, model_key: str, settings: Optional[Settings] = None) -> BasePredictor:
        cfg = settings or get_settings()
        key = model_key.strip().lower()
        if key not in self._factories:
            raise KeyError(
                f"Model predictor '{model_key}' is not registered. Available: {self.available_models()}"
            )
        return self._factories[key](cfg)

    def create_enabled(self, model_keys: Iterable[str], settings: Optional[Settings] = None) -> Dict[str, BasePredictor]:
        cfg = settings or get_settings()
        return {k.strip().lower(): self.create(k, cfg) for k in model_keys}


"""Standardized multi-model forecasting layer (Kronos, Chronos, extensible registry)."""

from src.forecasting.base_predictor import BasePredictor
from src.forecasting.chronos import ChronosPredictorAdapter, LoadedChronos, load_chronos_once
from src.forecasting.direction import DirectionClassifier, DirectionSignal
from src.forecasting.kronos import KronosPredictorAdapter, LoadedKronos, detect_compute_device, get_loaded_kronos, load_kronos_once
from src.forecasting.manager import ForecastManager
from src.forecasting.predictor import ForecastResult, KronosForecastService
from src.forecasting.registry import PredictorRegistry
from src.forecasting.schemas import DirectionLabel, ForecastRequest, PredictionStatus, StandardForecast

__all__ = [
    "BasePredictor",
    "ChronosPredictorAdapter",
    "DirectionClassifier",
    "DirectionLabel",
    "DirectionSignal",
    "ForecastManager",
    "ForecastRequest",
    "ForecastResult",
    "KronosForecastService",
    "KronosPredictorAdapter",
    "LoadedChronos",
    "LoadedKronos",
    "PredictionStatus",
    "PredictorRegistry",
    "StandardForecast",
    "detect_compute_device",
    "get_loaded_kronos",
    "load_chronos_once",
    "load_kronos_once",
]

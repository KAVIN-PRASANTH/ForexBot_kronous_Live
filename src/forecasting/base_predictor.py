"""Abstract base interface for all forecasting model adapters (Kronos, Chronos, future models)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from src.forecasting.schemas import ForecastRequest, StandardForecast


class BasePredictor(ABC):
    """Standardized model interface supporting Kronos, Chronos, TimesFM, XGBoost, LightGBM, etc."""

    engine_id: str = "BASE"
    model_key: str = "base"

    @abstractmethod
    def load_model(self) -> None:
        """Load pretrained weights into memory once."""

    @abstractmethod
    def predict(self, request: ForecastRequest) -> StandardForecast:
        """Generate a synchronous forecast from an immutable ForecastRequest."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return readiness, device, and load telemetry without exposing secrets."""

    @abstractmethod
    def unload_model(self) -> None:
        """Release model weights from memory cleanly."""


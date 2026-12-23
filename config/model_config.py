"""Model configuration descriptors for Kronos, Chronos, and future forecasting models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

KRONOS_MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "NeoQuasar/Kronos-base": {
        "short_name": "Kronos-base",
        "default_tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
        "params": "102.3M",
    },
    "NeoQuasar/Kronos-small": {
        "short_name": "Kronos-small",
        "default_tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "max_context": 512,
        "params": "24.7M",
    },
    "NeoQuasar/Kronos-mini": {
        "short_name": "Kronos-mini",
        "default_tokenizer": "NeoQuasar/Kronos-Tokenizer-2k",
        "max_context": 2048,
        "params": "4.1M",
    },
}

CHRONOS_MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "amazon/chronos-3-mini": {
        "short_name": "chronos-3-mini",
        "family": "chronos3",
        "max_context": 32768,
        "params": "46M",
    },
    "amazon/chronos-3-tiny": {
        "short_name": "chronos-3-tiny",
        "family": "chronos3",
        "max_context": 32768,
        "params": "25M",
    },
    "amazon/chronos-3-small": {
        "short_name": "chronos-3-small",
        "family": "chronos3",
        "max_context": 32768,
        "params": "156M",
    },
    "amazon/chronos-3-base": {
        "short_name": "chronos-3-base",
        "family": "chronos3",
        "max_context": 32768,
        "params": "473M",
    },
}

_SHORT_NAME_TO_REPO: Dict[str, str] = {
    "kronos-base": "NeoQuasar/Kronos-base",
    "kronos-small": "NeoQuasar/Kronos-small",
    "kronos-mini": "NeoQuasar/Kronos-mini",
    "kronos-tokenizer-base": "NeoQuasar/Kronos-Tokenizer-base",
    "kronos-tokenizer-2k": "NeoQuasar/Kronos-Tokenizer-2k",
    "chronos-3-tiny": "amazon/chronos-3-tiny",
    "chronos-3-mini": "amazon/chronos-3-mini",
    "chronos-3-small": "amazon/chronos-3-small",
    "chronos-3-base": "amazon/chronos-3-base",
}


def resolve_hf_repo(name: str) -> str:
    cleaned = (name or "").strip()
    return _SHORT_NAME_TO_REPO.get(cleaned.lower(), cleaned)


@dataclass(frozen=True)
class KronosConfig:
    model_repo: str = "NeoQuasar/Kronos-base"
    tokenizer_repo: str = "NeoQuasar/Kronos-Tokenizer-base"
    device: str = "auto"
    context_length: int = 400
    prediction_length: int = 1
    sample_count: int = 5
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 0
    clip: float = 5.0

    @property
    def short_name(self) -> str:
        meta = KRONOS_MODEL_REGISTRY.get(self.model_repo)
        return str(meta["short_name"]) if meta else self.model_repo.split("/")[-1]

    @property
    def max_context(self) -> int:
        meta = KRONOS_MODEL_REGISTRY.get(self.model_repo)
        return int(meta["max_context"]) if meta else 512


@dataclass(frozen=True)
class ChronosConfig:
    model_repo: str = "amazon/chronos-3-mini"
    device: str = "auto"
    context_length: int = 400
    prediction_length: int = 1
    quantile_levels: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
    use_ohlc_covariates: bool = True
    context_upsampling: bool = True
    cross_learning: bool = False

    @property
    def short_name(self) -> str:
        meta = CHRONOS_MODEL_REGISTRY.get(self.model_repo)
        return str(meta["short_name"]) if meta else self.model_repo.split("/")[-1]

    @property
    def max_context(self) -> int:
        meta = CHRONOS_MODEL_REGISTRY.get(self.model_repo)
        return int(meta["max_context"]) if meta else 32768


@dataclass(frozen=True)
class TabularGBDTConfig:
    model_key: str
    short_name: str
    device: str = "auto"
    context_length: int = 120
    prediction_length: int = 1
    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 5
    early_stopping_rounds: int = 30
    val_fraction: float = 0.20
    min_train_candles: int = 200
    train_candles: int = 2000


@dataclass(frozen=True)
class ModelOrchestrationConfig:
    enabled_models: List[str] = field(default_factory=lambda: ["kronos", "chronos", "xgboost", "lightgbm", "catboost"])
    parallel_inference: bool = True
    inference_timeout_seconds: float = 30.0
    combined_decision_mode: str = "strict_agreement"
    neutral_threshold_pct: float = 0.0


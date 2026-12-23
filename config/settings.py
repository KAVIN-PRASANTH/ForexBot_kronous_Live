"""Centralized configuration for Kronos AI + Deriv market research system.

Preserves compatibility with existing BinaryBot `.env` keys while adding
Kronos forecasting and live research settings.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KRONOS_MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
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

_SHORT_NAME_TO_REPO = {
    "kronos-base": "NeoQuasar/Kronos-base",
    "kronos-small": "NeoQuasar/Kronos-small",
    "kronos-mini": "NeoQuasar/Kronos-mini",
    "kronos-tokenizer-base": "NeoQuasar/Kronos-Tokenizer-base",
    "kronos-tokenizer-2k": "NeoQuasar/Kronos-Tokenizer-2k",
}


def resolve_hf_repo(name: str) -> str:
    cleaned = name.strip()
    return _SHORT_NAME_TO_REPO.get(cleaned.lower(), cleaned)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    project_root: Path = Field(default=PROJECT_ROOT)
    kronos_repo_dir: Path = Field(default=PROJECT_ROOT / "Kronos")
    models_dir: Path = Field(default=PROJECT_ROOT / "models")
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    logs_dir: Path = Field(default=PROJECT_ROOT / "logs")

    # Deriv API (compatible with both existing DERIV_AUTH_TOKEN and DERIV_API_TOKEN)
    deriv_app_id: str = Field(default="")
    deriv_auth_token: Optional[str] = Field(default=None)
    deriv_api_token: Optional[str] = Field(default=None)
    deriv_account_id: Optional[str] = Field(default=None)
    deriv_account_type: str = Field(default="demo")
    deriv_rest_base: str = Field(default="https://api.derivws.com")
    deriv_ws_public_url: str = Field(default="wss://api.derivws.com/trading/v1/options/ws/public")
    deriv_symbol: str = Field(default="")

    # Candle & buffer settings
    candle_interval_seconds: int = Field(default=60, ge=5, le=86400)
    historical_candle_count: int = Field(default=400, ge=32, le=2048)
    rolling_buffer_size: int = Field(default=600, ge=64, le=4096)

    # Kronos model settings
    kronos_model: str = Field(default="NeoQuasar/Kronos-base")
    kronos_tokenizer: str = Field(default="NeoQuasar/Kronos-Tokenizer-base")
    model_device: str = Field(default="auto")
    prediction_length: int = Field(default=1, ge=1, le=120)
    sample_count: int = Field(default=5, ge=1, le=32)
    sampling_temperature: float = Field(default=1.0, gt=0.0, le=5.0)
    sampling_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    sampling_top_k: int = Field(default=0, ge=0)
    kronos_clip: float = Field(default=5.0, gt=0.0)

    # Direction & paper research evaluation
    direction_neutral_threshold_pct: float = Field(default=0.0, ge=0.0, le=0.05)
    default_payout_rate: float = Field(default=0.80, gt=0.0, le=2.0)

    # Demo-only execution settings (real-money trading remains strictly prohibited)
    demo_trading_enabled: bool = Field(default=False)
    demo_stake: float = Field(default=1.0, gt=0.0, le=100.0)
    demo_duration_seconds: int = Field(default=0, ge=0, le=86400)
    demo_min_predicted_move_pct: float = Field(default=0.0, ge=0.0, le=0.05)
    demo_max_daily_trades: int = Field(default=20, ge=1, le=200)
    demo_max_daily_loss: float = Field(default=25.0, gt=0.0)
    demo_max_consecutive_losses: int = Field(default=5, ge=1, le=20)
    demo_max_open_contracts: int = Field(default=3, ge=1, le=10)
    demo_min_payout_rate: float = Field(default=0.50, ge=0.0, le=2.0)

    # Safety guards (real-money execution strictly disabled)
    trading_enabled: bool = Field(default=False)
    real_trading_enabled: bool = Field(default=False)
    execution_mode: str = Field(default="paper")
    log_level: str = Field(default="INFO")

    # WebSocket connection & resilience
    ws_open_timeout_seconds: float = Field(default=15.0, gt=1.0)
    ws_request_timeout_seconds: float = Field(default=20.0, gt=1.0)
    ws_heartbeat_interval_seconds: float = Field(default=20.0, gt=2.0)
    ws_heartbeat_timeout_seconds: float = Field(default=10.0, gt=1.0)
    ws_reconnect_base_delay: float = Field(default=1.0, gt=0.1)
    ws_reconnect_max_delay: float = Field(default=30.0, gt=1.0)

    @field_validator("kronos_model", "kronos_tokenizer", mode="before")
    @classmethod
    def _normalize_model_id(cls, value: str) -> str:
        return resolve_hf_repo(str(value or ""))

    @property
    def effective_deriv_token(self) -> Optional[str]:
        raw = self.deriv_api_token or self.deriv_auth_token or ""
        cleaned = raw.strip()
        return cleaned or None

    @property
    def resolved_kronos_tokenizer(self) -> str:
        """Select matching tokenizer if user switched to Kronos-mini with default base tokenizer."""
        meta = KRONOS_MODEL_REGISTRY.get(self.kronos_model)
        if meta and self.kronos_model == "NeoQuasar/Kronos-mini" and self.kronos_tokenizer == "NeoQuasar/Kronos-Tokenizer-base":
            return str(meta["default_tokenizer"])
        return self.kronos_tokenizer

    @property
    def model_max_context(self) -> int:
        meta = KRONOS_MODEL_REGISTRY.get(self.kronos_model)
        return int(meta["max_context"]) if meta else 512

    @property
    def model_short_name(self) -> str:
        meta = KRONOS_MODEL_REGISTRY.get(self.kronos_model)
        return str(meta["short_name"]) if meta else self.kronos_model.split("/")[-1]

    @property
    def kronos_cache_dir(self) -> Path:
        return self.models_dir / "kronos"

    @property
    def hf_cache_dir(self) -> Path:
        return self.models_dir / "hf_cache"

    @property
    def historical_data_dir(self) -> Path:
        return self.data_dir / "historical"

    @property
    def predictions_data_dir(self) -> Path:
        return self.data_dir / "predictions"

    @property
    def evaluation_data_dir(self) -> Path:
        return self.data_dir / "evaluation"

    @property
    def trades_data_dir(self) -> Path:
        return self.data_dir / "trades"

    def ensure_directories(self) -> None:
        for path in (
            self.models_dir,
            self.kronos_cache_dir,
            self.hf_cache_dir,
            self.data_dir,
            self.historical_data_dir,
            self.predictions_data_dir,
            self.evaluation_data_dir,
            self.trades_data_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def assert_research_only(self) -> None:
        if self.trading_enabled or self.real_trading_enabled:
            raise PermissionError(
                "Real-money trading is strictly disabled in Kronos Binary Trading Research System."
            )
        if self.deriv_account_type.strip().lower() not in ("demo", "public", "paper"):
            raise PermissionError(
                f"Unsupported DERIV_ACCOUNT_TYPE='{self.deriv_account_type}'. Only 'demo' or 'public' is permitted."
            )

    def assert_demo_only(self) -> None:
        """Enforce strictly demo-account execution; block any real-money execution."""
        self.assert_research_only()
        if self.deriv_account_type.strip().lower() != "demo":
            raise PermissionError(
                f"Demo trading requires DERIV_ACCOUNT_TYPE='demo', got '{self.deriv_account_type}'."
            )

    def configure_hf_env(self) -> None:
        """Direct Hugging Face cache under `<project_root>/models/hf_cache`."""
        self.ensure_directories()
        os.environ.setdefault("HF_HOME", str(self.hf_cache_dir))
        os.environ.setdefault("HF_HUB_CACHE", str(self.hf_cache_dir))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    def safe_summary(self) -> Dict[str, Any]:
        """Return non-sensitive configuration summary safe for logs and UI."""
        return {
            "deriv_ws_public_url": self.deriv_ws_public_url,
            "deriv_rest_base": self.deriv_rest_base,
            "deriv_app_id_set": bool(self.deriv_app_id.strip()),
            "deriv_token_set": bool(self.effective_deriv_token),
            "deriv_account_type": self.deriv_account_type,
            "deriv_symbol": self.deriv_symbol or "(auto)",
            "candle_interval_seconds": self.candle_interval_seconds,
            "historical_candle_count": self.historical_candle_count,
            "kronos_model": self.kronos_model,
            "kronos_tokenizer": self.resolved_kronos_tokenizer,
            "model_device": self.model_device,
            "prediction_length": self.prediction_length,
            "sample_count": self.sample_count,
            "demo_trading_enabled": self.demo_trading_enabled,
            "demo_stake": self.demo_stake,
            "demo_duration_seconds": self.demo_duration_seconds or self.candle_interval_seconds,
            "trading_enabled": self.trading_enabled,
            "real_trading_enabled": self.real_trading_enabled,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


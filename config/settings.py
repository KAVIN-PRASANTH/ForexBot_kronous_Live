"""Centralized configuration for Multi-Model AI Forecasting & Deriv Demo Trading System.

Resolves all paths dynamically relative to PROJECT_ROOT (`E:\\BinaryBot_AIBOT`) and
preserves compatibility with existing single-model Kronos `.env` keys.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.execution_config import EngineExecutionPolicy, GlobalExecutionPolicy
from config.model_config import (
    KRONOS_MODEL_REGISTRY,
    ChronosConfig,
    KronosConfig,
    ModelOrchestrationConfig,
    TabularGBDTConfig,
    resolve_hf_repo,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Dynamic paths
    project_root: Path = Field(default=PROJECT_ROOT)
    repositories_dir: Path = Field(default=PROJECT_ROOT / "repositories")
    kronos_repo_dir: Path = Field(default=PROJECT_ROOT / "repositories" / "Kronos")
    chronos_repo_dir: Path = Field(default=PROJECT_ROOT / "repositories" / "Chronos")
    xgboost_repo_dir: Path = Field(default=PROJECT_ROOT / "repositories" / "XGBoost")
    lightgbm_repo_dir: Path = Field(default=PROJECT_ROOT / "repositories" / "LightGBM")
    catboost_repo_dir: Path = Field(default=PROJECT_ROOT / "repositories" / "CatBoost")
    models_dir: Path = Field(default=PROJECT_ROOT / "models")
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    logs_dir: Path = Field(default=PROJECT_ROOT / "logs")

    # Deriv API credentials & endpoints
    deriv_app_id: str = Field(default="")
    deriv_auth_token: Optional[str] = Field(default=None)
    deriv_api_token: Optional[str] = Field(default=None)
    deriv_account_id: Optional[str] = Field(default=None)
    deriv_account_type: str = Field(default="demo")
    deriv_rest_base: str = Field(default="https://api.derivws.com")
    deriv_ws_public_url: str = Field(default="wss://api.derivws.com/trading/v1/options/ws/public")
    deriv_symbol: str = Field(default="")

    # Shared market data & horizon
    candle_interval_seconds: int = Field(default=60, ge=5, le=86400)
    historical_candle_count: int = Field(default=400, ge=32, le=4096)
    rolling_buffer_size: int = Field(default=600, ge=64, le=8192)
    prediction_length: int = Field(default=1, ge=1, le=120)

    # Engine enablement & orchestration
    enabled_models: str = Field(default="kronos,chronos,xgboost,lightgbm,catboost")
    kronos_enabled: bool = Field(default=True)
    chronos_enabled: bool = Field(default=True)
    xgboost_enabled: bool = Field(default=True)
    lightgbm_enabled: bool = Field(default=True)
    catboost_enabled: bool = Field(default=True)
    combined_enabled: bool = Field(default=True)
    combined_decision_mode: str = Field(default="strict_agreement")
    combined_min_agreement_count: int = Field(default=3, ge=2, le=5)
    high_vote_enabled: bool = Field(default=True)
    high_vote_min_agreement_count: int = Field(default=3, ge=2, le=5)
    parallel_inference: bool = Field(default=True)
    inference_timeout_seconds: float = Field(default=30.0, gt=1.0, le=300.0)

    # Kronos settings
    kronos_model: str = Field(default="NeoQuasar/Kronos-base")
    kronos_tokenizer: str = Field(default="NeoQuasar/Kronos-Tokenizer-base")
    kronos_device: Optional[str] = Field(default=None)
    model_device: str = Field(default="auto")
    kronos_context_length: Optional[int] = Field(default=None, ge=16, le=2048)
    sample_count: int = Field(default=5, ge=1, le=32)
    sampling_temperature: float = Field(default=1.0, gt=0.0, le=5.0)
    sampling_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    sampling_top_k: int = Field(default=0, ge=0)
    kronos_clip: float = Field(default=5.0, gt=0.0)

    # Chronos settings
    chronos_model: str = Field(default="amazon/chronos-3-mini")
    chronos_device: str = Field(default="auto")
    chronos_context_length: int = Field(default=400, ge=16, le=32768)
    chronos_quantiles: str = Field(default="0.1,0.25,0.5,0.75,0.9")
    chronos_use_ohlc_covariates: bool = Field(default=True)
    chronos_context_upsampling: bool = Field(default=True)

    # Tabular GBDT (XGBoost, LightGBM, CatBoost) settings
    xgboost_device: str = Field(default="auto")
    lightgbm_device: str = Field(default="auto")
    catboost_device: str = Field(default="auto")
    xgboost_context_length: int = Field(default=120, ge=60, le=2048)
    lightgbm_context_length: int = Field(default=120, ge=60, le=2048)
    catboost_context_length: int = Field(default=120, ge=60, le=2048)
    gbdt_n_estimators: int = Field(default=300, ge=20, le=5000)
    gbdt_learning_rate: float = Field(default=0.05, gt=0.001, le=0.5)
    gbdt_max_depth: int = Field(default=5, ge=2, le=12)
    gbdt_early_stopping_rounds: int = Field(default=30, ge=5, le=200)
    gbdt_val_fraction: float = Field(default=0.20, gt=0.05, le=0.45)
    gbdt_min_train_candles: int = Field(default=200, ge=80, le=2000)
    gbdt_train_candles: int = Field(default=2000, ge=200, le=10000)

    # Direction & paper metrics
    direction_neutral_threshold_pct: float = Field(default=0.0, ge=0.0, le=0.05)
    default_payout_rate: float = Field(default=0.80, gt=0.0, le=2.0)

    # Demo-only execution settings (reconciled with legacy demo_* keys)
    demo_trading_enabled: bool = Field(default=True)
    kronos_demo_execution_enabled: Optional[bool] = Field(default=False)
    chronos_demo_execution_enabled: Optional[bool] = Field(default=False)
    xgboost_demo_execution_enabled: Optional[bool] = Field(default=False)
    lightgbm_demo_execution_enabled: Optional[bool] = Field(default=False)
    catboost_demo_execution_enabled: Optional[bool] = Field(default=False)
    combined_demo_execution_enabled: Optional[bool] = Field(default=True)
    high_vote_demo_execution_enabled: Optional[bool] = Field(default=True)

    demo_stake: float = Field(default=1.0, gt=0.0, le=100.0)
    kronos_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    chronos_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    xgboost_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    lightgbm_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    catboost_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    combined_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    high_vote_demo_stake: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    demo_duration_seconds: int = Field(default=60, ge=0, le=86400)

    # Exposure & risk controls
    max_open_trades_per_engine: int = Field(default=1, ge=1, le=10)
    max_total_open_trades: int = Field(default=6, ge=1, le=30)
    max_total_demo_exposure: float = Field(default=6.0, gt=0.0, le=500.0)
    engine_research_budget: float = Field(default=100.0, gt=0.0)
    demo_min_predicted_move_pct: float = Field(default=0.0, ge=0.0, le=0.05)
    demo_max_daily_trades: int = Field(default=20, ge=1, le=200)
    demo_max_daily_loss: float = Field(default=25.0, gt=0.0)
    demo_max_consecutive_losses: int = Field(default=5, ge=1, le=20)
    demo_max_open_contracts: int = Field(default=3, ge=1, le=30)
    demo_min_payout_rate: float = Field(default=0.50, ge=0.0, le=2.0)

    # Absolute safety locks (real-money execution strictly disabled)
    trading_enabled: bool = Field(default=False)
    real_trading_enabled: bool = Field(default=False)
    execution_mode: str = Field(default="demo")
    log_level: str = Field(default="INFO")

    # WebSocket resilience
    ws_open_timeout_seconds: float = Field(default=15.0, gt=1.0)
    ws_request_timeout_seconds: float = Field(default=20.0, gt=1.0)
    ws_heartbeat_interval_seconds: float = Field(default=20.0, gt=2.0)
    ws_heartbeat_timeout_seconds: float = Field(default=10.0, gt=1.0)
    ws_reconnect_base_delay: float = Field(default=1.0, gt=0.1)
    ws_reconnect_max_delay: float = Field(default=30.0, gt=1.0)

    @field_validator("kronos_model", "kronos_tokenizer", "chronos_model", mode="before")
    @classmethod
    def _normalize_model_id(cls, value: str) -> str:
        return resolve_hf_repo(str(value or ""))

    @property
    def effective_deriv_token(self) -> Optional[str]:
        raw = self.deriv_api_token or self.deriv_auth_token or ""
        cleaned = raw.strip()
        return cleaned or None

    @property
    def enabled_model_list(self) -> List[str]:
        items = [m.strip().lower() for m in self.enabled_models.split(",") if m.strip()]
        enable_map = {
            "kronos": self.kronos_enabled,
            "chronos": self.chronos_enabled,
            "xgboost": self.xgboost_enabled,
            "lightgbm": self.lightgbm_enabled,
            "catboost": self.catboost_enabled,
        }
        return [m for m in items if enable_map.get(m, True)]

    @property
    def resolved_kronos_tokenizer(self) -> str:
        meta = KRONOS_MODEL_REGISTRY.get(self.kronos_model)
        if meta and self.kronos_model == "NeoQuasar/Kronos-mini" and self.kronos_tokenizer == "NeoQuasar/Kronos-Tokenizer-base":
            return str(meta["default_tokenizer"])
        return self.kronos_tokenizer

    @property
    def effective_kronos_device(self) -> str:
        return (self.kronos_device or self.model_device or "auto").strip()

    @property
    def effective_kronos_context(self) -> int:
        return int(self.kronos_context_length or self.historical_candle_count)

    @property
    def effective_duration_seconds(self) -> int:
        return int(self.demo_duration_seconds or self.candle_interval_seconds)

    @property
    def model_max_context(self) -> int:
        meta = KRONOS_MODEL_REGISTRY.get(self.kronos_model)
        return int(meta["max_context"]) if meta else 512

    @property
    def model_short_name(self) -> str:
        meta = KRONOS_MODEL_REGISTRY.get(self.kronos_model)
        return str(meta["short_name"]) if meta else self.kronos_model.split("/")[-1]

    @property
    def kronos_config(self) -> KronosConfig:
        return KronosConfig(
            model_repo=self.kronos_model,
            tokenizer_repo=self.resolved_kronos_tokenizer,
            device=self.effective_kronos_device,
            context_length=self.effective_kronos_context,
            prediction_length=self.prediction_length,
            sample_count=self.sample_count,
            temperature=self.sampling_temperature,
            top_p=self.sampling_top_p,
            top_k=self.sampling_top_k,
            clip=self.kronos_clip,
        )

    @property
    def chronos_config(self) -> ChronosConfig:
        quantiles = tuple(
            float(q.strip()) for q in self.chronos_quantiles.split(",") if q.strip()
        ) or (0.1, 0.25, 0.5, 0.75, 0.9)
        if 0.5 not in quantiles:
            quantiles = tuple(sorted(set(quantiles) | {0.5}))
        return ChronosConfig(
            model_repo=self.chronos_model,
            device=self.chronos_device,
            context_length=self.chronos_context_length,
            prediction_length=self.prediction_length,
            quantile_levels=quantiles,
            use_ohlc_covariates=self.chronos_use_ohlc_covariates,
            context_upsampling=self.chronos_context_upsampling,
        )

    def gbdt_config(self, model_key: str) -> TabularGBDTConfig:
        key = model_key.strip().lower()
        meta = {
            "xgboost": ("XGBoost", self.xgboost_device, self.xgboost_context_length),
            "lightgbm": ("LightGBM", self.lightgbm_device, self.lightgbm_context_length),
            "catboost": ("CatBoost", self.catboost_device, self.catboost_context_length),
        }
        if key not in meta:
            raise KeyError(f"Unsupported GBDT model key '{model_key}'")
        short_name, dev, ctx = meta[key]
        return TabularGBDTConfig(
            model_key=key,
            short_name=short_name,
            device=dev,
            context_length=int(ctx),
            prediction_length=int(self.prediction_length),
            n_estimators=int(self.gbdt_n_estimators),
            learning_rate=float(self.gbdt_learning_rate),
            max_depth=int(self.gbdt_max_depth),
            early_stopping_rounds=int(self.gbdt_early_stopping_rounds),
            val_fraction=float(self.gbdt_val_fraction),
            min_train_candles=int(self.gbdt_min_train_candles),
            train_candles=int(self.gbdt_train_candles),
        )

    @property
    def orchestration_config(self) -> ModelOrchestrationConfig:
        return ModelOrchestrationConfig(
            enabled_models=self.enabled_model_list,
            parallel_inference=self.parallel_inference,
            inference_timeout_seconds=self.inference_timeout_seconds,
            combined_decision_mode=self.combined_decision_mode,
            neutral_threshold_pct=self.direction_neutral_threshold_pct,
        )

    def execution_policy(self, force_demo_trade: Optional[bool] = None) -> GlobalExecutionPolicy:
        master_demo = self.demo_trading_enabled if force_demo_trade is None else bool(force_demo_trade)
        dur = self.effective_duration_seconds
        enabled_list = self.enabled_model_list

        def _exec_flag(val: Optional[bool], default_val: bool) -> bool:
            return master_demo and (default_val if val is None else bool(val))

        engines = {
            "KRONOS": EngineExecutionPolicy(
                engine_id="KRONOS",
                enabled=self.kronos_enabled and "kronos" in enabled_list,
                demo_execution_enabled=_exec_flag(self.kronos_demo_execution_enabled, False),
                stake=float(self.kronos_demo_stake if self.kronos_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
            "CHRONOS": EngineExecutionPolicy(
                engine_id="CHRONOS",
                enabled=self.chronos_enabled and "chronos" in enabled_list,
                demo_execution_enabled=_exec_flag(self.chronos_demo_execution_enabled, False),
                stake=float(self.chronos_demo_stake if self.chronos_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
            "XGBOOST": EngineExecutionPolicy(
                engine_id="XGBOOST",
                enabled=self.xgboost_enabled and "xgboost" in enabled_list,
                demo_execution_enabled=_exec_flag(self.xgboost_demo_execution_enabled, False),
                stake=float(self.xgboost_demo_stake if self.xgboost_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
            "LIGHTGBM": EngineExecutionPolicy(
                engine_id="LIGHTGBM",
                enabled=self.lightgbm_enabled and "lightgbm" in enabled_list,
                demo_execution_enabled=_exec_flag(self.lightgbm_demo_execution_enabled, False),
                stake=float(self.lightgbm_demo_stake if self.lightgbm_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
            "CATBOOST": EngineExecutionPolicy(
                engine_id="CATBOOST",
                enabled=self.catboost_enabled and "catboost" in enabled_list,
                demo_execution_enabled=_exec_flag(self.catboost_demo_execution_enabled, False),
                stake=float(self.catboost_demo_stake if self.catboost_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
            "COMBINED": EngineExecutionPolicy(
                engine_id="COMBINED",
                enabled=self.combined_enabled and len(enabled_list) >= 2,
                demo_execution_enabled=_exec_flag(self.combined_demo_execution_enabled, True),
                stake=float(self.combined_demo_stake if self.combined_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
            "HIGH_VOTE": EngineExecutionPolicy(
                engine_id="HIGH_VOTE",
                enabled=self.high_vote_enabled and len(enabled_list) >= 2,
                demo_execution_enabled=_exec_flag(self.high_vote_demo_execution_enabled, True),
                stake=float(self.high_vote_demo_stake if self.high_vote_demo_stake is not None else self.demo_stake),
                duration_seconds=dur,
                research_budget=self.engine_research_budget,
            ),
        }
        return GlobalExecutionPolicy(
            account_type=self.deriv_account_type,
            real_trading_enabled=self.real_trading_enabled or self.trading_enabled,
            max_open_trades_per_engine=self.max_open_trades_per_engine,
            max_total_open_trades=self.max_total_open_trades,
            max_total_demo_exposure=self.max_total_demo_exposure,
            max_daily_trades_per_engine=self.demo_max_daily_trades,
            max_daily_loss_per_engine=self.demo_max_daily_loss,
            max_consecutive_losses=self.demo_max_consecutive_losses,
            min_payout_rate=self.demo_min_payout_rate,
            min_predicted_move_pct=self.demo_min_predicted_move_pct,
            engines=engines,
        )

    # Storage paths
    @property
    def kronos_cache_dir(self) -> Path:
        return self.models_dir / "kronos"

    @property
    def chronos_cache_dir(self) -> Path:
        return self.models_dir / "chronos"

    @property
    def xgboost_cache_dir(self) -> Path:
        return self.models_dir / "xgboost"

    @property
    def lightgbm_cache_dir(self) -> Path:
        return self.models_dir / "lightgbm"

    @property
    def catboost_cache_dir(self) -> Path:
        return self.models_dir / "catboost"

    def model_cache_dir(self, model_key: str) -> Path:
        return self.models_dir / model_key.strip().lower()

    @property
    def hf_cache_dir(self) -> Path:
        return self.models_dir / "hf_cache"

    @property
    def historical_data_dir(self) -> Path:
        return self.data_dir / "historical"

    @property
    def live_data_dir(self) -> Path:
        return self.data_dir / "live"

    @property
    def predictions_data_dir(self) -> Path:
        return self.data_dir / "predictions"

    @property
    def evaluation_data_dir(self) -> Path:
        return self.data_dir / "evaluation"

    @property
    def trades_data_dir(self) -> Path:
        return self.data_dir / "trades"

    def engine_predictions_dir(self, engine_id: str) -> Path:
        return self.predictions_data_dir / engine_id.strip().lower()

    def engine_trades_dir(self, engine_id: str) -> Path:
        return self.trades_data_dir / engine_id.strip().lower()

    def ensure_directories(self) -> None:
        dirs = [
            self.repositories_dir,
            self.models_dir,
            self.kronos_cache_dir,
            self.chronos_cache_dir,
            self.xgboost_cache_dir,
            self.lightgbm_cache_dir,
            self.catboost_cache_dir,
            self.hf_cache_dir,
            self.data_dir,
            self.historical_data_dir,
            self.live_data_dir,
            self.predictions_data_dir,
            self.evaluation_data_dir,
            self.trades_data_dir,
            self.logs_dir,
        ]
        for eng in ("kronos", "chronos", "xgboost", "lightgbm", "catboost", "combined", "high_vote"):
            dirs.append(self.engine_predictions_dir(eng))
            dirs.append(self.engine_trades_dir(eng))
        for path in dirs:
            path.mkdir(parents=True, exist_ok=True)

    def assert_research_only(self) -> None:
        if self.trading_enabled or self.real_trading_enabled:
            raise PermissionError("Real-money trading is strictly disabled.")
        if self.deriv_account_type.strip().lower() not in ("demo", "public", "paper"):
            raise PermissionError(
                f"Unsupported DERIV_ACCOUNT_TYPE='{self.deriv_account_type}'. Only 'demo' or 'public' is permitted."
            )

    def assert_demo_only(self) -> None:
        self.assert_research_only()
        if self.deriv_account_type.strip().lower() != "demo":
            raise PermissionError(
                f"Demo trading requires DERIV_ACCOUNT_TYPE='demo', got '{self.deriv_account_type}'."
            )

    def configure_hf_env(self) -> None:
        self.ensure_directories()
        os.environ.setdefault("HF_HOME", str(self.hf_cache_dir))
        os.environ.setdefault("HF_HUB_CACHE", str(self.hf_cache_dir))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    def safe_summary(self) -> Dict[str, Any]:
        policy = self.execution_policy()
        return {
            "project_root": str(self.project_root),
            "deriv_ws_public_url": self.deriv_ws_public_url,
            "deriv_rest_base": self.deriv_rest_base,
            "deriv_app_id_set": bool(self.deriv_app_id.strip()),
            "deriv_token_set": bool(self.effective_deriv_token),
            "deriv_account_type": self.deriv_account_type,
            "deriv_symbol": self.deriv_symbol or "(auto)",
            "candle_interval_seconds": self.candle_interval_seconds,
            "demo_duration_seconds": self.effective_duration_seconds,
            "prediction_length": self.prediction_length,
            "enabled_models": self.enabled_model_list,
            "kronos_model": self.kronos_model,
            "chronos_model": self.chronos_model,
            "combined_enabled": self.combined_enabled,
            "combined_decision_mode": self.combined_decision_mode,
            "parallel_inference": self.parallel_inference,
            "max_open_trades_per_engine": policy.max_open_trades_per_engine,
            "max_total_open_trades": policy.max_total_open_trades,
            "max_total_demo_exposure": policy.max_total_demo_exposure,
            "real_trading_enabled": self.real_trading_enabled,
            "trading_enabled": self.trading_enabled,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings

"""Shared test fixtures for Kronos AI Binary Trading Research System."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import Settings, get_settings


def make_test_candles(n: int = 450, interval_seconds: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    timestamps = [start + timedelta(seconds=i * interval_seconds) for i in range(n)]
    returns = 0.0005 * np.sin(np.arange(n) / 12.0) + rng.normal(0.0, 0.0004, n)
    close = 340.0 * np.exp(np.cumsum(returns))
    open_p = np.roll(close, 1)
    open_p[0] = 340.0
    spread = np.abs(rng.normal(0.15, 0.05, n))
    high = np.maximum(open_p, close) + spread
    low = np.minimum(open_p, close) - spread
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, utc=True),
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
        }
    )


@pytest.fixture()
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Create isolated settings pointing data/logs into pytest tmp_path while reusing local models."""
    monkeypatch.setenv("DERIV_APP_ID", "")
    monkeypatch.setenv("DERIV_AUTH_TOKEN", "")
    monkeypatch.setenv("DERIV_API_TOKEN", "")
    monkeypatch.setenv("TRADING_ENABLED", "false")
    monkeypatch.setenv("REAL_TRADING_ENABLED", "false")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    get_settings.cache_clear()
    root_dir = Path(__file__).resolve().parents[1]
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=root_dir / "models",
        repositories_dir=root_dir / "repositories",
        kronos_repo_dir=root_dir / "repositories" / "Kronos",
        chronos_repo_dir=root_dir / "repositories" / "Chronos",
        deriv_app_id="",
        deriv_auth_token=None,
        deriv_api_token=None,
        deriv_symbol="R_100",
        trading_enabled=False,
        real_trading_enabled=False,
    )
    settings.ensure_directories()
    yield settings
    get_settings.cache_clear()


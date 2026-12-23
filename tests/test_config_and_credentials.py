"""Tests for environment configuration, missing credentials, redaction, and safety locks."""
from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Settings
from src.utils.logger import redact_sensitive, register_secret


def test_environment_configuration_and_model_mapping(tmp_path: Path):
    s = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=tmp_path / "models",
        kronos_model="Kronos-mini",
        kronos_tokenizer="NeoQuasar/Kronos-Tokenizer-base",
        deriv_app_id="",
        deriv_api_token=None,
        deriv_auth_token=None,
        trading_enabled=False,
        real_trading_enabled=False,
    )
    assert s.kronos_model == "NeoQuasar/Kronos-mini"
    assert s.resolved_kronos_tokenizer == "NeoQuasar/Kronos-Tokenizer-2k"
    assert s.model_max_context == 2048
    s.assert_research_only()

    summary = s.safe_summary()
    assert summary["deriv_app_id_set"] is False
    assert summary["deriv_token_set"] is False
    assert summary["trading_enabled"] is False


def test_missing_credentials_allows_public_ws_and_blocks_real_trading(tmp_path: Path):
    s = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=tmp_path / "models",
        deriv_app_id="",
        deriv_api_token=None,
        deriv_auth_token=None,
        trading_enabled=True,
    )
    with pytest.raises(PermissionError, match="Real-money trading is strictly disabled"):
        s.assert_research_only()

    s_real = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=tmp_path / "models",
        deriv_account_type="real",
        trading_enabled=False,
    )
    with pytest.raises(PermissionError, match="Only 'demo' or 'public' is permitted"):
        s_real.assert_research_only()


def test_secret_redaction_never_exposes_tokens():
    fake_tok = "deriv_secret_token_99887766"
    register_secret(fake_tok)
    msg = f"Authorization: Bearer {fake_tok} failed on token={fake_tok}"
    cleaned = redact_sensitive(msg)
    assert fake_tok not in cleaned
    assert "REDACTED" in cleaned


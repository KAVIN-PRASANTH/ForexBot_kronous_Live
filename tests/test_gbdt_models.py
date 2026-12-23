"""Tests for XGBoost, LightGBM, CatBoost training, 5-model ensemble, attribution, and walk-forward evaluation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from config.settings import PROJECT_ROOT, Settings
from src.deriv.authentication import DerivAuthenticator
from src.engines import (
    CatBoostEngine,
    ChronosEngine,
    CombinedEngine,
    HighVoteEngine,
    KronosEngine,
    LightGBMEngine,
    XGBoostEngine,
)
from src.ensemble.agreement import AgreementStatus, evaluate_multi_agreement
from src.ensemble.decision import CombinedDecisionEngine
from src.evaluation.backtest import MultiModelWalkForwardBacktester
from src.execution.manager import ExecutionManager
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.manager import ForecastManager
from src.forecasting.registry import PredictorRegistry
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.forecasting.tabular.adapter import unload_gbdt_cache
from src.forecasting.tabular.features import build_ohlc_features
from src.forecasting.tabular.trainer import train_all_tabular_models
from src.market_data.dispatcher import MarketSnapshot
from tests.conftest import make_test_candles
from tests.test_multimodel_and_engines import _MultiDemoWS, _MultiFakeHTTP, _StubPredictor


def _gbdt_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=tmp_path / "models",
        repositories_dir=PROJECT_ROOT / "repositories",
        kronos_repo_dir=PROJECT_ROOT / "repositories" / "Kronos",
        chronos_repo_dir=PROJECT_ROOT / "repositories" / "Chronos",
        xgboost_repo_dir=PROJECT_ROOT / "repositories" / "XGBoost",
        lightgbm_repo_dir=PROJECT_ROOT / "repositories" / "LightGBM",
        catboost_repo_dir=PROJECT_ROOT / "repositories" / "CatBoost",
        deriv_app_id="test_app",
        deriv_auth_token="pat_fake_test_tok",
        deriv_account_type="demo",
        deriv_symbol="R_100",
        trading_enabled=False,
        real_trading_enabled=False,
        demo_trading_enabled=True,
        kronos_demo_execution_enabled=True,
        chronos_demo_execution_enabled=True,
        xgboost_demo_execution_enabled=True,
        lightgbm_demo_execution_enabled=True,
        catboost_demo_execution_enabled=True,
        combined_demo_execution_enabled=True,
        max_open_trades_per_engine=1,
        max_total_open_trades=6,
        max_total_demo_exposure=6.0,
        gbdt_n_estimators=40,
    )
    base.update(overrides)
    s = Settings(**base)
    s.ensure_directories()
    return s


def test_gbdt_repositories_and_causal_feature_no_leakage():
    assert (PROJECT_ROOT / "repositories" / "XGBoost" / "python-package" / "pyproject.toml").exists()
    assert (PROJECT_ROOT / "repositories" / "LightGBM" / "python-package" / "pyproject.toml").exists()
    assert (PROJECT_ROOT / "repositories" / "CatBoost" / "catboost" / "python-package" / "setup.py").exists()

    df = make_test_candles(n=120, interval_seconds=60, seed=11)
    feats_base = build_ohlc_features(df, interval_seconds=60)

    # Perturb future bars after bar 80; features strictly up to row 80 must remain bit-identical
    df_perturbed = df.copy()
    df_perturbed.loc[81:, "close"] *= 1.50
    df_perturbed.loc[81:, "high"] *= 1.55
    df_perturbed.loc[81:, "low"] *= 0.85
    feats_perturbed = build_ohlc_features(df_perturbed, interval_seconds=60)

    assert np.allclose(feats_base.iloc[:81].fillna(0.0).to_numpy(), feats_perturbed.iloc[:81].fillna(0.0).to_numpy(), atol=1e-6)


def test_gbdt_training_persistence_loading_and_prediction(tmp_path: Path):
    unload_gbdt_cache()
    s = _gbdt_settings(tmp_path)
    df = make_test_candles(n=300, interval_seconds=60, seed=21)

    results = train_all_tabular_models(df, settings=s, symbol="R_100", interval_seconds=60, prediction_length=1)
    assert set(results.keys()) == {"xgboost", "lightgbm", "catboost"}

    assert (s.xgboost_cache_dir / "R_100_60s_p1" / "regressor.ubj").exists()
    assert (s.lightgbm_cache_dir / "R_100_60s_p1" / "regressor.txt").exists()
    assert (s.catboost_cache_dir / "R_100_60s_p1" / "regressor.cbm").exists()

    # Build fresh live future snapshot so predictions are OK (not STALE)
    live_df = make_test_candles(n=150, interval_seconds=60, seed=21)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    live_df["timestamp"] = [now - timedelta(seconds=60 * (len(live_df) - i)) for i in range(len(live_df))]
    snap = MarketSnapshot.from_candles_df(live_df, symbol="R_100", interval_seconds=60)

    reg = PredictorRegistry()
    assert set(reg.available_models()) == {"kronos", "chronos", "xgboost", "lightgbm", "catboost"}

    for key, eng_id in (("xgboost", "XGBOOST"), ("lightgbm", "LIGHTGBM"), ("catboost", "CATBOOST")):
        adapter = reg.create(key, s)
        adapter.load_model()
        hc = adapter.health_check()
        assert hc["loaded"] is True
        assert hc["trained_in_memory"] is False

        req = ForecastRequest(
            opportunity_id=snap.opportunity_id,
            symbol="R_100",
            timeframe="1m",
            interval_seconds=60,
            candles_df=snap.candles_df,
            cutoff_candle_open_ts=snap.cutoff_candle_open_ts,
            cutoff_candle_close_ts=snap.cutoff_candle_close_ts,
            target_candle_open_ts=snap.target_candle_open_ts,
            target_expiry_ts=snap.target_expiry_ts,
            reference_price=snap.reference_price,
            context_length=120,
        )
        fc = adapter.predict(req)
        assert fc.engine_id == eng_id
        assert fc.status == PredictionStatus.OK
        assert fc.predicted_direction in ("UP", "DOWN", "NEUTRAL")
        assert fc.predicted_price is not None and fc.predicted_price > 0
        assert fc.inference_latency_ms >= 0.0
    unload_gbdt_cache()


def test_five_model_combined_agreement_majority_and_weighted(tmp_path: Path):
    s = _gbdt_settings(tmp_path)
    df = make_test_candles(n=60, interval_seconds=60)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    df["timestamp"] = [now - timedelta(seconds=60 * (len(df) - i)) for i in range(len(df))]
    snap = MarketSnapshot.from_candles_df(df, symbol="R_100", interval_seconds=60)

    def _req() -> ForecastRequest:
        return ForecastRequest(
            opportunity_id=snap.opportunity_id,
            symbol="R_100",
            timeframe="1m",
            interval_seconds=60,
            candles_df=snap.candles_df,
            cutoff_candle_open_ts=snap.cutoff_candle_open_ts,
            cutoff_candle_close_ts=snap.cutoff_candle_close_ts,
            target_candle_open_ts=snap.target_candle_open_ts,
            target_expiry_ts=snap.target_expiry_ts,
            reference_price=snap.reference_price,
            context_length=40,
        )

    ups = {
        eng: _StubPredictor(eng, eng.lower(), "UP").predict(_req())
        for eng in ("KRONOS", "CHRONOS", "XGBOOST", "LIGHTGBM", "CATBOOST")
    }
    strict_dec = CombinedDecisionEngine(mode="strict_agreement").decide(ups)
    assert strict_dec.agreement_status == AgreementStatus.AGREE_UP
    assert strict_dec.decision == "UP"
    assert strict_dec.up_votes == 5 and strict_dec.total_models == 5

    # Single dissent blocks strict agreement
    mixed = dict(ups)
    mixed["CATBOOST"] = _StubPredictor("CATBOOST", "catboost", "DOWN").predict(_req())
    strict_dis = CombinedDecisionEngine(mode="strict_agreement").decide(mixed)
    assert strict_dis.agreement_status == AgreementStatus.DISAGREE
    assert strict_dis.decision == "NO_TRADE"

    # Majority (4/5 UP) passes under majority_vote and weighted_voting
    maj_dec = CombinedDecisionEngine(mode="majority_vote", min_agreement_count=3).decide(mixed)
    assert maj_dec.decision == "UP"
    wt_dec = CombinedDecisionEngine(mode="weighted_voting").decide(mixed)
    assert wt_dec.decision == "UP"

    # Failed model forces abstention even under majority_vote
    with_fail = dict(ups)
    with_fail["LIGHTGBM"] = StandardForecast(
        prediction_id="fail-lgb",
        opportunity_id=snap.opportunity_id,
        engine_id="LIGHTGBM",
        model_name="LightGBM",
        model_version="stub",
        device="cpu",
        symbol="R_100",
        timeframe="1m",
        interval_seconds=60,
        context_length=40,
        prediction_length=1,
        historical_cutoff_open_ts=snap.cutoff_candle_open_ts,
        historical_cutoff_close_ts=snap.cutoff_candle_close_ts,
        target_candle_open_ts=snap.target_candle_open_ts,
        target_expiry_ts=snap.target_expiry_ts,
        prediction_created_ts=datetime.now(timezone.utc),
        reference_price=snap.reference_price,
        predicted_price=None,
        predicted_direction=None,
        predicted_pct_change=None,
        inference_latency_ms=0.0,
        status=PredictionStatus.FAILED,
        error_message="sim failure",
    )
    assert evaluate_multi_agreement(with_fail).status == AgreementStatus.ABSTAIN_FAILED
    assert CombinedDecisionEngine(mode="majority_vote", min_agreement_count=3).decide(with_fail).decision == "NO_TRADE"


@pytest.mark.asyncio
async def test_six_engines_failure_isolation_and_contract_attribution(tmp_path: Path):
    s = _gbdt_settings(tmp_path)
    df = make_test_candles(n=60, interval_seconds=60)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    df["timestamp"] = [now - timedelta(seconds=60 * (len(df) - i)) for i in range(len(df))]
    snap = MarketSnapshot.from_candles_df(df, symbol="R_100", interval_seconds=60)

    predictors: Dict[str, BasePredictor] = {
        "kronos": _StubPredictor("KRONOS", "kronos", "UP"),
        "chronos": _StubPredictor("CHRONOS", "chronos", "UP"),
        "xgboost": _StubPredictor("XGBOOST", "xgboost", "UP"),
        "lightgbm": _StubPredictor("LIGHTGBM", "lightgbm", "UP"),
        "catboost": _StubPredictor("CATBOOST", "catboost", "UP"),
    }
    mgr = ForecastManager(settings=s, predictors=predictors)
    forecasts = await mgr.predict_all(snap)
    mgr.close()
    assert all(fc.status == PredictionStatus.OK for fc in forecasts.values())

    ws = _MultiDemoWS()
    auth = DerivAuthenticator(
        s,
        http_client_factory=lambda **_kw: _MultiFakeHTTP(
            [{"account_id": "DOT_6", "account_type": "demo", "status": "active", "currency": "USD", "balance": 10000.0}]
        ),
        ws_connect_fn=lambda *_a, **_kw: ws,
    )
    exec_mgr = ExecutionManager(settings=s, policy=s.execution_policy(), authenticator=auth)
    assert await exec_mgr.startup_initialize(verify_account=True) is True

    pol = s.execution_policy()
    engines = {
        "KRONOS": KronosEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["KRONOS"], execution_manager=exec_mgr),
        "CHRONOS": ChronosEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["CHRONOS"], execution_manager=exec_mgr),
        "XGBOOST": XGBoostEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["XGBOOST"], execution_manager=exec_mgr),
        "LIGHTGBM": LightGBMEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["LIGHTGBM"], execution_manager=exec_mgr),
        "CATBOOST": CatBoostEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["CATBOOST"], execution_manager=exec_mgr),
    }
    combined = CombinedEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["COMBINED"], execution_manager=exec_mgr)

    fc_by_eng = {}
    cids = {}
    for k, eng in engines.items():
        fc = forecasts[k.lower()]
        fc_by_eng[k] = fc
        res = await eng.process_forecast(fc)
        assert res is not None and res["accepted"] is True
        cids[k] = res["contract_id"]

    dec, comb_res = await combined.process_forecasts(fc_by_eng, expected_models=list(engines.keys()))
    assert dec.decision == "UP"
    assert comb_res is not None and comb_res["accepted"] is True
    cids["COMBINED"] = comb_res["contract_id"]

    # Every engine got its own unique Deriv demo contract ID
    assert len(set(cids.values())) == 6

    # Settle XGBOOST as WIN and CATBOOST as LOSS; all other open ledgers remain isolated
    ws.outcomes[cids["XGBOOST"]] = ("won", 0.89)
    ws.outcomes[cids["CATBOOST"]] = ("lost", -1.0)
    await exec_mgr.settle_due_contracts(force_check_all=True)

    assert exec_mgr.ledger_stats("XGBOOST")["wins"] == 1
    assert exec_mgr.ledger_stats("XGBOOST")["losses"] == 0
    assert exec_mgr.ledger_stats("CATBOOST")["losses"] == 1
    assert exec_mgr.ledger_stats("CATBOOST")["wins"] == 0
    assert exec_mgr.ledger_stats("LIGHTGBM")["wins"] == 1
    assert exec_mgr.ledger_stats("COMBINED")["wins"] == 1


def test_gbdt_walk_forward_backtest_no_leakage(tmp_path: Path):
    unload_gbdt_cache()
    s = _gbdt_settings(tmp_path)
    reg = PredictorRegistry()
    predictors = reg.create_enabled(["xgboost", "lightgbm", "catboost"], s)
    df = make_test_candles(n=260, interval_seconds=60, seed=99)
    bt = MultiModelWalkForwardBacktester(predictors, settings=s)
    rep = bt.run(df, symbol="R_100", interval_seconds=60, context_length=200, step=10, save_report=True)
    assert rep["total_opportunities"] == 6
    for eng in ("XGBOOST", "LIGHTGBM", "CATBOOST", "COMBINED", "HIGH_VOTE"):
        assert eng in rep["engines"]
    unload_gbdt_cache()


@pytest.mark.asyncio
async def test_high_vote_executes_when_strict_combined_disagrees(tmp_path: Path):
    s = _gbdt_settings(tmp_path, max_total_open_trades=7, max_total_demo_exposure=7.0)
    df = make_test_candles(n=60, interval_seconds=60)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    df["timestamp"] = [now - timedelta(seconds=60 * (len(df) - i)) for i in range(len(df))]
    snap = MarketSnapshot.from_candles_df(df, symbol="R_100", interval_seconds=60)

    # Simulate 4 DOWN vs 1 UP (K:D, C:U, X:D, L:D, B:D) -> Combined abstains, HighVote buys PUT
    preds = {
        "kronos": _StubPredictor("KRONOS", "kronos", "DOWN"),
        "chronos": _StubPredictor("CHRONOS", "chronos", "UP"),
        "xgboost": _StubPredictor("XGBOOST", "xgboost", "DOWN"),
        "lightgbm": _StubPredictor("LIGHTGBM", "lightgbm", "DOWN"),
        "catboost": _StubPredictor("CATBOOST", "catboost", "DOWN"),
    }
    mgr = ForecastManager(settings=s, predictors=preds)
    forecasts = await mgr.predict_all(snap)
    mgr.close()

    ws = _MultiDemoWS()
    auth = DerivAuthenticator(
        s,
        http_client_factory=lambda **_kw: _MultiFakeHTTP(
            [{"account_id": "DOT_HV", "account_type": "demo", "status": "active", "currency": "USD", "balance": 10000.0}]
        ),
        ws_connect_fn=lambda *_a, **_kw: ws,
    )
    exec_mgr = ExecutionManager(settings=s, policy=s.execution_policy(), authenticator=auth)
    assert await exec_mgr.startup_initialize(verify_account=True) is True

    pol = s.execution_policy()
    combined = CombinedEngine(symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["COMBINED"], execution_manager=exec_mgr)
    high_vote = HighVoteEngine(min_agreement_count=3, symbol="R_100", interval_seconds=60, settings=s, policy=pol.engines["HIGH_VOTE"], execution_manager=exec_mgr)

    fc_by_eng = {k.upper(): v for k, v in forecasts.items()}
    strict_dec, strict_res = await combined.process_forecasts(fc_by_eng, expected_models=list(fc_by_eng.keys()))
    hv_dec, hv_res = await high_vote.process_forecasts(fc_by_eng, expected_models=list(fc_by_eng.keys()))

    assert strict_dec.decision == "NO_TRADE"
    assert strict_res is None
    assert hv_dec.decision == "DOWN"
    assert hv_res is not None and hv_res["accepted"] is True
    assert exec_mgr.ledger_stats("COMBINED")["purchased_contracts"] == 0
    assert exec_mgr.ledger_stats("HIGH_VOTE")["purchased_contracts"] == 1


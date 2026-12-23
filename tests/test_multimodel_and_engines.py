"""Comprehensive tests for multi-model forecasting, Chronos, Combined agreement, attribution, and dashboard."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd
import pytest
from rich.console import Console

from config.settings import PROJECT_ROOT, Settings
from main import _apply_mode_policy
from src.dashboard.terminal_ui import MultiModelDashboardState, render_multi_model_dashboard
from src.deriv.authentication import DerivAuthenticator
from src.deriv.client import DerivWebSocketClient
from src.engines.chronos_engine import ChronosEngine
from src.engines.combined_engine import CombinedEngine
from src.engines.kronos_engine import KronosEngine
from src.ensemble.agreement import AgreementStatus, evaluate_agreement
from src.ensemble.decision import CombinedDecisionEngine
from src.evaluation.backtest import MultiModelWalkForwardBacktester
from src.evaluation.comparison import build_engine_comparison
from src.execution.manager import ExecutionManager
from src.forecasting.base_predictor import BasePredictor
from src.forecasting.chronos.predictor import ChronosPredictorAdapter
from src.forecasting.manager import ForecastManager
from src.forecasting.schemas import ForecastRequest, PredictionStatus, StandardForecast
from src.market_data.dispatcher import MarketDataDispatcher, MarketSnapshot
from src.storage.migration import migrate_legacy_kronos_data, reset_saved_data
from tests.conftest import make_test_candles


class _StubPredictor(BasePredictor):
    def __init__(self, engine_id: str, model_key: str, direction: str, *, fail: bool = False, delay_s: float = 0.0):
        self.engine_id = engine_id
        self.model_key = model_key
        self._direction = direction
        self._fail = fail
        self._delay_s = delay_s
        self.loaded = False

    def load_model(self) -> None:
        self.loaded = True

    def unload_model(self) -> None:
        self.loaded = False

    def health_check(self) -> Dict[str, Any]:
        return {"engine_id": self.engine_id, "model_key": self.model_key, "loaded": self.loaded, "model_name": self.model_key, "device": "cpu", "load_time_seconds": 0.01}

    def predict(self, request: ForecastRequest) -> StandardForecast:
        if self._delay_s > 0:
            import time
            time.sleep(self._delay_s)
        if self._fail:
            raise RuntimeError(f"Simulated {self.engine_id} failure")
        delta = 1.0 if self._direction == "UP" else (-1.0 if self._direction == "DOWN" else 0.0)
        pred_price = request.reference_price + delta
        pct = delta / request.reference_price if request.reference_price else 0.0
        now_utc = datetime.now(timezone.utc)
        return StandardForecast(
            prediction_id=f"{self.engine_id}:{request.opportunity_id}:stub",
            opportunity_id=request.opportunity_id,
            engine_id=self.engine_id,
            model_name=self.model_key,
            model_version="stub-1",
            device="cpu",
            symbol=request.symbol,
            timeframe=request.timeframe,
            interval_seconds=request.interval_seconds,
            context_length=request.context_length,
            prediction_length=request.prediction_length,
            historical_cutoff_open_ts=request.cutoff_candle_open_ts,
            historical_cutoff_close_ts=request.cutoff_candle_close_ts,
            target_candle_open_ts=request.target_candle_open_ts,
            target_expiry_ts=request.target_expiry_ts,
            prediction_created_ts=now_utc,
            reference_price=request.reference_price,
            predicted_price=pred_price,
            predicted_direction=self._direction,  # type: ignore[arg-type]
            predicted_pct_change=pct,
            inference_latency_ms=12.5,
            status=PredictionStatus.STALE if now_utc >= request.target_expiry_ts else PredictionStatus.OK,
        )


def _make_live_snapshot(symbol: str = "R_100", interval_sec: int = 60, n: int = 60) -> MarketSnapshot:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    df = make_test_candles(n=n, interval_seconds=interval_sec)
    # Shift timestamps so the latest closed candle just ended at `now`, and target is `now + interval_sec`
    start = now - timedelta(seconds=n * interval_sec)
    df["timestamp"] = pd.to_datetime([start + timedelta(seconds=i * interval_sec) for i in range(n)], utc=True)
    return MarketSnapshot.from_candles_df(df, symbol=symbol, interval_seconds=interval_sec, prediction_length=1)


class _MultiFakeHTTP:
    def __init__(self, accounts_payload: List[dict]):
        self.accounts_payload = accounts_payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def get(self, *_a, **_kw):
        class R:
            status_code = 200
            is_success = True
            text = ""
            def json(_s): return {"data": self.accounts_payload}
        return R()

    async def post(self, *_a, **_kw):
        class R:
            status_code = 200
            is_success = True
            text = ""
            def json(_s): return {"data": {"url": "wss://api.derivws.com/trading/v1/options/ws/demo?otp=fake"}}
        return R()


class _MultiDemoWS:
    def __init__(self, *, outcomes: Dict[str, tuple[str, float]] | None = None, lose_buy_response: bool = False):
        self.sent: List[dict] = []
        self.outcomes = outcomes or {}
        self.lose_buy_response = lose_buy_response
        self._seq = 900000
        self._bought: List[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def send(self, raw: str):
        self.sent.append(json.loads(raw))

    async def recv(self):
        req = self.sent[-1]
        rid = req["req_id"]
        if "contracts_for" in req:
            return json.dumps({
                "req_id": rid,
                "msg_type": "contracts_for",
                "contracts_for": {"available": [{"contract_type": "CALL", "expiry_type": "intraday", "min_contract_duration": "15s", "max_contract_duration": "1d"}]},
            })
        if "balance" in req:
            return json.dumps({"req_id": rid, "msg_type": "balance", "balance": {"balance": 10000.0, "currency": "USD"}})
        if "proposal" in req:
            return json.dumps({
                "req_id": rid,
                "msg_type": "proposal",
                "proposal": {"id": f"PROP_{rid}", "ask_price": 1.0, "payout": 1.90, "spot": 340.5},
            })
        if "buy" in req:
            self._seq += 1
            cid = self._seq
            self._bought.append({
                "contract_id": cid,
                "underlying_symbol": "R_100",
                "contract_type": "CALL",
                "buy_price": 1.0,
                "payout": 1.90,
                "date_start": datetime.now(timezone.utc).timestamp(),
            })
            if self.lose_buy_response:
                raise TimeoutError("Simulated lost buy response")
            return json.dumps({
                "req_id": rid,
                "msg_type": "buy",
                "buy": {"contract_id": cid, "buy_price": 1.0, "payout": 1.90, "balance_after": 9999.0},
            })
        if "portfolio" in req:
            return json.dumps({"req_id": rid, "msg_type": "portfolio", "portfolio": {"contracts": self._bought}})
        if "proposal_open_contract" in req:
            cid = str(req["contract_id"])
            status, profit = self.outcomes.get(cid, ("won", 0.90))
            return json.dumps({
                "req_id": rid,
                "msg_type": "proposal_open_contract",
                "proposal_open_contract": {
                    "contract_id": int(cid),
                    "is_expired": 1,
                    "status": status,
                    "profit": profit,
                    "buy_price": 1.0,
                    "sell_price": 1.0 + profit if profit > 0 else 0.0,
                },
            })
        raise AssertionError(f"Unexpected WS req: {req}")


def _build_test_settings(tmp_path: Path, **overrides) -> Settings:
    root = Path(__file__).resolve().parents[1]
    base = dict(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=root / "models",
        repositories_dir=root / "repositories",
        kronos_repo_dir=root / "repositories" / "Kronos",
        chronos_repo_dir=root / "repositories" / "Chronos",
        deriv_app_id="test_app",
        deriv_auth_token="pat_fake_test_tok",
        deriv_account_type="demo",
        deriv_symbol="R_100",
        trading_enabled=False,
        real_trading_enabled=False,
        demo_trading_enabled=True,
        kronos_enabled=True,
        chronos_enabled=True,
        combined_enabled=True,
        kronos_demo_execution_enabled=True,
        chronos_demo_execution_enabled=True,
        combined_demo_execution_enabled=True,
        max_open_trades_per_engine=1,
        max_total_open_trades=3,
        max_total_demo_exposure=3.0,
    )
    base.update(overrides)
    s = Settings(**base)
    s.ensure_directories()
    return s


def test_project_root_resolution_and_legacy_migration(tmp_path: Path):
    assert (PROJECT_ROOT / "repositories" / "Kronos" / "model" / "kronos.py").exists()
    assert (PROJECT_ROOT / "repositories" / "Chronos" / "src" / "chronos" / "__init__.py").exists()
    assert (PROJECT_ROOT / "models" / "chronos" / "amazon--chronos-3-mini" / "config.json").exists()

    s = _build_test_settings(tmp_path)
    # Seed legacy records
    (s.predictions_data_dir / "predictions.jsonl").write_text(
        json.dumps({"symbol": "R_100", "interval_seconds": 60, "input_data_timestamp": "2026-12-23T16:00:00+00:00", "prediction_timestamp": "2026-12-23T16:01:00+00:00", "reference_close": 340.0, "predicted_close": 340.5, "predicted_direction": "UP"}) + "\n",
        encoding="utf-8",
    )
    (s.evaluation_data_dir / "evaluations.jsonl").write_text(
        json.dumps({"symbol": "R_100", "interval_seconds": 60, "prediction_timestamp": "2026-12-23T16:01:00+00:00", "predicted_direction": "UP", "actual_direction": "UP", "is_correct": True}) + "\n",
        encoding="utf-8",
    )
    (s.trades_data_dir / "demo_trades.jsonl").write_text(
        json.dumps({"order_id": "DEMO-1", "contract_id": "999", "symbol": "R_100", "status": "WIN", "profit": 0.89, "stake": 1.0, "payout": 1.89}) + "\n",
        encoding="utf-8",
    )

    counts = migrate_legacy_kronos_data(s)
    assert counts == {"predictions": 1, "evaluations": 1, "trades": 1}
    # Idempotent second run
    assert migrate_legacy_kronos_data(s) == {"predictions": 0, "evaluations": 0, "trades": 0}

    # Verify clean data reset removes persisted files and preserves directories
    reset_res = reset_saved_data(s, include_historical=True, include_logs=False)
    assert reset_res["data_files_removed"] >= 6
    assert not any(p.is_file() for p in s.predictions_data_dir.rglob("*"))
    assert not any(p.is_file() for p in s.trades_data_dir.rglob("*"))

    # Default policy executes demo trades ONLY for COMBINED engine
    default_s = Settings(_env_file=None, data_dir=tmp_path / "d2", logs_dir=tmp_path / "l2", models_dir=s.models_dir)
    pol = default_s.execution_policy()
    assert pol.engines["KRONOS"].demo_execution_enabled is False
    assert pol.engines["CHRONOS"].demo_execution_enabled is False
    assert pol.engines["COMBINED"].demo_execution_enabled is True


def test_chronos_3_mini_sample_inference_and_uncertainty(isolated_settings: Settings):
    adapter = ChronosPredictorAdapter(settings=isolated_settings)
    adapter.load_model()
    sample_csv = PROJECT_ROOT / "repositories" / "Kronos" / "tests" / "data" / "regression_input.csv"
    df = pd.read_csv(sample_csv)
    df["timestamp"] = pd.to_datetime(df["timestamps"], utc=True)
    snap = MarketSnapshot.from_candles_df(
        df.iloc[:400][["timestamp", "open", "high", "low", "close"]],
        symbol="SAMPLE_REG",
        interval_seconds=300,
        prediction_length=1,
    )
    req = ForecastRequest(
        opportunity_id=snap.opportunity_id,
        symbol=snap.symbol,
        timeframe=snap.timeframe,
        interval_seconds=snap.interval_seconds,
        candles_df=snap.candles_df,
        cutoff_candle_open_ts=snap.cutoff_candle_open_ts,
        cutoff_candle_close_ts=snap.cutoff_candle_close_ts,
        target_candle_open_ts=snap.target_candle_open_ts,
        target_expiry_ts=snap.target_expiry_ts,
        reference_price=snap.reference_price,
        context_length=400,
        prediction_length=1,
    )
    res = adapter.predict(req)
    assert res.model_name == "chronos-3-mini"
    assert res.predicted_price is not None and res.predicted_price > 0
    assert res.predicted_direction in ("UP", "DOWN", "NEUTRAL")
    assert res.inference_latency_ms > 0
    assert res.uncertainty is not None
    assert "q10" in res.uncertainty and "q50" in res.uncertainty and "q90" in res.uncertainty and "iqr" in res.uncertainty


@pytest.mark.asyncio
async def test_shared_dispatcher_and_combined_decision_matrix(tmp_path: Path):
    s = _build_test_settings(tmp_path)
    snap = _make_live_snapshot()
    received: List[str] = []
    disp = MarketDataDispatcher()

    async def c1(sn: MarketSnapshot):
        received.append(f"c1:{sn.opportunity_id}")

    async def c2(sn: MarketSnapshot):
        received.append(f"c2:{sn.opportunity_id}")

    disp.subscribe(c1)
    disp.subscribe(c2)
    await disp.dispatch(snap)
    assert received == [f"c1:{snap.opportunity_id}", f"c2:{snap.opportunity_id}"]

    dec_eng = CombinedDecisionEngine("strict_agreement")
    req = ForecastRequest(
        opportunity_id=snap.opportunity_id,
        symbol=snap.symbol,
        timeframe=snap.timeframe,
        interval_seconds=snap.interval_seconds,
        candles_df=snap.candles_df,
        cutoff_candle_open_ts=snap.cutoff_candle_open_ts,
        cutoff_candle_close_ts=snap.cutoff_candle_close_ts,
        target_candle_open_ts=snap.target_candle_open_ts,
        target_expiry_ts=snap.target_expiry_ts,
        reference_price=snap.reference_price,
        context_length=40,
    )

    k_up = _StubPredictor("KRONOS", "kronos", "UP").predict(req)
    c_up = _StubPredictor("CHRONOS", "chronos", "UP").predict(req)
    k_dn = _StubPredictor("KRONOS", "kronos", "DOWN").predict(req)
    c_dn = _StubPredictor("CHRONOS", "chronos", "DOWN").predict(req)
    k_neu = _StubPredictor("KRONOS", "kronos", "NEUTRAL").predict(req)

    assert dec_eng.decide(k_up, c_up).decision == "UP"
    assert dec_eng.decide(k_dn, c_dn).decision == "DOWN"
    assert dec_eng.decide(k_up, c_dn).decision == "NO_TRADE"
    assert dec_eng.decide(k_dn, c_up).decision == "NO_TRADE"
    assert dec_eng.decide(k_neu, c_up).decision == "NO_TRADE"

    # Expired forecast rejected
    expired_snap = MarketSnapshot.from_candles_df(make_test_candles(40, 60), symbol="R_100", interval_seconds=60)
    exp_req = ForecastRequest(
        opportunity_id=expired_snap.opportunity_id,
        symbol="R_100",
        timeframe="1m",
        interval_seconds=60,
        candles_df=expired_snap.candles_df,
        cutoff_candle_open_ts=expired_snap.cutoff_candle_open_ts,
        cutoff_candle_close_ts=expired_snap.cutoff_candle_close_ts,
        target_candle_open_ts=expired_snap.target_candle_open_ts,
        target_expiry_ts=expired_snap.target_expiry_ts,
        reference_price=expired_snap.reference_price,
        context_length=40,
    )
    k_exp = _StubPredictor("KRONOS", "kronos", "UP").predict(exp_req)
    c_exp = _StubPredictor("CHRONOS", "chronos", "UP").predict(exp_req)
    assert k_exp.status == PredictionStatus.STALE
    assert k_exp.is_eligible_for_trade() is False
    assert evaluate_agreement(k_exp, c_exp).status == AgreementStatus.ABSTAIN_STALE

    # Mismatched opportunity rejected
    c_other = _StubPredictor("CHRONOS", "chronos", "UP").predict(
        ForecastRequest(
            opportunity_id="R_100:60:OTHER",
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
    )
    assert evaluate_agreement(k_up, c_other).status == AgreementStatus.ABSTAIN_MISMATCH


@pytest.mark.asyncio
async def test_deterministic_three_engines_agree_disagree_and_attribution(tmp_path: Path):
    s = _build_test_settings(tmp_path)
    ws = _MultiDemoWS(outcomes={"900001": ("won", 0.90), "900002": ("lost", -1.00), "900003": ("won", 0.90)})
    auth = DerivAuthenticator(
        s,
        http_client_factory=lambda **_kw: _MultiFakeHTTP([{"account_id": "DOT_1", "account_type": "demo", "status": "active", "currency": "USD", "balance": 10000.0}]),
        ws_connect_fn=lambda *_a, **_kw: ws,
    )
    exec_mgr = ExecutionManager(settings=s, policy=s.execution_policy(), authenticator=auth)
    assert await exec_mgr.startup_initialize(verify_account=True) is True

    k_eng = KronosEngine(symbol="R_100", interval_seconds=60, settings=s, policy=s.execution_policy().engines["KRONOS"], execution_manager=exec_mgr)
    c_eng = ChronosEngine(symbol="R_100", interval_seconds=60, settings=s, policy=s.execution_policy().engines["CHRONOS"], execution_manager=exec_mgr)
    m_eng = CombinedEngine(symbol="R_100", interval_seconds=60, settings=s, policy=s.execution_policy().engines["COMBINED"], execution_manager=exec_mgr)

    # Scenario 1: Both agree UP -> 3 independent contracts (900001, 900002, 900003)
    snap1 = _make_live_snapshot()
    mgr1 = ForecastManager(
        settings=s,
        predictors={
            "kronos": _StubPredictor("KRONOS", "kronos", "UP"),
            "chronos": _StubPredictor("CHRONOS", "chronos", "UP"),
        },
    )
    fc1 = await mgr1.predict_all(snap1)
    r_k = await k_eng.process_forecast(fc1["kronos"])
    r_c = await c_eng.process_forecast(fc1["chronos"])
    dec1, r_m = await m_eng.process_pair(fc1["kronos"], fc1["chronos"])
    mgr1.close()

    assert dec1.decision == "UP"
    assert r_k["accepted"] and r_c["accepted"] and r_m["accepted"]
    assert len({r_k["contract_id"], r_c["contract_id"], r_m["contract_id"]}) == 3
    assert exec_mgr.aggregate_open_count() == 3
    assert exec_mgr.aggregate_open_exposure() == pytest.approx(3.0)

    # Duplicate opportunity must be blocked
    dup_k = await k_eng.process_forecast(fc1["kronos"])
    assert dup_k is not None and dup_k["accepted"] is False

    # Scenario 4 & 5: Settle -> KRONOS WIN (+0.90), CHRONOS LOSS (-1.00), COMBINED WIN (+0.90)
    settled = await exec_mgr.settle_due_contracts(force_check_all=True)
    assert len(settled) == 3
    assert exec_mgr.ledger_stats("KRONOS")["wins"] == 1
    assert exec_mgr.ledger_stats("KRONOS")["realized_pnl"] == pytest.approx(0.90)
    assert exec_mgr.ledger_stats("CHRONOS")["losses"] == 1
    assert exec_mgr.ledger_stats("CHRONOS")["realized_pnl"] == pytest.approx(-1.00)
    assert exec_mgr.ledger_stats("COMBINED")["wins"] == 1
    assert exec_mgr.ledger_stats("COMBINED")["demo_win_rate_pct"] == pytest.approx(100.0)

    # Scenario 2: Models disagree -> KRONOS & CHRONOS execute, COMBINED abstains
    snap2 = _make_live_snapshot()
    # Shift opportunity slightly to avoid duplicate key from snap1
    snap2 = MarketSnapshot(
        **{
            **snap2.__dict__,
            "opportunity_id": "R_100:60:OPP2",
            "target_candle_open_ts": snap2.target_candle_open_ts + timedelta(minutes=1),
            "target_expiry_ts": snap2.target_expiry_ts + timedelta(minutes=1),
        }
    )
    mgr2 = ForecastManager(
        settings=s,
        predictors={
            "kronos": _StubPredictor("KRONOS", "kronos", "UP"),
            "chronos": _StubPredictor("CHRONOS", "chronos", "DOWN"),
        },
    )
    fc2 = await mgr2.predict_all(snap2)
    rk2 = await k_eng.process_forecast(fc2["kronos"])
    rc2 = await c_eng.process_forecast(fc2["chronos"])
    dec2, rm2 = await m_eng.process_pair(fc2["kronos"], fc2["chronos"])
    mgr2.close()

    assert rk2["accepted"] and rc2["accepted"]
    assert dec2.decision == "NO_TRADE" and rm2 is None

    # Restart recovery reconciles open contracts cleanly
    exec_mgr2 = ExecutionManager(settings=s, policy=s.execution_policy(), authenticator=auth)
    assert exec_mgr2.ledger_stats("KRONOS")["wins"] == 1
    assert exec_mgr2.ledger_stats("CHRONOS")["losses"] == 1
    assert len(exec_mgr2.all_known_contract_ids()) == 5


@pytest.mark.asyncio
async def test_failure_isolation_non_demo_block_and_lost_buy_recovery(tmp_path: Path):
    s = _build_test_settings(tmp_path)
    snap = _make_live_snapshot()

    # Scenario 3: Chronos fails -> Kronos succeeds cleanly
    mgr = ForecastManager(
        settings=s,
        predictors={
            "kronos": _StubPredictor("KRONOS", "kronos", "UP"),
            "chronos": _StubPredictor("CHRONOS", "chronos", "UP", fail=True),
        },
    )
    res = await mgr.predict_all(snap)
    mgr.close()
    assert res["kronos"].status == PredictionStatus.OK
    assert res["chronos"].status == PredictionStatus.FAILED

    # Scenario 6: Non-demo account blocks all purchases while allowing forecasting
    auth_real = DerivAuthenticator(
        s,
        http_client_factory=lambda **_kw: _MultiFakeHTTP([{"account_id": "REAL_1", "account_type": "real", "status": "active", "currency": "USD", "balance": 500.0}]),
    )
    exec_real = ExecutionManager(settings=s, policy=s.execution_policy(), authenticator=auth_real)
    assert await exec_real.startup_initialize(verify_account=True) is False
    k_eng_blocked = KronosEngine(symbol="R_100", interval_seconds=60, settings=s, policy=s.execution_policy().engines["KRONOS"], execution_manager=exec_real)
    blocked_res = await k_eng_blocked.process_forecast(res["kronos"])
    assert blocked_res is not None and blocked_res["accepted"] is False

    # Scenario 7: Lost buy response recovered via portfolio reconciliation (no duplicate purchase)
    s_ok = _build_test_settings(tmp_path / "recovery")
    ws_lost = _MultiDemoWS(lose_buy_response=True)
    auth_ok = DerivAuthenticator(
        s_ok,
        http_client_factory=lambda **_kw: _MultiFakeHTTP([{"account_id": "DOT_1", "account_type": "demo", "status": "active", "currency": "USD", "balance": 10000.0}]),
        ws_connect_fn=lambda *_a, **_kw: ws_lost,
    )
    exec_ok = ExecutionManager(settings=s_ok, policy=s_ok.execution_policy(), authenticator=auth_ok)
    await exec_ok.startup_initialize(verify_account=True)
    k_eng_ok = KronosEngine(symbol="R_100", interval_seconds=60, settings=s_ok, policy=s_ok.execution_policy().engines["KRONOS"], execution_manager=exec_ok)
    recovered = await k_eng_ok.process_forecast(res["kronos"])
    assert recovered["accepted"] is True
    assert recovered["recovered_after_timeout"] is True
    assert len(ws_lost._bought) == 1


def test_dashboard_rendering_and_execution_mode_policies(tmp_path: Path):
    s = _build_test_settings(tmp_path)
    base_pol = s.execution_policy()
    comb_only = _apply_mode_policy(base_pol, "combined")
    assert comb_only.engines["KRONOS"].enabled is True
    assert comb_only.engines["KRONOS"].demo_execution_enabled is False
    assert comb_only.engines["CHRONOS"].demo_execution_enabled is False
    assert comb_only.engines["COMBINED"].demo_execution_enabled is True

    fc_only = _apply_mode_policy(base_pol, "all", forecast_only=True)
    assert all(not ep.demo_execution_enabled for ep in fc_only.engines.values())

    snap = _make_live_snapshot()
    state = MultiModelDashboardState(settings=s, symbol="R_100", interval_seconds=60, shared_balance=10000.0)
    state.kronos_forecast = _StubPredictor("KRONOS", "kronos", "UP").predict(
        ForecastRequest(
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
    )
    state.chronos_forecast = _StubPredictor("CHRONOS", "chronos", "UP").predict(
        ForecastRequest(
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
    )
    state.combined_decision = CombinedDecisionEngine().decide(state.kronos_forecast, state.chronos_forecast)

    state.engine_demo_exec = {
        "KRONOS": False,
        "CHRONOS": False,
        "XGBOOST": False,
        "LIGHTGBM": False,
        "CATBOOST": False,
        "COMBINED": True,
        "HIGH_VOTE": True,
    }
    state.pred_summaries = {
        "KRONOS": {"correct_predictions": 2, "incorrect_predictions": 0, "directional_accuracy_pct": 100.0, "evaluated_predictions": 2},
        "CHRONOS": {"correct_predictions": 1, "incorrect_predictions": 1, "directional_accuracy_pct": 50.0, "evaluated_predictions": 2},
        "XGBOOST": {"correct_predictions": 2, "incorrect_predictions": 0, "directional_accuracy_pct": 100.0, "evaluated_predictions": 2},
        "LIGHTGBM": {"correct_predictions": 1, "incorrect_predictions": 1, "directional_accuracy_pct": 50.0, "evaluated_predictions": 2},
        "CATBOOST": {"correct_predictions": 2, "incorrect_predictions": 0, "directional_accuracy_pct": 100.0, "evaluated_predictions": 2},
        "COMBINED": {"correct_predictions": 1, "incorrect_predictions": 0, "directional_accuracy_pct": 100.0, "evaluated_predictions": 1, "coverage_pct": 50.0},
        "HIGH_VOTE": {"correct_predictions": 2, "incorrect_predictions": 0, "directional_accuracy_pct": 100.0, "evaluated_predictions": 2, "coverage_pct": 100.0},
    }
    state.trade_summaries = {
        **{eng: {"purchased_contracts": 0, "wins": 0, "losses": 0, "realized_pnl": 0.0, "demo_win_rate_pct": 0.0, "open_exposure": 0.0} for eng in ("KRONOS", "CHRONOS", "XGBOOST", "LIGHTGBM", "CATBOOST")},
        "COMBINED": {"purchased_contracts": 1, "wins": 1, "losses": 0, "realized_pnl": 0.89, "demo_win_rate_pct": 100.0, "open_exposure": 0.0},
        "HIGH_VOTE": {"purchased_contracts": 2, "wins": 2, "losses": 0, "realized_pnl": 1.78, "demo_win_rate_pct": 100.0, "open_exposure": 0.0},
    }

    console = Console(record=True, width=135)
    console.print(render_multi_model_dashboard(state))
    rendered = console.export_text()
    lines = rendered.splitlines()
    assert len(lines) <= 32
    for title in ("PANEL 1", "PANEL 2", "PANEL 3", "PANEL 4", "PANEL 5", "PANEL 6", "ENGINE PERFORMANCE"):
        assert title in rendered
    for eng_name in ("Kronos", "Chronos", "XGBoost", "LightGBM", "CatBoost", "Combined", "HighVote"):
        assert eng_name in rendered
    assert "Sig W/L" in rendered
    assert "2/0" in rendered
    assert "1/1" in rendered
    assert "OFF" in rendered
    # Ensure top row renders panels 1,2,3 together and bottom row renders panels 4,5,6 together
    assert len([ln for ln in lines if "PANEL 1" in ln and "PANEL 2" in ln and "PANEL 3" in ln]) == 1
    assert len([ln for ln in lines if "PANEL 4" in ln and "PANEL 5" in ln and "PANEL 6" in ln]) == 1


def test_multimodel_walk_forward_backtest_with_stubs(tmp_path: Path):
    s = _build_test_settings(tmp_path)
    bt = MultiModelWalkForwardBacktester(
        {
            "kronos": _StubPredictor("KRONOS", "kronos", "UP"),
            "chronos": _StubPredictor("CHRONOS", "chronos", "UP"),
        },
        settings=s,
    )
    df = make_test_candles(n=70, interval_seconds=60)
    rep = bt.run(df, symbol="R_100", interval_seconds=60, context_length=50, step=5, save_report=True)
    assert rep["total_opportunities"] == 4
    assert "KRONOS" in rep["engines"]
    assert "CHRONOS" in rep["engines"]
    assert "COMBINED" in rep["engines"]
    assert rep["agreement_subset_comparison"]["agreed_count"] == 4


@pytest.mark.asyncio
async def test_live_multimodel_and_demo_account_check():
    """Live integration test verifying Deriv public WS + Chronos/Kronos models + demo account."""
    from config.settings import get_settings
    get_settings.cache_clear()
    s = get_settings()
    async with DerivWebSocketClient(settings=s) as client:
        info = await client.resolve_symbol("R_100")
        assert info.symbol == "R_100"
        exec_mgr = ExecutionManager(settings=s, public_client=client)
        verified = await exec_mgr.startup_initialize(verify_account=True)
        assert verified is True
        acct = exec_mgr.shared_account_summary()
        assert acct["account_type"] == "demo"
        assert float(acct["balance"]) > 0


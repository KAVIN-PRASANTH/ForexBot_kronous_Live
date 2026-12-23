"""Tests for strictly demo-only Deriv trade execution, risk limits, retries, and settlement."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

import pytest

from config.settings import Settings
from src.execution.deriv_demo import DerivDemoExecutor, seconds_to_deriv_duration


class _FakeHTTPResponse:
    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        return self._payload


class _FakeHTTPClient:
    def __init__(self, accounts_payload: List[dict]):
        self.accounts_payload = accounts_payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def get(self, url: str, headers: dict | None = None):
        return _FakeHTTPResponse(200, {"data": self.accounts_payload})

    async def post(self, url: str, headers: dict | None = None):
        return _FakeHTTPResponse(
            200,
            {"data": {"url": "wss://api.derivws.com/trading/v1/options/ws/demo?otp=fake_otp"}},
        )


def _demo_settings(tmp_path: Path) -> Settings:
    s = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        models_dir=tmp_path / "models",
        deriv_app_id="test_app",
        deriv_auth_token="pat_test_secret_token",
        deriv_account_type="demo",
        deriv_symbol="R_100",
        trading_enabled=False,
        real_trading_enabled=False,
        demo_trading_enabled=True,
        demo_stake=1.0,
        demo_max_daily_trades=2,
        demo_min_payout_rate=0.50,
    )
    s.ensure_directories()
    return s


@pytest.mark.asyncio
async def test_demo_executor_blocks_real_accounts(tmp_path: Path):
    s = _demo_settings(tmp_path)
    s.deriv_account_id = "REAL_123"
    ex = DerivDemoExecutor(
        s,
        http_client_factory=lambda **_kw: _FakeHTTPClient(
            [
                {"account_id": "REAL_123", "account_type": "real", "status": "active", "currency": "USD", "balance": 500.0},
                {"account_id": "DOT_999", "account_type": "demo", "status": "active", "currency": "USD", "balance": 10000.0},
            ]
        ),
    )
    with pytest.raises(PermissionError, match="Blocked non-demo account"):
        await ex.resolve_demo_account()

    s.deriv_account_id = None
    acct = await ex.resolve_demo_account()
    assert acct.account_id == "DOT_999"
    assert acct.account_type == "demo"


def test_seconds_to_deriv_duration_formatting():
    assert seconds_to_deriv_duration(30) == (30, "s")
    assert seconds_to_deriv_duration(60) == (1, "m")
    assert seconds_to_deriv_duration(300) == (5, "m")
    with pytest.raises(ValueError, match="at least 15 seconds"):
        seconds_to_deriv_duration(10)


@pytest.mark.asyncio
async def test_demo_executor_rejects_short_forex_duration(tmp_path: Path):
    s = _demo_settings(tmp_path)

    class _ContractsWS:
        def __init__(self):
            self.sent = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            rid = self.sent[-1]["req_id"]
            return json.dumps(
                {
                    "req_id": rid,
                    "msg_type": "contracts_for",
                    "contracts_for": {
                        "available": [
                            {
                                "contract_type": "CALL",
                                "expiry_type": "intraday",
                                "min_contract_duration": "15m",
                                "max_contract_duration": "1d",
                            }
                        ]
                    },
                }
            )

    ex = DerivDemoExecutor(s, ws_connect_fn=lambda *_a, **_kw: _ContractsWS())
    with pytest.raises(ValueError, match="900s"):
        await ex.validate_duration_for_symbol("frxEURUSD", 60)


@pytest.mark.asyncio
async def test_demo_executor_proposal_retry_buy_risk_and_settlement(tmp_path: Path):
    s = _demo_settings(tmp_path)
    buy_attempts = {"n": 0}

    class _DemoWS:
        def __init__(self):
            self.sent = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            req = self.sent[-1]
            rid = req["req_id"]
            if "contracts_for" in req:
                return json.dumps(
                    {
                        "req_id": rid,
                        "msg_type": "contracts_for",
                        "contracts_for": {
                            "available": [
                                {
                                    "contract_type": "CALL",
                                    "expiry_type": "intraday",
                                    "min_contract_duration": "15s",
                                    "max_contract_duration": "1d",
                                }
                            ]
                        },
                    }
                )
            if "balance" in req:
                return json.dumps({"req_id": rid, "msg_type": "balance", "balance": {"balance": 10000.0, "currency": "USD"}})
            if "proposal" in req:
                return json.dumps(
                    {
                        "req_id": rid,
                        "msg_type": "proposal",
                        "proposal": {"id": f"PROP_{rid}", "ask_price": 1.0, "payout": 1.90},
                    }
                )
            if "buy" in req:
                buy_attempts["n"] += 1
                if buy_attempts["n"] == 1:
                    return json.dumps(
                        {
                            "req_id": rid,
                            "msg_type": "buy",
                            "error": {"code": "InvalidContractProposal", "message": "Unknown contract proposal"},
                        }
                    )
                return json.dumps(
                    {
                        "req_id": rid,
                        "msg_type": "buy",
                        "buy": {"contract_id": 555666777, "buy_price": 1.0, "payout": 1.90, "balance_after": 9999.0},
                    }
                )
            if "proposal_open_contract" in req:
                return json.dumps(
                    {
                        "req_id": rid,
                        "msg_type": "proposal_open_contract",
                        "proposal_open_contract": {
                            "contract_id": 555666777,
                            "is_expired": 1,
                            "status": "won",
                            "profit": 0.90,
                            "sell_price": 1.90,
                        },
                    }
                )
            raise AssertionError(f"Unexpected request: {req}")

    ex = DerivDemoExecutor(
        s,
        http_client_factory=lambda **_kw: _FakeHTTPClient(
            [{"account_id": "DOT_999", "account_type": "demo", "status": "active", "currency": "USD", "balance": 10000.0}]
        ),
        ws_connect_fn=lambda *_a, **_kw: _DemoWS(),
    )

    # NEUTRAL skipped safely
    neutral_res = await ex.place_demo_trade(symbol="R_100", direction="NEUTRAL", stake=1.0, duration_seconds=60)
    assert neutral_res["accepted"] is False

    # Valid UP signal executes with retry on InvalidContractProposal
    trade_res = await ex.place_demo_trade(
        symbol="R_100",
        direction="UP",
        stake=1.0,
        duration_seconds=60,
        predicted_pct_change=0.001,
        client_order_key="R_100:60:2026-12-23T16:00:00+00:00",
    )
    assert trade_res["accepted"] is True
    assert trade_res["contract_id"] == "555666777"
    assert trade_res["contract_type"] == "CALL"
    assert buy_attempts["n"] == 2

    # Duplicate key blocked
    dup = await ex.place_demo_trade(
        symbol="R_100",
        direction="UP",
        stake=1.0,
        duration_seconds=60,
        client_order_key="R_100:60:2026-12-23T16:00:00+00:00",
    )
    assert dup["accepted"] is False

    # Settle open contract
    settled = await ex.settle_open_trades(force_check_all=True)
    assert len(settled) == 1
    assert settled[0]["status"] == "WIN"
    assert settled[0]["profit"] == pytest.approx(0.90)

    # Persisted across restart
    ex2 = DerivDemoExecutor(s)
    stats = ex2.get_stats()
    assert stats["total_trades"] == 1
    assert stats["wins"] == 1
    assert stats["total_pnl"] == pytest.approx(0.90)


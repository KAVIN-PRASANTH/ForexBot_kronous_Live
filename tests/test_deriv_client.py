"""Tests for Deriv async WebSocket client: discovery, reconnect, invalid payloads, and shutdown."""
from __future__ import annotations

import asyncio
import json
from typing import Any, List

import pytest

from config.settings import Settings
from src.deriv.client import DerivAPIError, DerivWebSocketClient
from src.deriv.historical import DerivHistoricalFetcher
from src.deriv.live_feed import DerivLiveFeed


class MockWebSocket:
    def __init__(self, script_fn):
        self.script_fn = script_fn
        self.incoming: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: List[dict] = []
        self.closed = False

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent.append(msg)
        responses = self.script_fn(msg, self)
        for r in responses:
            await self.incoming.put(r)

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self.incoming.put(StopAsyncIteration())

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self.incoming.get()
        if isinstance(item, StopAsyncIteration):
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item


@pytest.mark.asyncio
async def test_deriv_client_symbol_discovery_and_historical_candles(isolated_settings: Settings):
    def responder(msg, _ws):
        rid = msg["req_id"]
        if "active_symbols" in msg:
            return [
                json.dumps(
                    {
                        "req_id": rid,
                        "msg_type": "active_symbols",
                        "active_symbols": [
                            {
                                "underlying_symbol": "R_100",
                                "underlying_symbol_name": "Volatility 100 Index",
                                "market": "synthetic_index",
                                "submarket": "random_index",
                                "pip_size": 0.01,
                                "exchange_is_open": 1,
                                "is_trading_suspended": 0,
                            },
                            {
                                "underlying_symbol": "frxEURUSD",
                                "underlying_symbol_name": "EUR/USD",
                                "market": "forex",
                                "submarket": "major_pairs",
                                "pip_size": 0.0001,
                                "exchange_is_open": 1,
                                "is_trading_suspended": 0,
                            },
                        ],
                    }
                )
            ]
        if "ticks_history" in msg and msg.get("style") == "candles":
            return [
                json.dumps(
                    {
                        "req_id": rid,
                        "msg_type": "candles",
                        "candles": [
                            {"epoch": 1700000000, "open": 340.0, "high": 341.0, "low": 339.5, "close": 340.5},
                            {"epoch": 1700000060, "open": 340.5, "high": 342.0, "low": 340.0, "close": 341.2},
                            {"epoch": 1700000120, "open": 341.2, "high": 341.8, "low": 340.8, "close": 341.5},
                        ],
                    }
                )
            ]
        if "ping" in msg:
            return [json.dumps({"req_id": rid, "msg_type": "ping", "ping": "pong"})]
        return []

    async def fake_connect(*_args, **_kwargs):
        return MockWebSocket(responder)

    async with DerivWebSocketClient(settings=isolated_settings, ws_connect_fn=fake_connect) as client:
        syms = await client.discover_symbols(markets=("forex", "synthetic_index"))
        assert {s.symbol for s in syms} == {"R_100", "frxEURUSD"}

        resolved = await client.resolve_symbol("EUR/USD")
        assert resolved.symbol == "frxEURUSD"

        fetcher = DerivHistoricalFetcher(client)
        df, report = await fetcher.fetch_candles("R_100", interval_seconds=60, count=2, drop_incomplete_last=True)
        assert len(df) == 2
        assert report.is_valid is True
        assert list(df.columns) == ["timestamp", "open", "high", "low", "close"]


@pytest.mark.asyncio
async def test_deriv_client_handles_invalid_api_responses(isolated_settings: Settings):
    def responder(msg, _ws):
        rid = msg["req_id"]
        if "active_symbols" in msg:
            return [
                "not valid json {{{",
                json.dumps(
                    {
                        "req_id": rid,
                        "error": {"code": "MarketIsClosed", "message": "Market is closed"},
                    }
                ),
            ]
        if "ticks_history" in msg:
            return [json.dumps({"req_id": rid, "msg_type": "history", "history": {"times": [1, 2], "prices": [1.0]}})]
        return []

    async def fake_connect(*_args, **_kwargs):
        return MockWebSocket(responder)

    async with DerivWebSocketClient(settings=isolated_settings, ws_connect_fn=fake_connect) as client:
        with pytest.raises(DerivAPIError, match="Market is closed"):
            await client.discover_symbols(refresh=True)

        fetcher = DerivHistoricalFetcher(client)
        with pytest.raises(DerivAPIError, match="Mismatched times/prices"):
            await fetcher.fetch_ticks("R_100")


@pytest.mark.asyncio
async def test_deriv_client_reconnection_restores_subscriptions_and_backfills(isolated_settings: Settings):
    isolated_settings.ws_reconnect_base_delay = 0.05
    isolated_settings.ws_reconnect_max_delay = 0.1
    sockets: List[MockWebSocket] = []
    reconnected_event = asyncio.Event()
    backfill_event = asyncio.Event()

    def make_responder(conn_idx: int):
        def responder(msg, ws):
            rid = msg["req_id"]
            if "ticks" in msg and msg.get("subscribe") == 1:
                if conn_idx == 1:
                    reconnected_event.set()
                return [
                    json.dumps(
                        {
                            "req_id": rid,
                            "msg_type": "tick",
                            "subscription": {"id": f"sub_{conn_idx}"},
                            "tick": {"symbol": "R_100", "epoch": 1700000100 + conn_idx * 10, "quote": 345.0 + conn_idx},
                        }
                    )
                ]
            if "ping" in msg:
                return [json.dumps({"req_id": rid, "msg_type": "ping", "ping": "pong"})]
            return []

        return responder

    async def fake_connect(*_args, **_kwargs):
        idx = len(sockets)
        ws = MockWebSocket(make_responder(idx))
        sockets.append(ws)
        return ws

    client = DerivWebSocketClient(settings=isolated_settings, ws_connect_fn=fake_connect)

    async def on_reconnect():
        backfill_event.set()

    client.add_reconnect_hook(on_reconnect)
    await client.connect()
    q = await client.subscribe_ticks("R_100")
    first_tick = await asyncio.wait_for(q.get(), timeout=2.0)
    assert first_tick["price"] == pytest.approx(345.0)

    # Simulate abrupt network drop on first socket
    await sockets[0].incoming.put(ConnectionResetError("Simulated drop"))

    await asyncio.wait_for(reconnected_event.wait(), timeout=3.0)
    await asyncio.wait_for(backfill_event.wait(), timeout=3.0)
    second_tick = await asyncio.wait_for(q.get(), timeout=2.0)
    assert second_tick["price"] == pytest.approx(346.0)

    # Graceful shutdown
    await client.close()
    assert client.connection_state == "DISCONNECTED"


@pytest.mark.asyncio
async def test_live_deriv_public_ws_connectivity_and_ticks(isolated_settings: Settings):
    """Live network smoke test against official Deriv public WS endpoint."""
    async with DerivWebSocketClient(settings=isolated_settings) as client:
        syms = await client.discover_symbols(markets=("forex", "synthetic_index"))
        assert len(syms) > 0
        info = await client.resolve_symbol("R_100")
        assert info.symbol == "R_100"

        fetcher = DerivHistoricalFetcher(client)
        df, report = await fetcher.fetch_candles("R_100", interval_seconds=60, count=25, drop_incomplete_last=True)
        assert len(df) >= 20
        assert report.is_valid is True

        live_feed = DerivLiveFeed(
            client,
            settings=isolated_settings,
            symbol="R_100",
            interval_seconds=60,
            historical_count=25,
        )
        await live_feed.initialize()
        ticks_seen = []

        async def on_tick(ts, price, _inc):
            ticks_seen.append((ts, price))

        await live_feed.run(on_tick=on_tick, max_ticks=2)
        assert len(ticks_seen) >= 1


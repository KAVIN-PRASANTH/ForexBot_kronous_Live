"""End-to-end pipeline and graceful shutdown tests for Kronos live research loop."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from config.settings import Settings
from main import parse_args
from src.deriv.client import DerivWebSocketClient
from src.deriv.live_feed import DerivLiveFeed
from src.evaluation.metrics import EvaluationTracker
from src.forecasting.direction import DirectionClassifier
from src.forecasting.kronos_loader import load_kronos_once
from src.forecasting.predictor import KronosForecastService


@pytest.mark.asyncio
async def test_live_pipeline_tick_to_forecast_and_graceful_shutdown(isolated_settings: Settings):
    isolated_settings.kronos_model = "NeoQuasar/Kronos-mini"
    isolated_settings.kronos_tokenizer = "NeoQuasar/Kronos-Tokenizer-2k"
    isolated_settings.historical_candle_count = 32

    base_epoch = int(datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    hist_candles = [
        {
            "epoch": base_epoch + i * 60,
            "open": 340.0 + i * 0.1,
            "high": 340.3 + i * 0.1,
            "low": 339.8 + i * 0.1,
            "close": 340.1 + i * 0.1,
        }
        for i in range(34)
    ]

    class PipelineMockWS:
        def __init__(self):
            self.incoming: asyncio.Queue = asyncio.Queue()
            self.closed = False

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            rid = msg["req_id"]
            if "active_symbols" in msg:
                await self.incoming.put(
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
                                }
                            ],
                        }
                    )
                )
            elif "ticks_history" in msg:
                await self.incoming.put(
                    json.dumps({"req_id": rid, "msg_type": "candles", "candles": hist_candles})
                )
            elif "ticks" in msg and msg.get("subscribe") == 1:
                t_start = base_epoch + 34 * 60
                await self.incoming.put(
                    json.dumps(
                        {
                            "req_id": rid,
                            "msg_type": "tick",
                            "subscription": {"id": "sub_pipe"},
                            "tick": {"symbol": "R_100", "epoch": t_start + 5, "quote": 343.6},
                        }
                    )
                )
                # Next tick crosses into minute 35 -> closes minute 34 candle
                await self.incoming.put(
                    json.dumps(
                        {
                            "req_id": rid,
                            "msg_type": "tick",
                            "subscription": {"id": "sub_pipe"},
                            "tick": {"symbol": "R_100", "epoch": t_start + 62, "quote": 343.9},
                        }
                    )
                )
                # Next tick crosses into minute 36 -> closes minute 35 candle
                await self.incoming.put(
                    json.dumps(
                        {
                            "req_id": rid,
                            "msg_type": "tick",
                            "subscription": {"id": "sub_pipe"},
                            "tick": {"symbol": "R_100", "epoch": t_start + 122, "quote": 344.2},
                        }
                    )
                )

        async def close(self) -> None:
            if not self.closed:
                self.closed = True
                await self.incoming.put(StopAsyncIteration())

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if isinstance(item, StopAsyncIteration):
                raise StopAsyncIteration
            return item

    async def fake_connect(*_args, **_kwargs):
        return PipelineMockWS()

    loaded = load_kronos_once(isolated_settings)
    service = KronosForecastService(loaded, settings=isolated_settings)
    clf = DirectionClassifier(0.0)
    tracker = EvaluationTracker(symbol="R_100", interval_seconds=60, settings=isolated_settings, classifier=clf)
    client = DerivWebSocketClient(settings=isolated_settings, ws_connect_fn=fake_connect)
    live_feed = DerivLiveFeed(
        client,
        settings=isolated_settings,
        symbol="R_100",
        interval_seconds=60,
        historical_count=32,
    )

    forecasts_done = []
    try:
        buf = await live_feed.initialize()
        assert len(buf) == 32

        async def on_closed_candle(_candle, buffer_now):
            df_now = buffer_now.to_dataframe()
            tracker.evaluate_against_candles(df_now)
            res = await service.predict_async(
                df_now,
                symbol="R_100",
                interval_seconds=60,
                context_length=32,
                prediction_length=1,
                sample_count=1,
                skip_if_busy=False,
            )
            assert res is not None
            sig = clf.classify(res.predicted_close, res.reference_close)
            tracker.record_prediction(res, sig)
            forecasts_done.append(res)
            if len(forecasts_done) >= 2:
                live_feed.stop()

        await asyncio.wait_for(live_feed.run(on_closed_candle=on_closed_candle), timeout=15.0)
        assert len(forecasts_done) == 2
        summary = tracker.summary()
        assert summary["evaluated_directional"] >= 1
    finally:
        live_feed.stop()
        service.close()
        await client.close()
        assert client.connection_state == "DISCONNECTED"


def test_cli_arg_parsing_defaults():
    args = parse_args([])
    assert args.command == "live"
    bt = parse_args(["backtest", "--symbol", "R_100", "--interval", "60", "--step", "10"])
    assert bt.command == "backtest"
    assert bt.symbol == "R_100"
    assert bt.interval == 60
    assert bt.step == 10


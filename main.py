"""BinaryBot Multi-Model AI Forecasting & Deriv Demo Trading System — Main CLI & Dashboard."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from rich.console import Console
from rich.live import Live

from config.execution_config import EngineExecutionPolicy, GlobalExecutionPolicy
from config.settings import Settings, get_settings
from src.dashboard.terminal_ui import MultiModelDashboardState, render_multi_model_dashboard
from src.deriv.client import DerivWebSocketClient
from src.deriv.historical import DerivHistoricalFetcher
from src.deriv.live_feed import DerivLiveFeed
from src.engines.chronos_engine import ChronosEngine
from src.engines.combined_engine import CombinedEngine
from src.engines.kronos_engine import KronosEngine
from src.evaluation.backtest import MultiModelWalkForwardBacktester
from src.evaluation.comparison import build_engine_comparison
from src.execution.deriv_demo import DerivDemoExecutor
from src.execution.manager import ExecutionManager
from src.forecasting.manager import ForecastManager
from src.forecasting.registry import PredictorRegistry
from src.market_data.candle_builder import Candle
from src.market_data.dispatcher import MarketDataDispatcher, MarketSnapshot
from src.market_data.rolling_buffer import RollingCandleBuffer
from src.storage.migration import migrate_legacy_kronos_data, reset_saved_data
from src.utils.logger import configure_logging, get_logger

logger = get_logger("main")


def _apply_mode_policy(
    base_policy: GlobalExecutionPolicy,
    mode: str,
    *,
    forecast_only: bool = False,
    stake_override: Optional[float] = None,
    duration_override: Optional[int] = None,
) -> GlobalExecutionPolicy:
    mode_norm = (mode or "all").strip().lower()
    updated_engines: Dict[str, EngineExecutionPolicy] = {}

    for eng_id, ep in base_policy.engines.items():
        enabled = ep.enabled
        demo_exec = ep.demo_execution_enabled and not forecast_only
        if mode_norm == "kronos":
            enabled = eng_id == "KRONOS"
            demo_exec = demo_exec and eng_id == "KRONOS"
        elif mode_norm == "chronos":
            enabled = eng_id == "CHRONOS"
            demo_exec = demo_exec and eng_id == "CHRONOS"
        elif mode_norm == "combined":
            # Both predictors remain enabled for forecasting/stats; only COMBINED executes demo orders
            enabled = True
            demo_exec = demo_exec and eng_id == "COMBINED"

        updated_engines[eng_id] = EngineExecutionPolicy(
            engine_id=eng_id,
            enabled=enabled,
            demo_execution_enabled=demo_exec,
            stake=float(stake_override if stake_override is not None else ep.stake),
            duration_seconds=int(duration_override if duration_override is not None else ep.duration_seconds),
            research_budget=ep.research_budget,
        )

    return GlobalExecutionPolicy(
        account_type=base_policy.account_type,
        real_trading_enabled=base_policy.real_trading_enabled,
        max_open_trades_per_engine=base_policy.max_open_trades_per_engine,
        max_total_open_trades=base_policy.max_total_open_trades,
        max_total_demo_exposure=base_policy.max_total_demo_exposure,
        max_daily_trades_per_engine=base_policy.max_daily_trades_per_engine,
        max_daily_loss_per_engine=base_policy.max_daily_loss_per_engine,
        max_consecutive_losses=base_policy.max_consecutive_losses,
        min_payout_rate=base_policy.min_payout_rate,
        min_predicted_move_pct=base_policy.min_predicted_move_pct,
        allow_expired_forecasts=base_policy.allow_expired_forecasts,
        engines=updated_engines,
    )


def _sync_state_from_engines(
    state: MultiModelDashboardState,
    exec_mgr: ExecutionManager,
    kronos_engine: KronosEngine,
    chronos_engine: ChronosEngine,
    combined_engine: CombinedEngine,
) -> None:
    acct_sum = exec_mgr.shared_account_summary()
    state.account_verified = bool(acct_sum["verified"])
    state.account_id = acct_sum["account_id"]
    state.account_currency = str(acct_sum["currency"] or "USD")
    state.shared_balance = acct_sum["balance"]
    state.total_open_exposure = float(acct_sum["aggregate_open_exposure"])
    if state.account_verified:
        any_demo = any(
            ep.demo_execution_enabled and ep.enabled for ep in exec_mgr.policy.engines.values()
        )
        state.account_mode = "DEMO EXECUTION (VERIFIED)" if any_demo else "DEMO FORECASTING ONLY"
    else:
        state.account_mode = "DEMO UNVERIFIED (PURCHASES BLOCKED)"

    state.pred_summaries = {
        "KRONOS": kronos_engine.pred_eval.summary(),
        "CHRONOS": chronos_engine.pred_eval.summary(),
        "COMBINED": combined_engine.pred_eval.summary(),
    }
    state.trade_summaries = {
        "KRONOS": kronos_engine.trade_eval.summary(),
        "CHRONOS": chronos_engine.trade_eval.summary(),
        "COMBINED": combined_engine.trade_eval.summary(),
    }
    state.comparison = build_engine_comparison(
        {
            "KRONOS": kronos_engine.pred_eval,
            "CHRONOS": chronos_engine.pred_eval,
            "COMBINED": combined_engine.pred_eval,
        },
        {
            "KRONOS": kronos_engine.trade_eval,
            "CHRONOS": chronos_engine.trade_eval,
            "COMBINED": combined_engine.trade_eval,
        },
    )


async def run_live(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.assert_research_only()
    migrate_legacy_kronos_data(settings)

    mode = str(getattr(args, "mode", "all") or "all").lower()
    forecast_only = bool(getattr(args, "forecast_only", False))
    force_demo = True if getattr(args, "demo_trade", False) else (False if forecast_only else None)
    base_policy = settings.execution_policy(force_demo_trade=force_demo)
    policy = _apply_mode_policy(
        base_policy,
        mode,
        forecast_only=forecast_only,
        stake_override=getattr(args, "stake", None),
        duration_override=getattr(args, "duration", None),
    )

    symbol_arg = args.symbol or settings.deriv_symbol
    interval_sec = int(args.interval or settings.candle_interval_seconds)
    hist_count = int(args.candles or max(settings.effective_kronos_context, settings.chronos_context_length))
    pred_len = int(args.pred_len or settings.prediction_length)
    use_tui = not args.no_dashboard and sys.stdout.isatty()

    configure_logging(settings.log_level, settings.logs_dir, console=not use_tui)

    # Determine which underlying predictors are needed
    if mode == "kronos":
        model_keys = ["kronos"]
    elif mode == "chronos":
        model_keys = ["chronos"]
    else:
        model_keys = settings.enabled_model_list

    registry = PredictorRegistry()
    predictors = registry.create_enabled(model_keys, settings)
    forecast_mgr = ForecastManager(settings=settings, predictors=predictors, registry=registry)
    client = DerivWebSocketClient(settings=settings)
    exec_mgr = ExecutionManager(settings=settings, policy=policy, public_client=client)
    live_feed = DerivLiveFeed(
        client,
        settings=settings,
        symbol=symbol_arg,
        interval_seconds=interval_sec,
        historical_count=hist_count,
    )

    state = MultiModelDashboardState(settings=settings, interval_seconds=interval_sec)
    state.last_note = "Loading models (Kronos & Chronos)..."

    console = Console()
    live_ctx: Optional[Live] = None
    last_ui_refresh_mono = 0.0

    def _refresh_ui(*, force: bool = False) -> None:
        nonlocal last_ui_refresh_mono
        if live_ctx is None:
            return
        now_m = time.monotonic()
        if not force and (now_m - last_ui_refresh_mono) < 0.5:
            return
        last_ui_refresh_mono = now_m
        live_ctx.update(render_multi_model_dashboard(state), refresh=True)

    try:
        if use_tui:
            console.print("[cyan]Loading AI models (Kronos & Chronos)...[/cyan]")
        state.model_health = forecast_mgr.load_all()

        if use_tui:
            live_ctx = Live(
                render_multi_model_dashboard(state),
                console=console,
                auto_refresh=False,
                screen=True,
                vertical_overflow="crop",
            )
            live_ctx.start(refresh=True)
            last_ui_refresh_mono = time.monotonic()

        state.last_note = "Verifying Deriv demo account & reconciling open contracts..."
        _refresh_ui(force=True)
        await exec_mgr.startup_initialize(verify_account=True)

        state.last_note = "Connecting to Deriv public WS & fetching historical candles..."
        _refresh_ui(force=True)
        buffer = await live_feed.initialize()
        state.connection = client.connection_state
        state.symbol = live_feed.symbol
        state.historical_candles = len(buffer)
        state.latest_price = buffer.latest_close()
        latest_ts = buffer.latest_timestamp()
        state.latest_tick_ts = latest_ts.to_pydatetime() if latest_ts is not None else None

        kronos_engine = KronosEngine(
            symbol=live_feed.symbol,
            interval_seconds=interval_sec,
            settings=settings,
            policy=policy.engines["KRONOS"],
            execution_manager=exec_mgr,
        )
        chronos_engine = ChronosEngine(
            symbol=live_feed.symbol,
            interval_seconds=interval_sec,
            settings=settings,
            policy=policy.engines["CHRONOS"],
            execution_manager=exec_mgr,
        )
        combined_engine = CombinedEngine(
            decision_mode=settings.combined_decision_mode,
            symbol=live_feed.symbol,
            interval_seconds=interval_sec,
            settings=settings,
            policy=policy.engines["COMBINED"],
            execution_manager=exec_mgr,
        )

        # Evaluate any pending predictions against freshly loaded history
        hist_df = buffer.to_dataframe()
        kronos_engine.evaluate_closed_candles(hist_df)
        chronos_engine.evaluate_closed_candles(hist_df)
        combined_engine.evaluate_closed_candles(hist_df)

        dispatcher = MarketDataDispatcher()

        async def _evaluate_and_trade_snapshot(snap: MarketSnapshot, *, execute_trades: bool) -> None:
            forecasts = await forecast_mgr.predict_all(snap, skip_if_busy=True)
            k_fc = forecasts.get("kronos")
            c_fc = forecasts.get("chronos")

            if k_fc is not None:
                state.kronos_forecast = k_fc
                if execute_trades:
                    await kronos_engine.process_forecast(k_fc)
                else:
                    kronos_engine.last_forecast = k_fc
                    kronos_engine.pred_eval.record_forecast(k_fc)

            if c_fc is not None:
                state.chronos_forecast = c_fc
                if execute_trades:
                    await chronos_engine.process_forecast(c_fc)
                else:
                    chronos_engine.last_forecast = c_fc
                    chronos_engine.pred_eval.record_forecast(c_fc)

            if policy.engines["COMBINED"].enabled:
                if execute_trades:
                    dec, _ = await combined_engine.process_pair(k_fc, c_fc)
                else:
                    dec = combined_engine.decision_engine.decide(k_fc, c_fc)
                    combined_engine.last_decision = dec
                    combined_engine.pred_eval.record_combined_decision(dec)
                state.combined_decision = dec

            _sync_state_from_engines(state, exec_mgr, kronos_engine, chronos_engine, combined_engine)
            if not use_tui:
                logger.info(
                    "Opp=%s | K=%s | C=%s | Comb=%s (%s)",
                    snap.opportunity_id,
                    k_fc.predicted_direction if k_fc else "--",
                    c_fc.predicted_direction if c_fc else "--",
                    state.combined_decision.decision if state.combined_decision else "--",
                    state.combined_decision.reason if state.combined_decision else "",
                )

        # Wait until the currently running live candle closes before generating predictions
        state.last_note = "Waiting for candle close..."
        _sync_state_from_engines(state, exec_mgr, kronos_engine, chronos_engine, combined_engine)
        _refresh_ui(force=True)

        closed_candles_seen = 0
        last_settle_check = datetime.now(timezone.utc)

        async def _handle_snapshot(snap: MarketSnapshot) -> None:
            await exec_mgr.settle_due_contracts()
            await _evaluate_and_trade_snapshot(snap, execute_trades=True)

        dispatcher.subscribe(_handle_snapshot)

        async def _on_closed_candle(candle: Candle, buf: RollingCandleBuffer) -> None:
            nonlocal closed_candles_seen
            closed_candles_seen += 1
            state.connection = client.connection_state
            state.historical_candles = len(buf)
            df_now = buf.to_dataframe()

            kronos_engine.evaluate_closed_candles(df_now)
            chronos_engine.evaluate_closed_candles(df_now)
            combined_engine.evaluate_closed_candles(df_now)

            state.last_note = f"Candle closed {candle.timestamp.strftime('%H:%M:%S UTC')}; running models..."
            _refresh_ui(force=True)

            snap = MarketSnapshot.from_candles_df(
                df_now,
                symbol=live_feed.symbol,
                interval_seconds=interval_sec,
                prediction_length=pred_len,
            )
            await dispatcher.dispatch(snap)
            state.last_note = f"Updated at {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
            _refresh_ui(force=True)

            if args.max_candles and closed_candles_seen >= args.max_candles:
                live_feed.stop()

        async def _on_tick(ts: datetime, price: float, _inc: Optional[Candle]) -> None:
            nonlocal last_settle_check
            state.connection = client.connection_state
            state.ticks_received += 1
            state.latest_price = price
            state.latest_tick_ts = ts

            now_utc = datetime.now(timezone.utc)
            settled_any = False
            if (now_utc - last_settle_check).total_seconds() >= 10.0:
                last_settle_check = now_utc
                if exec_mgr.aggregate_open_count() > 0:
                    settled = await exec_mgr.settle_due_contracts()
                    if settled:
                        settled_any = True
                        _sync_state_from_engines(state, exec_mgr, kronos_engine, chronos_engine, combined_engine)

            if live_ctx:
                _refresh_ui(force=settled_any)

        loop = asyncio.get_running_loop()

        def _signal_handler() -> None:
            state.last_note = "Shutting down gracefully..."
            live_feed.stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, _signal_handler)

        feed_task = asyncio.create_task(
            live_feed.run(
                on_closed_candle=_on_closed_candle,
                on_tick=_on_tick,
                max_ticks=args.max_ticks,
            )
        )
        if args.duration_seconds and args.duration_seconds > 0:
            async def _auto_stop() -> None:
                await asyncio.sleep(args.duration_seconds)
                live_feed.stop()

            asyncio.create_task(_auto_stop())

        await feed_task
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        live_feed.stop()
        if live_ctx is not None:
            live_ctx.stop()
            console.print(render_multi_model_dashboard(state))
        forecast_mgr.close()
        await client.close()


async def run_backtest(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.assert_research_only()
    configure_logging(settings.log_level, settings.logs_dir, console=True)

    symbol_arg = args.symbol or settings.deriv_symbol
    interval_sec = int(args.interval or settings.candle_interval_seconds)
    total_bars = int(args.total_candles or max(settings.historical_candle_count + 40, 500))
    ctx = int(args.context or settings.historical_candle_count)
    pred_len = int(args.pred_len or settings.prediction_length)
    step = int(args.step or 5)

    mode = str(getattr(args, "mode", "all") or "all").lower()
    model_keys = ["kronos"] if mode == "kronos" else (["chronos"] if mode == "chronos" else settings.enabled_model_list)
    registry = PredictorRegistry()
    predictors = registry.create_enabled(model_keys, settings)

    try:
        if args.csv_path:
            df = pd.read_csv(args.csv_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            resolved_sym = symbol_arg or Path(args.csv_path).stem
        else:
            async with DerivWebSocketClient(settings=settings) as client:
                info = await client.resolve_symbol(symbol_arg)
                resolved_sym = info.symbol
                fetcher = DerivHistoricalFetcher(client)
                df, report = await fetcher.fetch_candles(
                    resolved_sym,
                    interval_seconds=interval_sec,
                    count=total_bars,
                    drop_incomplete_last=True,
                    is_24_7=info.is_24_7,
                )
                logger.info("Fetched %d candles for %s (missing=%d)", len(df), resolved_sym, report.missing_intervals)

        bt = MultiModelWalkForwardBacktester(predictors, settings=settings)
        report_data = bt.run(
            df,
            symbol=resolved_sym,
            interval_seconds=interval_sec,
            context_length=ctx,
            prediction_length=pred_len,
            step=step,
            payout_rate=args.payout,
        )
        print(json.dumps(report_data, indent=2))
        return 0
    finally:
        for p in predictors.values():
            p.unload_model()


async def run_check(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.assert_research_only()
    configure_logging(settings.log_level, settings.logs_dir, console=True)

    registry = PredictorRegistry()
    predictors = registry.create_enabled(settings.enabled_model_list, settings)
    mgr = ForecastManager(settings=settings, predictors=predictors, registry=registry)
    summary: Dict[str, Any] = {"config": settings.safe_summary()}
    try:
        summary["models"] = mgr.load_all()
        sample_csv = settings.kronos_repo_dir / "tests" / "data" / "regression_input.csv"
        if sample_csv.exists():
            sdf = pd.read_csv(sample_csv)
            sdf["timestamp"] = pd.to_datetime(sdf["timestamps"], utc=True)
            snap = MarketSnapshot.from_candles_df(
                sdf.iloc[:400][["timestamp", "open", "high", "low", "close"]],
                symbol="SAMPLE_REG",
                interval_seconds=300,
                prediction_length=1,
            )
            sample_res = await mgr.predict_all(snap, allow_expired=True)
            summary["official_sample_check"] = {
                k: {
                    "status": v.status.value,
                    "predicted_price": v.predicted_price,
                    "actual_close": float(sdf.iloc[400]["close"]),
                    "direction": v.predicted_direction,
                    "latency_ms": v.inference_latency_ms,
                    "uncertainty": v.uncertainty,
                }
                for k, v in sample_res.items()
            }

        async with DerivWebSocketClient(settings=settings) as client:
            info = await client.resolve_symbol(args.symbol or settings.deriv_symbol)
            fetcher = DerivHistoricalFetcher(client)
            df, val_report = await fetcher.fetch_candles(
                info.symbol,
                interval_seconds=settings.candle_interval_seconds,
                count=settings.historical_candle_count,
                drop_incomplete_last=True,
                is_24_7=info.is_24_7,
            )
            live_snap = MarketSnapshot.from_candles_df(
                df,
                symbol=info.symbol,
                interval_seconds=settings.candle_interval_seconds,
                prediction_length=settings.prediction_length,
            )
            live_res = await mgr.predict_all(live_snap)
            summary["deriv_live_check"] = {
                "symbol": info.symbol,
                "display_name": info.display_name,
                "candles_fetched": len(df),
                "missing_intervals": val_report.missing_intervals,
                "forecasts": {
                    k: {
                        "status": v.status.value,
                        "reference_price": v.reference_price,
                        "predicted_price": v.predicted_price,
                        "direction": v.predicted_direction,
                        "latency_ms": v.inference_latency_ms,
                    }
                    for k, v in live_res.items()
                },
            }

            exec_mgr = ExecutionManager(settings=settings, public_client=client)
            await exec_mgr.startup_initialize(verify_account=True)
            summary["deriv_demo_account"] = exec_mgr.shared_account_summary()

        print(json.dumps(summary, indent=2, default=str))
        return 0
    finally:
        mgr.close()


async def run_symbols(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging("WARNING", settings.logs_dir, console=True)
    async with DerivWebSocketClient(settings=settings) as client:
        markets = tuple(args.markets) if args.markets else ("forex", "synthetic_index")
        syms = await client.discover_symbols(markets=markets, open_only=args.open_only)
        for s in syms:
            status = "OPEN" if s.is_available else "CLOSED"
            print(f"{s.symbol:14s} | {s.market:16s} | {status:6s} | pip={s.pip_size:<8g} | {s.display_name}")
    return 0


async def run_demo_check(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.assert_demo_only()
    configure_logging(settings.log_level, settings.logs_dir, console=True)

    symbol = args.symbol or settings.deriv_symbol or "R_100"
    stake = float(args.stake or settings.demo_stake)
    duration = int(args.duration or settings.effective_duration_seconds)

    async with DerivWebSocketClient(settings=settings) as client:
        info = await client.resolve_symbol(symbol)
        executor = DerivDemoExecutor(settings=settings, public_client=client)
        acct = await executor.get_demo_balance()
        bounds = await executor.get_intraday_duration_bounds(info.symbol)
        proposal = await executor.request_proposal(
            symbol=info.symbol,
            direction=args.direction,
            stake=stake,
            duration_seconds=duration,
        )
        print(
            json.dumps(
                {
                    "demo_account": {
                        "account_id": acct.account_id,
                        "account_type": acct.account_type,
                        "currency": acct.currency,
                        "balance": acct.balance,
                    },
                    "symbol": info.symbol,
                    "intraday_duration_bounds_seconds": bounds,
                    "dry_run_proposal": proposal,
                },
                indent=2,
            )
        )
    return 0


async def run_demo_trade(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.assert_demo_only()
    configure_logging(settings.log_level, settings.logs_dir, console=True)

    symbol_arg = args.symbol or settings.deriv_symbol or "R_100"
    stake = float(args.stake or settings.demo_stake)
    interval_sec = int(args.interval or settings.candle_interval_seconds)
    duration = int(args.duration or settings.effective_duration_seconds or interval_sec)

    async with DerivWebSocketClient(settings=settings) as client:
        info = await client.resolve_symbol(symbol_arg)
        executor = DerivDemoExecutor(settings=settings, public_client=client, engine_id="KRONOS")

        pred_close: Optional[float] = None
        ref_close: Optional[float] = None
        pred_ts_iso: Optional[str] = None
        pct_change = 0.0
        direction = args.direction

        if args.auto or not direction:
            registry = PredictorRegistry()
            predictor = registry.create("kronos", settings)
            predictor.load_model()
            try:
                fetcher = DerivHistoricalFetcher(client)
                df, _ = await fetcher.fetch_candles(
                    info.symbol,
                    interval_seconds=interval_sec,
                    count=settings.effective_kronos_context,
                    drop_incomplete_last=True,
                    is_24_7=info.is_24_7,
                )
                snap = MarketSnapshot.from_candles_df(df, symbol=info.symbol, interval_seconds=interval_sec, prediction_length=1)
                mgr = ForecastManager(settings=settings, predictors={"kronos": predictor}, registry=registry)
                res = (await mgr.predict_all(snap, skip_if_busy=False))["kronos"]
                mgr.close()
                direction = str(res.predicted_direction or "NEUTRAL")
                pred_close = res.predicted_price
                ref_close = res.reference_price
                pred_ts_iso = res.target_candle_open_ts.isoformat()
                pct_change = float(res.predicted_pct_change or 0.0)
            finally:
                predictor.unload_model()

        result = await executor.place_demo_trade(
            symbol=info.symbol,
            direction=direction,
            stake=stake,
            duration_seconds=duration,
            predicted_pct_change=pct_change,
            client_order_key=f"manual:{info.symbol}:{datetime.now(timezone.utc).isoformat()}",
            prediction_timestamp=pred_ts_iso,
            reference_close=ref_close,
            predicted_close=pred_close,
        )

        if result.get("accepted") and args.wait_settle:
            wait_s = duration + 3
            logger.info("Waiting %ds for demo contract #%s to expire and settle...", wait_s, result["contract_id"])
            await asyncio.sleep(wait_s)
            settled = await executor.settle_open_trades(force_check_all=True)
            if settled:
                result["settled"] = settled[-1]

        print(json.dumps(result, indent=2, default=str))
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BinaryBot Multi-Model AI Forecasting & Deriv Demo System")
    sub = parser.add_subparsers(dest="command")

    live_p = sub.add_parser("live", help="Run live multi-model Deriv feed, engines, and terminal dashboard")
    live_p.add_argument("--symbol", default=None, help="Deriv symbol (e.g. R_100, frxEURUSD) or alias (EUR/USD)")
    live_p.add_argument("--interval", type=int, default=None, help="Candle interval in seconds (30, 60, 300)")
    live_p.add_argument("--candles", type=int, default=None, help="Historical candle count (default 400)")
    live_p.add_argument("--pred-len", type=int, default=None, help="Prediction length in candles")
    live_p.add_argument("--mode", default="all", choices=["all", "kronos", "chronos", "combined"], help="Engine execution mode")
    live_p.add_argument("--forecast-only", "--no-trade", dest="forecast_only", action="store_true", help="Forecast and evaluate without placing demo trades")
    live_p.add_argument("--demo-trade", action="store_true", help="Enable demo contract execution")
    live_p.add_argument("--stake", type=float, default=None, help="Override demo stake (USD)")
    live_p.add_argument("--duration", type=int, default=None, help="Override demo contract duration in seconds")
    live_p.add_argument("--max-ticks", type=int, default=None, help="Stop after N live ticks")
    live_p.add_argument("--max-candles", type=int, default=None, help="Stop after N closed candles")
    live_p.add_argument("--duration-seconds", type=int, default=None, help="Stop after N seconds")
    live_p.add_argument("--no-dashboard", action="store_true", help="Disable Rich TUI and log plain lines")

    bt_p = sub.add_parser("backtest", help="Run strict walk-forward multi-model historical evaluation")
    bt_p.add_argument("--symbol", default=None, help="Deriv symbol or alias")
    bt_p.add_argument("--interval", type=int, default=None, help="Candle interval in seconds")
    bt_p.add_argument("--total-candles", type=int, default=None, help="Total historical candles to fetch")
    bt_p.add_argument("--context", type=int, default=None, help="Lookback context length")
    bt_p.add_argument("--pred-len", type=int, default=None, help="Prediction horizon steps")
    bt_p.add_argument("--mode", default="all", choices=["all", "kronos", "chronos"], help="Models to evaluate")
    bt_p.add_argument("--step", type=int, default=5, help="Walk-forward stride in bars")
    bt_p.add_argument("--payout", type=float, default=None, help="Simulated binary payout rate")
    bt_p.add_argument("--csv-path", default=None, help="Optional local CSV instead of live Deriv fetch")

    chk_p = sub.add_parser("check", help="Validate config, Kronos & Chronos models, and Deriv demo account")
    chk_p.add_argument("--symbol", default=None, help="Optional Deriv symbol to probe")

    sym_p = sub.add_parser("symbols", help="List dynamically discovered Deriv symbols")
    sym_p.add_argument("--markets", nargs="+", default=None, help="Markets to list")
    sym_p.add_argument("--open-only", action="store_true", help="Show only open symbols")

    dchk_p = sub.add_parser("demo-check", help="Check Deriv demo account balance and dry-run proposal")
    dchk_p.add_argument("--symbol", default=None, help="Deriv symbol")
    dchk_p.add_argument("--direction", default="CALL", choices=["CALL", "PUT", "UP", "DOWN"])
    dchk_p.add_argument("--stake", type=float, default=None)
    dchk_p.add_argument("--duration", type=int, default=None)

    dtrade_p = sub.add_parser("demo-trade", help="Place a single risk-checked DEMO trade on Deriv")
    dtrade_p.add_argument("--symbol", default=None)
    dtrade_p.add_argument("--direction", default=None, choices=["CALL", "PUT", "UP", "DOWN"])
    dtrade_p.add_argument("--auto", action="store_true")
    dtrade_p.add_argument("--interval", type=int, default=None)
    dtrade_p.add_argument("--stake", type=float, default=None)
    dtrade_p.add_argument("--duration", type=int, default=None)
    dtrade_p.add_argument("--wait-settle", action="store_true")

    sub.add_parser("migrate-data", help="Migrate legacy single-model Kronos data into multi-engine ledgers")
    rst_p = sub.add_parser("reset-data", help="Clear saved predictions, trades, evaluations, and historical CSVs for a fresh start")
    rst_p.add_argument("--keep-historical", action="store_true", help="Keep cached historical/live candle CSVs")
    rst_p.add_argument("--include-logs", action="store_true", help="Also remove files in logs/")

    args = parser.parse_args(argv)
    if args.command is None:
        ns = live_p.parse_args([])
        ns.command = "live"
        return ns
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cmd = getattr(args, "command", "live") or "live"
    try:
        if cmd == "live":
            return asyncio.run(run_live(args))
        if cmd == "backtest":
            return asyncio.run(run_backtest(args))
        if cmd == "check":
            return asyncio.run(run_check(args))
        if cmd == "symbols":
            return asyncio.run(run_symbols(args))
        if cmd == "demo-check":
            return asyncio.run(run_demo_check(args))
        if cmd == "demo-trade":
            return asyncio.run(run_demo_trade(args))
        if cmd == "migrate-data":
            res = migrate_legacy_kronos_data(get_settings())
            print(json.dumps(res, indent=2))
            return 0
        if cmd == "reset-data":
            res = reset_saved_data(
                get_settings(),
                include_historical=not bool(getattr(args, "keep_historical", False)),
                include_logs=bool(getattr(args, "include_logs", False)),
            )
            print(json.dumps(res, indent=2))
            return 0
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

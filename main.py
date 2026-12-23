"""Kronos AI Binary Trading Research System — Main CLI & Live Terminal Dashboard."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from config.settings import Settings, get_settings
from src.deriv.client import DerivWebSocketClient
from src.deriv.historical import DerivHistoricalFetcher
from src.deriv.live_feed import DerivLiveFeed
from src.evaluation.backtest import WalkForwardBacktester
from src.evaluation.metrics import EvaluationTracker
from src.execution.deriv_demo import DerivDemoExecutor
from src.forecasting.direction import DirectionClassifier, DirectionSignal
from src.forecasting.kronos_loader import load_kronos_once
from src.forecasting.predictor import ForecastResult, KronosForecastService
from src.market_data.candle_builder import Candle
from src.market_data.rolling_buffer import RollingCandleBuffer
from src.utils.logger import configure_logging, get_logger, redact_sensitive

logger = get_logger("main")


def _format_timeframe(seconds: int) -> str:
    if seconds % 60 == 0:
        mins = seconds // 60
        return f"{mins} minute" if mins == 1 else f"{mins} minutes"
    return f"{seconds} seconds"


class DashboardState:
    def __init__(self, settings: Settings):
        self.connection: str = "CONNECTING"
        self.mode: str = "MARKET DATA / PAPER EVALUATION"
        self.model: str = settings.model_short_name
        self.device: str = settings.model_device.upper()
        self.model_load_s: Optional[float] = None
        self.symbol: str = settings.deriv_symbol or "(discovering)"
        self.interval_seconds: int = settings.candle_interval_seconds
        self.historical_candles: int = 0
        self.latest_price: Optional[float] = None
        self.latest_tick_ts: Optional[datetime] = None
        self.last_forecast: Optional[ForecastResult] = None
        self.last_direction: Optional[DirectionSignal] = None
        self.eval_summary: Dict[str, Any] = {
            "evaluated_directional": 0,
            "correct_predictions": 0,
            "incorrect_predictions": 0,
            "directional_accuracy_pct": 0.0,
        }
        self.ticks_received: int = 0
        self.last_note: str = "Starting..."
        self.demo_enabled: bool = False
        self.demo_stats: Dict[str, Any] = {}
        self.last_demo_trade: Optional[Dict[str, Any]] = None


def build_dashboard_renderable(state: DashboardState) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="left")
    table.add_column(justify="left")

    conn_color = "green" if state.connection == "CONNECTED" else ("yellow" if state.connection == "RECONNECTING" else "red")
    table.add_row("Connection:", f"[{conn_color}]{state.connection}[/{conn_color}]")
    table.add_row("Mode:", state.mode)
    load_suffix = f" (loaded in {state.model_load_s:.2f}s)" if state.model_load_s is not None else ""
    table.add_row("Model:", f"{state.model}{load_suffix}")
    table.add_row("Device:", state.device)
    table.add_row("Symbol:", state.symbol)
    table.add_row("Timeframe:", _format_timeframe(state.interval_seconds))
    table.add_row("Historical candles:", str(state.historical_candles))
    table.add_row("", "")

    price_str = f"{state.latest_price:.6f}" if state.latest_price is not None else "--"
    if state.latest_tick_ts is not None:
        price_str += f"  ({state.latest_tick_ts.strftime('%Y-%m-%d %H:%M:%S UTC')})"
    table.add_row("Latest market price:", price_str)

    if state.last_forecast is not None and state.last_direction is not None:
        pred_close_str = f"{state.last_forecast.predicted_close:.6f}"
        d = state.last_direction.direction
        d_color = "green" if d == "UP" else ("red" if d == "DOWN" else "yellow")
        dir_str = f"[{d_color}]{d}[/{d_color}] ({state.last_direction.pct_change * 100:+.4f}%)"
        lat_str = f"{state.last_forecast.inference_latency_ms:.1f} ms"
        target_ts = state.last_forecast.prediction_timestamp.strftime("%H:%M:%S UTC")
    else:
        pred_close_str = "--"
        dir_str = "--"
        lat_str = "-- ms"
        target_ts = "--"

    table.add_row("Predicted next close:", f"{pred_close_str}  (target {target_ts})")
    table.add_row("Predicted direction:", dir_str)
    table.add_row("Inference latency:", lat_str)
    table.add_row("", "")

    ev = state.eval_summary
    evaluated = int(ev.get("evaluated_directional", 0))
    correct = int(ev.get("correct_predictions", 0))
    incorrect = int(ev.get("incorrect_predictions", 0))
    acc_str = f"{float(ev.get('directional_accuracy_pct', 0.0)):.2f}%" if evaluated > 0 else "0.00% (no settled samples yet)"
    table.add_row("Evaluated predictions:", str(evaluated))
    table.add_row("Correct predictions:", str(correct))
    table.add_row("Incorrect predictions:", str(incorrect))
    table.add_row("Directional accuracy:", acc_str)
    if state.demo_enabled:
        ds = state.demo_stats or {}
        acct_id = ds.get("account_id") or "--"
        bal = ds.get("balance")
        cur = ds.get("currency") or "USD"
        bal_str = f"{cur} {bal:,.2f}" if isinstance(bal, (int, float)) else "--"
        table.add_row("", "")
        table.add_row("Demo account:", f"{acct_id} | Balance: {bal_str}")
        table.add_row(
            "Demo trades:",
            f"Total={ds.get('total_trades', 0)} | Open={ds.get('open_contracts', 0)} | "
            f"W/L={ds.get('wins', 0)}/{ds.get('losses', 0)} | PnL={float(ds.get('total_pnl', 0.0)):+.2f} {cur}",
        )
        if state.last_demo_trade:
            lt = state.last_demo_trade
            if lt.get("accepted"):
                table.add_row(
                    "Last demo order:",
                    f"{lt.get('contract_type')} #{lt.get('contract_id')} | stake={lt.get('buy_price')} | "
                    f"payout={lt.get('payout')} | status={lt.get('status')}",
                )
            else:
                table.add_row("Last demo order:", f"SKIPPED ({', '.join(lt.get('reasons') or [])})")
    table.add_row("", "")
    table.add_row("Live ticks / Status:", f"{state.ticks_received} ticks | {state.last_note}")

    return Panel(
        table,
        title="[bold white]KRONOS AI — DERIV MARKET FORECASTING[/bold white]",
        subtitle="[dim]Paper Evaluation Only (TRADING_ENABLED=false) • Ctrl+C to exit[/dim]",
        border_style="bright_blue",
    )


async def run_live(args: argparse.Namespace) -> int:
    settings = get_settings()
    demo_mode = bool(getattr(args, "demo_trade", False) or settings.demo_trading_enabled)
    if demo_mode:
        settings.assert_demo_only()
    else:
        settings.assert_research_only()

    symbol_arg = args.symbol or settings.deriv_symbol
    interval_sec = int(args.interval or settings.candle_interval_seconds)
    hist_count = int(args.candles or settings.historical_candle_count)
    pred_len = int(args.pred_len or settings.prediction_length)
    sample_count = int(args.samples or settings.sample_count)
    demo_stake = float(getattr(args, "stake", None) or settings.demo_stake)
    demo_duration = int(getattr(args, "duration", None) or settings.demo_duration_seconds or interval_sec)
    use_tui = not args.no_dashboard and sys.stdout.isatty()

    configure_logging(settings.log_level, settings.logs_dir, console=not use_tui)
    state = DashboardState(settings)
    state.interval_seconds = interval_sec
    state.demo_enabled = demo_mode
    if demo_mode:
        state.mode = "DEMO ACCOUNT EXECUTION (NO REAL MONEY)"

    loaded = load_kronos_once(settings)
    state.model = loaded.model_short_name
    state.device = f"{loaded.device.upper()}" + (f" ({loaded.gpu_name})" if loaded.gpu_name else "")
    state.model_load_s = loaded.load_time_seconds

    forecast_service = KronosForecastService(loaded, settings=settings)
    classifier = DirectionClassifier(settings.direction_neutral_threshold_pct)
    client = DerivWebSocketClient(settings=settings)
    demo_executor: Optional[DerivDemoExecutor] = (
        DerivDemoExecutor(settings=settings, public_client=client) if demo_mode else None
    )
    live_feed = DerivLiveFeed(
        client,
        settings=settings,
        symbol=symbol_arg,
        interval_seconds=interval_sec,
        historical_count=hist_count,
    )

    stop_requested = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _signal_handler() -> None:
        state.last_note = "Shutting down gracefully..."
        stop_requested.set()
        live_feed.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _signal_handler)

    console = Console()
    live_ctx: Optional[Live] = None
    if use_tui:
        live_ctx = Live(build_dashboard_renderable(state), console=console, refresh_per_second=4)
        live_ctx.start()

    try:
        state.last_note = "Connecting to Deriv & loading historical candles..."
        if live_ctx:
            live_ctx.update(build_dashboard_renderable(state))

        buffer = await live_feed.initialize()
        state.connection = client.connection_state
        state.symbol = live_feed.symbol
        state.historical_candles = len(buffer)
        state.latest_price = buffer.latest_close()
        latest_ts = buffer.latest_timestamp()
        state.latest_tick_ts = latest_ts.to_pydatetime() if latest_ts is not None else None

        tracker = EvaluationTracker(
            symbol=live_feed.symbol,
            interval_seconds=interval_sec,
            settings=settings,
            classifier=classifier,
        )
        tracker.evaluate_against_candles(buffer.to_dataframe())
        state.eval_summary = tracker.summary()

        if demo_executor is not None:
            acct = await demo_executor.get_demo_balance()
            await demo_executor.validate_duration_for_symbol(live_feed.symbol, demo_duration)
            state.demo_stats = demo_executor.get_stats()
            if not use_tui:
                logger.info(
                    "Demo execution active on account %s (balance=%.2f %s, stake=%.2f, duration=%ds)",
                    acct.account_id,
                    acct.balance,
                    acct.currency,
                    demo_stake,
                    demo_duration,
                )

        # Generate initial baseline forecast from historical completed candles
        if len(buffer) >= 8:
            state.last_note = "Running initial Kronos forecast..."
            if live_ctx:
                live_ctx.update(build_dashboard_renderable(state))
            init_forecast = await forecast_service.predict_async(
                buffer.to_dataframe(),
                symbol=live_feed.symbol,
                interval_seconds=interval_sec,
                context_length=hist_count,
                prediction_length=pred_len,
                sample_count=sample_count,
                skip_if_busy=False,
            )
            if init_forecast is not None:
                init_dir = classifier.classify(init_forecast.predicted_close, init_forecast.reference_close)
                tracker.record_prediction(init_forecast, init_dir)
                state.last_forecast = init_forecast
                state.last_direction = init_dir
                state.eval_summary = tracker.summary()
                state.last_note = "Streaming live ticks..."
                if not use_tui:
                    logger.info(
                        "Initial forecast %s: ref=%.6f pred_close=%.6f dir=%s latency=%.1fms",
                        live_feed.symbol,
                        init_forecast.reference_close,
                        init_forecast.predicted_close,
                        init_dir.direction,
                        init_forecast.inference_latency_ms,
                    )

        closed_candles_seen = 0

        async def _on_closed_candle(candle: Candle, buf: RollingCandleBuffer) -> None:
            nonlocal closed_candles_seen
            closed_candles_seen += 1
            state.connection = client.connection_state
            state.historical_candles = len(buf)
            df_now = buf.to_dataframe()
            settled = tracker.evaluate_against_candles(df_now)
            state.eval_summary = tracker.summary()
            if settled and not use_tui:
                for item in settled:
                    logger.info(
                        "Evaluated prediction %s: pred=%s actual=%s correct=%s",
                        item["prediction_timestamp"],
                        item["predicted_direction"],
                        item["actual_direction"],
                        item["is_correct"],
                    )

            state.last_note = f"Candle closed {candle.timestamp.strftime('%H:%M:%S UTC')}; forecasting..."
            if live_ctx:
                live_ctx.update(build_dashboard_renderable(state))

            forecast = await forecast_service.predict_async(
                df_now,
                symbol=live_feed.symbol,
                interval_seconds=interval_sec,
                context_length=hist_count,
                prediction_length=pred_len,
                sample_count=sample_count,
                skip_if_busy=True,
            )
            if forecast is not None:
                sig = classifier.classify(forecast.predicted_close, forecast.reference_close)
                tracker.record_prediction(forecast, sig)
                state.last_forecast = forecast
                state.last_direction = sig
                state.eval_summary = tracker.summary()
                state.last_note = f"Forecast updated at {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
                if not use_tui:
                    logger.info(
                        "Closed %s %s close=%.6f -> pred_close=%.6f (%s) latency=%.1fms",
                        live_feed.symbol,
                        candle.timestamp.isoformat(),
                        candle.close,
                        forecast.predicted_close,
                        sig.direction,
                        forecast.inference_latency_ms,
                    )

                if demo_executor is not None:
                    await demo_executor.settle_open_trades()
                    order_res = await demo_executor.place_demo_trade(
                        symbol=live_feed.symbol,
                        direction=sig.direction,
                        stake=demo_stake,
                        duration_seconds=demo_duration,
                        predicted_pct_change=sig.pct_change,
                        client_order_key=f"{live_feed.symbol}:{interval_sec}:{forecast.prediction_timestamp.isoformat()}",
                        prediction_timestamp=forecast.prediction_timestamp.isoformat(),
                        reference_close=forecast.reference_close,
                        predicted_close=forecast.predicted_close,
                    )
                    state.last_demo_trade = order_res
                    state.demo_stats = demo_executor.get_stats()
                    if not use_tui:
                        logger.info("Demo trade result: %s", json.dumps(order_res, default=str))

            if args.max_candles and closed_candles_seen >= args.max_candles:
                live_feed.stop()

        async def _on_tick(ts: datetime, price: float, _inc: Optional[Candle]) -> None:
            state.connection = client.connection_state
            state.ticks_received += 1
            state.latest_price = price
            state.latest_tick_ts = ts
            if live_ctx:
                live_ctx.update(build_dashboard_renderable(state))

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
        forecast_service.close()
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
    sample_count = int(args.samples or settings.sample_count)
    step = int(args.step or 5)

    loaded = load_kronos_once(settings)
    forecast_service = KronosForecastService(loaded, settings=settings)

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

        backtester = WalkForwardBacktester(forecast_service, settings=settings)
        report_data = backtester.run(
            df,
            symbol=resolved_sym,
            interval_seconds=interval_sec,
            context_length=ctx,
            prediction_length=pred_len,
            sample_count=sample_count,
            step=step,
            payout_rate=args.payout,
        )
        print(json.dumps(report_data, indent=2))
        return 0
    finally:
        forecast_service.close()


async def run_check(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.assert_research_only()
    configure_logging(settings.log_level, settings.logs_dir, console=True)

    summary: Dict[str, Any] = {"config": settings.safe_summary()}
    loaded = load_kronos_once(settings)
    summary["model"] = {
        "model_repo": loaded.model_repo,
        "tokenizer_repo": loaded.tokenizer_repo,
        "device": loaded.device,
        "cuda_available": loaded.cuda_available,
        "gpu_name": loaded.gpu_name,
        "load_time_seconds": loaded.load_time_seconds,
    }

    # Official Kronos sample validation
    sample_csv = settings.kronos_repo_dir / "tests" / "data" / "regression_input.csv"
    service = KronosForecastService(loaded, settings=settings)
    try:
        if sample_csv.exists():
            sdf = pd.read_csv(sample_csv)
            sdf["timestamp"] = pd.to_datetime(sdf["timestamps"], utc=True)
            s_res = service.predict_sync(
                sdf.iloc[:400][["timestamp", "open", "high", "low", "close"]],
                symbol="SAMPLE_REG",
                interval_seconds=300,
                context_length=400,
                prediction_length=1,
                sample_count=1,
            )
            summary["official_sample_check"] = {
                "ok": True,
                "predicted_close": s_res.predicted_close,
                "actual_close": float(sdf.iloc[400]["close"]),
                "latency_ms": s_res.inference_latency_ms,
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
            d_res = service.predict_sync(
                df,
                symbol=info.symbol,
                interval_seconds=settings.candle_interval_seconds,
                context_length=settings.historical_candle_count,
                prediction_length=settings.prediction_length,
                sample_count=settings.sample_count,
            )
            summary["deriv_live_check"] = {
                "ok": not df.empty,
                "symbol": info.symbol,
                "display_name": info.display_name,
                "candles_fetched": len(df),
                "missing_intervals": val_report.missing_intervals,
                "reference_close": d_res.reference_close,
                "predicted_close": d_res.predicted_close,
                "latency_ms": d_res.inference_latency_ms,
            }
            if settings.effective_deriv_token and settings.deriv_app_id:
                try:
                    summary["deriv_demo_account"] = await client.check_demo_account_readonly()
                except Exception as exc:
                    summary["deriv_demo_account"] = {"ok": False, "error": redact_sensitive(str(exc))}

        print(json.dumps(summary, indent=2, default=str))
        return 0
    finally:
        service.close()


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
    duration = int(args.duration or settings.demo_duration_seconds or settings.candle_interval_seconds)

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
    duration = int(args.duration or settings.demo_duration_seconds or interval_sec)

    async with DerivWebSocketClient(settings=settings) as client:
        info = await client.resolve_symbol(symbol_arg)
        executor = DerivDemoExecutor(settings=settings, public_client=client)

        pred_close: Optional[float] = None
        ref_close: Optional[float] = None
        pred_ts_iso: Optional[str] = None
        pct_change = 0.0
        direction = args.direction

        if args.auto or not direction:
            loaded = load_kronos_once(settings)
            service = KronosForecastService(loaded, settings=settings)
            try:
                fetcher = DerivHistoricalFetcher(client)
                df, _ = await fetcher.fetch_candles(
                    info.symbol,
                    interval_seconds=interval_sec,
                    count=settings.historical_candle_count,
                    drop_incomplete_last=True,
                    is_24_7=info.is_24_7,
                )
                forecast = service.predict_sync(
                    df,
                    symbol=info.symbol,
                    interval_seconds=interval_sec,
                    context_length=settings.historical_candle_count,
                    prediction_length=1,
                    sample_count=settings.sample_count,
                )
                clf = DirectionClassifier(settings.direction_neutral_threshold_pct)
                sig = clf.classify(forecast.predicted_close, forecast.reference_close)
                direction = sig.direction
                pred_close = forecast.predicted_close
                ref_close = forecast.reference_close
                pred_ts_iso = forecast.prediction_timestamp.isoformat()
                pct_change = sig.pct_change
                logger.info(
                    "Kronos signal for %s: ref=%.6f pred_close=%.6f -> %s (%.5f%%)",
                    info.symbol,
                    ref_close,
                    pred_close,
                    direction,
                    pct_change * 100.0,
                )
            finally:
                service.close()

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
    parser = argparse.ArgumentParser(description="Kronos AI Binary Trading Research System")
    sub = parser.add_subparsers(dest="command")

    live_p = sub.add_parser("live", help="Run live Deriv tick feed, Kronos inference, and terminal dashboard")
    live_p.add_argument("--symbol", default=None, help="Deriv symbol (e.g. R_100, frxEURUSD) or alias (EUR/USD)")
    live_p.add_argument("--interval", type=int, default=None, help="Candle interval in seconds (30, 60, 300)")
    live_p.add_argument("--candles", type=int, default=None, help="Initial historical candle count (default 400)")
    live_p.add_argument("--pred-len", type=int, default=None, help="Prediction length in candles")
    live_p.add_argument("--samples", type=int, default=None, help="Kronos sample_count")
    live_p.add_argument("--max-ticks", type=int, default=None, help="Stop after N live ticks")
    live_p.add_argument("--max-candles", type=int, default=None, help="Stop after N closed candles")
    live_p.add_argument("--duration-seconds", type=int, default=None, help="Stop after N seconds")
    live_p.add_argument("--no-dashboard", action="store_true", help="Disable Rich TUI and log plain lines")
    live_p.add_argument("--demo-trade", action="store_true", help="Place risk-checked DEMO contracts on closed candles")
    live_p.add_argument("--stake", type=float, default=None, help="Demo contract stake (USD)")
    live_p.add_argument("--duration", type=int, default=None, help="Demo contract duration in seconds")

    bt_p = sub.add_parser("backtest", help="Run strict walk-forward historical evaluation")
    bt_p.add_argument("--symbol", default=None, help="Deriv symbol or alias")
    bt_p.add_argument("--interval", type=int, default=None, help="Candle interval in seconds")
    bt_p.add_argument("--total-candles", type=int, default=None, help="Total historical candles to fetch")
    bt_p.add_argument("--context", type=int, default=None, help="Kronos lookback context length")
    bt_p.add_argument("--pred-len", type=int, default=None, help="Prediction horizon steps")
    bt_p.add_argument("--samples", type=int, default=None, help="Kronos sample_count")
    bt_p.add_argument("--step", type=int, default=5, help="Walk-forward stride in bars")
    bt_p.add_argument("--payout", type=float, default=None, help="Simulated binary payout rate (e.g. 0.80)")
    bt_p.add_argument("--csv-path", default=None, help="Optional local CSV instead of live Deriv fetch")

    chk_p = sub.add_parser("check", help="Validate config, Kronos model, sample inference, and Deriv connectivity")
    chk_p.add_argument("--symbol", default=None, help="Optional Deriv symbol to probe")

    sym_p = sub.add_parser("symbols", help="List dynamically discovered Deriv symbols")
    sym_p.add_argument("--markets", nargs="+", default=None, help="Markets to list (e.g. forex synthetic_index)")
    sym_p.add_argument("--open-only", action="store_true", help="Show only currently open symbols")

    dchk_p = sub.add_parser("demo-check", help="Check Deriv demo account balance and dry-run proposal")
    dchk_p.add_argument("--symbol", default=None, help="Deriv symbol (e.g. R_100, frxEURUSD)")
    dchk_p.add_argument("--direction", default="CALL", choices=["CALL", "PUT", "UP", "DOWN"], help="Proposal direction")
    dchk_p.add_argument("--stake", type=float, default=None, help="Stake amount")
    dchk_p.add_argument("--duration", type=int, default=None, help="Duration in seconds (e.g. 60, 900)")

    dtrade_p = sub.add_parser("demo-trade", help="Place a single risk-checked DEMO trade on Deriv")
    dtrade_p.add_argument("--symbol", default=None, help="Deriv symbol (default R_100)")
    dtrade_p.add_argument("--direction", default=None, choices=["CALL", "PUT", "UP", "DOWN"], help="Manual direction (omit or pass --auto for Kronos)")
    dtrade_p.add_argument("--auto", action="store_true", help="Use live Kronos forecast direction")
    dtrade_p.add_argument("--interval", type=int, default=None, help="Candle interval for Kronos forecast")
    dtrade_p.add_argument("--stake", type=float, default=None, help="Demo stake amount (USD)")
    dtrade_p.add_argument("--duration", type=int, default=None, help="Contract duration in seconds")
    dtrade_p.add_argument("--wait-settle", action="store_true", help="Wait for contract expiry and fetch settled PnL")

    args = parser.parse_args(argv)
    if args.command is None:
        # Default to live mode with default arguments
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
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

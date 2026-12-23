"""Real-time three-engine Rich terminal dashboard (Header + Kronos + Chronos + Combined + Comparison)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config.settings import Settings
from src.ensemble.decision import CombinedDecision
from src.forecasting.schemas import PredictionStatus, StandardForecast


def _fmt_timeframe(seconds: int) -> str:
    if seconds % 60 == 0:
        mins = seconds // 60
        return f"{mins}m" if mins == 1 else f"{mins}m"
    return f"{seconds}s"


def _fmt_uptime(started_utc: datetime, now_utc: datetime) -> str:
    secs = max(0, int((now_utc - started_utc).total_seconds()))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _dir_style(direction: Optional[str]) -> str:
    d = str(direction or "").upper()
    if d == "UP":
        return "[green]UP[/green]"
    if d == "DOWN":
        return "[red]DOWN[/red]"
    if d in ("NO_TRADE", "NEUTRAL", "WAITING", "STALE"):
        return f"[yellow]{d}[/yellow]"
    if d in ("FAILED", "ERROR"):
        return f"[red]{d}[/red]"
    return d or "--"


def _status_style(status: Optional[str]) -> str:
    st = str(status or "").upper()
    if st in ("WIN", "CONNECTED", "OK"):
        return f"[green]{st}[/green]"
    if st in ("LOSS", "REJECTED", "FAILED", "ERROR"):
        return f"[red]{st}[/red]"
    if st in ("OPEN", "WAITING", "STALE", "SKIPPED", "REFUNDED", "VOID"):
        return f"[yellow]{st}[/yellow]"
    return st or "--"


def _pnl_style(val: float, currency: str = "USD") -> str:
    color = "green" if val > 0 else ("red" if val < 0 else "white")
    return f"[{color}]{val:+.2f} {currency}[/{color}]"


@dataclass
class MultiModelDashboardState:
    settings: Settings
    started_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    connection: str = "CONNECTING"
    account_verified: bool = False
    account_mode: str = "DEMO (UNVERIFIED)"
    account_id: Optional[str] = None
    account_currency: str = "USD"
    shared_balance: Optional[float] = None
    symbol: str = ""
    interval_seconds: int = 60
    historical_candles: int = 0
    ticks_received: int = 0
    latest_price: Optional[float] = None
    latest_tick_ts: Optional[datetime] = None
    total_open_exposure: float = 0.0
    last_note: str = "Initializing..."

    model_health: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    kronos_forecast: Optional[StandardForecast] = None
    chronos_forecast: Optional[StandardForecast] = None
    combined_decision: Optional[CombinedDecision] = None

    pred_summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    trade_summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    comparison: Dict[str, Any] = field(default_factory=dict)


def _render_header(state: MultiModelDashboardState, now_utc: datetime) -> Panel:
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(style="bold cyan", no_wrap=True)
    grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    grid.add_column(style="bold cyan", no_wrap=True)
    grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")

    conn_tag = _status_style(state.connection)
    mode_tag = (
        f"[green]{state.account_mode}[/green]"
        if state.account_verified
        else f"[yellow]{state.account_mode}[/yellow]"
    )
    bal_str = (
        f"[cyan]{state.account_currency} {state.shared_balance:,.2f}[/cyan]"
        if state.shared_balance is not None
        else "--"
    )
    price_str = f"[cyan]{state.latest_price:.5f}[/cyan]" if state.latest_price is not None else "--"
    tick_ts = state.latest_tick_ts.strftime("%H:%M:%S UTC") if state.latest_tick_ts else "--"

    grid.add_row(
        "Conn / Account:",
        f"{conn_tag} | {mode_tag} ({state.account_id or '--'})",
        "Demo Bal / Exp:",
        f"{bal_str} | [yellow]{state.total_open_exposure:.2f} {state.account_currency}[/yellow]",
    )
    grid.add_row(
        "Symbol / TF:",
        f"[cyan]{state.symbol or '--'}[/cyan] ({_fmt_timeframe(state.interval_seconds)}) | {state.historical_candles} bars",
        "Price / Ticks:",
        f"{price_str} ({tick_ts}) | {state.ticks_received} ticks",
    )
    grid.add_row(
        "Status:",
        f"{state.last_note} ({_fmt_uptime(state.started_at_utc, now_utc)})",
        "Real Trading:",
        "[green]DISABLED (Demo/Research Only)[/green]",
    )

    return Panel(
        grid,
        title="[bold white]BINARYBOT — MULTI-MODEL AI FORECASTING & DERIV DEMO ENGINE[/bold white]",
        border_style="bright_blue",
        padding=(0, 1),
    )


def _render_model_panel(
    title: str,
    model_key: str,
    engine_id: str,
    forecast: Optional[StandardForecast],
    state: MultiModelDashboardState,
    now_utc: datetime,
    *,
    show_quantiles: bool = False,
) -> Panel:
    hc = state.model_health.get(model_key, {})
    ps = state.pred_summaries.get(engine_id, {})
    ts = state.trade_summaries.get(engine_id, {})
    cur = state.account_currency

    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(style="bold", justify="left", no_wrap=True)
    t.add_column(ratio=1, justify="left", no_wrap=True, overflow="ellipsis")

    m_name = forecast.model_name if forecast else hc.get("model_name", model_key)
    load_s = hc.get("load_time_seconds")
    load_str = f"{load_s:.2f}s" if isinstance(load_s, (int, float)) else "--"
    dev = forecast.device if forecast else hc.get("device", "--")

    t.add_row("Model:", f"{m_name} ({load_str}, {dev})")

    if forecast is not None:
        expired = forecast.is_expired(now_utc)
        st_label = "[yellow]EXPIRED[/yellow]" if expired else _status_style(forecast.status.value)
        pred_p = f"{forecast.predicted_price:.3f}" if forecast.predicted_price is not None else "--"
        ref_p = f"{forecast.reference_price:.3f}"
        pct_s = f"{forecast.predicted_pct_change * 100:+.3f}%" if forecast.predicted_pct_change is not None else "--"
        fc_ts = forecast.prediction_created_ts.strftime("%H:%M:%S")
        tgt_ts = forecast.target_expiry_ts.strftime("%H:%M:%S")
        lat_s = f"{forecast.inference_latency_ms:.0f}ms (q={forecast.queue_delay_ms:.0f}ms)"
        t.add_row("Signal:", f"{st_label} | {_dir_style(forecast.predicted_direction)}")
        t.add_row("Pred/Ref:", f"{pred_p} / {ref_p} ({pct_s})")
        t.add_row("Window:", f"{fc_ts} -> {tgt_ts} UTC")
        if show_quantiles and forecast.uncertainty:
            u = forecast.uncertainty
            t.add_row(
                "Q10/50/90:",
                f"{u.get('q10', 0):.2f} / {u.get('q50', 0):.2f} / {u.get('q90', 0):.2f} | {lat_s}",
            )
        else:
            t.add_row("Latency:", lat_s)
    else:
        t.add_row("Signal:", "[yellow]WAITING[/yellow]")
        t.add_row("Pred/Ref:", "--")
        t.add_row("Window:", "--")
        t.add_row("Q10/50/90:" if show_quantiles else "Latency:", "--")

    t.add_row(
        "Pred Acc:",
        f"{ps.get('directional_accuracy_pct', 0.0):.2f}% (C:{ps.get('correct_predictions', 0)}/I:{ps.get('incorrect_predictions', 0)})",
    )
    t.add_row(
        "Demo W/L:",
        f"Tot:{ts.get('purchased_contracts', 0)} Opn:{ts.get('open_contracts', 0)} W:{ts.get('wins', 0)} L:{ts.get('losses', 0)} ({ts.get('demo_win_rate_pct', 0.0):.1f}%)",
    )
    t.add_row("Demo P&L:", _pnl_style(float(ts.get("realized_pnl", 0.0)), cur))

    lt = ts.get("last_trade")
    if isinstance(lt, dict) and lt.get("contract_id"):
        t.add_row(
            "Contract:",
            f"#{lt.get('contract_id')} {_status_style(lt.get('settlement_status'))} (${lt.get('stake', 0):.2f}->${lt.get('quoted_payout', 0):.2f})",
        )
    else:
        t.add_row("Contract:", "--")

    return Panel(t, title=f"[bold cyan]{title}[/bold cyan]", border_style="cyan", padding=(0, 1))


def _render_combined_panel(state: MultiModelDashboardState, now_utc: datetime) -> Panel:
    dec = state.combined_decision
    ps = state.pred_summaries.get("COMBINED", {})
    ts = state.trade_summaries.get("COMBINED", {})
    cur = state.account_currency

    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(style="bold", justify="left", no_wrap=True)
    t.add_column(ratio=1, justify="left", no_wrap=True, overflow="ellipsis")

    if dec is not None:
        expired = dec.is_expired(now_utc)
        agr_val = dec.agreement_status.value
        agr_color = "green" if agr_val.startswith("AGREE") else ("yellow" if "ABSTAIN" in agr_val or "DISAGREE" in agr_val else "red")
        dec_lbl = "[yellow]EXPIRED[/yellow]" if expired else _dir_style(dec.decision)
        t.add_row("K / C Dir:", f"{_dir_style(dec.kronos_direction)} / {_dir_style(dec.chronos_direction)}")
        t.add_row("Agreement:", f"[{agr_color}]{agr_val}[/{agr_color}] -> {dec_lbl}")
        t.add_row("Reason:", dec.reason)
        dec_ts = dec.decision_timestamp.strftime("%H:%M:%S")
        tgt_ts = dec.target_expiry_ts.strftime("%H:%M:%S") if dec.target_expiry_ts else "--"
        t.add_row("Window:", f"{dec_ts} -> {tgt_ts} UTC")
    else:
        t.add_row("K / C Dir:", "-- / --")
        t.add_row("Agreement:", "[yellow]WAITING[/yellow]")
        t.add_row("Reason:", "Waiting for forecasts")
        t.add_row("Window:", "--")

    t.add_row(
        "Opps:",
        f"Tot:{ps.get('total_opportunities', 0)} Agr:{ps.get('agreements', 0)} Dis:{ps.get('disagreements', 0)} Abs:{ps.get('abstentions', 0)}",
    )
    t.add_row(
        "Pred Acc:",
        f"{ps.get('directional_accuracy_pct', 0.0):.2f}% (Cov:{ps.get('coverage_pct', 0.0):.1f}%)",
    )
    t.add_row(
        "Demo W/L:",
        f"Tot:{ts.get('purchased_contracts', 0)} Opn:{ts.get('open_contracts', 0)} W:{ts.get('wins', 0)} L:{ts.get('losses', 0)} ({ts.get('demo_win_rate_pct', 0.0):.1f}%)",
    )
    t.add_row("Demo P&L:", _pnl_style(float(ts.get("realized_pnl", 0.0)), cur))

    lt = ts.get("last_trade")
    if isinstance(lt, dict) and lt.get("contract_id"):
        t.add_row(
            "Contract:",
            f"#{lt.get('contract_id')} {_status_style(lt.get('settlement_status'))} (${lt.get('stake', 0):.2f}->${lt.get('quoted_payout', 0):.2f})",
        )
    else:
        t.add_row("Contract:", "--")

    return Panel(t, title="[bold magenta]PANEL 3 — COMBINED[/bold magenta]", border_style="magenta", padding=(0, 1))


def _render_comparison_table(state: MultiModelDashboardState) -> Panel:
    tbl = Table(
        show_header=True,
        header_style="bold cyan underline",
        expand=True,
        box=None,
        show_edge=False,
        padding=(0, 1),
    )
    tbl.add_column("Engine", style="bold", no_wrap=True)
    tbl.add_column("Pred.Acc", justify="right", no_wrap=True)
    tbl.add_column("Evaluated", justify="right", no_wrap=True)
    tbl.add_column("Demo W/L", justify="right", no_wrap=True)
    tbl.add_column("Demo Win%", justify="right", no_wrap=True)
    tbl.add_column("Demo P&L", justify="right", no_wrap=True)
    tbl.add_column("Open Exp.", justify="right", no_wrap=True)

    for label, eng in (("Kronos", "KRONOS"), ("Chronos", "CHRONOS"), ("Combined", "COMBINED")):
        ps = state.pred_summaries.get(eng, {})
        ts = state.trade_summaries.get(eng, {})
        w = int(ts.get("wins", 0))
        l = int(ts.get("losses", 0))
        pnl = float(ts.get("realized_pnl", 0.0))
        tbl.add_row(
            label,
            f"{ps.get('directional_accuracy_pct', 0.0):.2f}%",
            str(ps.get("evaluated_predictions", 0)),
            f"{w}/{l}",
            f"{ts.get('demo_win_rate_pct', 0.0):.2f}%",
            _pnl_style(pnl, state.account_currency),
            f"{float(ts.get('open_exposure', 0.0)):.2f} {state.account_currency}",
        )

    sub = (state.comparison or {}).get("agreement_subset_comparison") or {}
    sub_n = int(sub.get("agreed_opportunities_count", 0))
    footer = Text(
        f"Agreed Subset Parity (opps={sub_n}): "
        f"Kronos={(sub.get('KRONOS') or {}).get('directional_accuracy_pct', 0.0):.1f}% | "
        f"Chronos={(sub.get('CHRONOS') or {}).get('directional_accuracy_pct', 0.0):.1f}% | "
        f"Combined={(sub.get('COMBINED') or {}).get('directional_accuracy_pct', 0.0):.1f}%",
        style="dim",
        no_wrap=True,
        overflow="ellipsis",
    )
    return Panel(
        Group(tbl, footer),
        title="[bold white]ENGINE PERFORMANCE[/bold white]",
        border_style="white",
        padding=(0, 1),
    )


def render_multi_model_dashboard(state: MultiModelDashboardState) -> Group:
    now_utc = datetime.now(timezone.utc)
    header = _render_header(state, now_utc)
    panels_grid = Table.grid(expand=True)
    panels_grid.add_column(ratio=1)
    panels_grid.add_column(ratio=1)
    panels_grid.add_column(ratio=1)
    panels_grid.add_row(
        _render_model_panel(
            "PANEL 1 — KRONOS",
            "kronos",
            "KRONOS",
            state.kronos_forecast,
            state,
            now_utc,
            show_quantiles=False,
        ),
        _render_model_panel(
            "PANEL 2 — CHRONOS",
            "chronos",
            "CHRONOS",
            state.chronos_forecast,
            state,
            now_utc,
            show_quantiles=True,
        ),
        _render_combined_panel(state, now_utc),
    )
    comparison = _render_comparison_table(state)
    return Group(header, panels_grid, comparison)

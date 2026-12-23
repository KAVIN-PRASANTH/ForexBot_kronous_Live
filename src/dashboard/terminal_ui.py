"""Real-time six-panel Rich terminal dashboard (Header + 5 Model Panels + Combined Panel + Comparison)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config.settings import Settings
from src.ensemble.decision import CombinedDecision
from src.forecasting.schemas import StandardForecast

MODEL_PANEL_META = (
    ("PANEL 1 — KRONOS", "kronos", "KRONOS"),
    ("PANEL 2 — CHRONOS", "chronos", "CHRONOS"),
    ("PANEL 3 — XGBOOST", "xgboost", "XGBOOST"),
    ("PANEL 4 — LIGHTGBM", "lightgbm", "LIGHTGBM"),
    ("PANEL 5 — CATBOOST", "catboost", "CATBOOST"),
)

ALL_ENGINE_ROWS = (
    ("Kronos", "KRONOS"),
    ("Chronos", "CHRONOS"),
    ("XGBoost", "XGBOOST"),
    ("LightGBM", "LIGHTGBM"),
    ("CatBoost", "CATBOOST"),
    ("Combined", "COMBINED"),
    ("HighVote", "HIGH_VOTE"),
)

_SHORT_LETTER = {
    "KRONOS": "K",
    "CHRONOS": "C",
    "XGBOOST": "X",
    "LIGHTGBM": "L",
    "CATBOOST": "B",
}


def _fmt_timeframe(seconds: int) -> str:
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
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


def _vote_chip(eng_id: str, direction: str) -> str:
    ltr = _SHORT_LETTER.get(eng_id.upper(), eng_id[:1].upper())
    d = direction.upper()
    if d == "UP":
        return f"[green]{ltr}:U[/green]"
    if d == "DOWN":
        return f"[red]{ltr}:D[/red]"
    if d == "FAILED":
        return f"[red]{ltr}:![/red]"
    if d in ("STALE", "NEUTRAL", "SKIPPED"):
        return f"[yellow]{ltr}:-[/yellow]"
    return f"[dim]{ltr}:?[/dim]"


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
    forecasts: Dict[str, Optional[StandardForecast]] = field(default_factory=dict)
    combined_decision: Optional[CombinedDecision] = None
    high_vote_decision: Optional[CombinedDecision] = None

    pred_summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    trade_summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    comparison: Dict[str, Any] = field(default_factory=dict)
    engine_demo_exec: Dict[str, bool] = field(default_factory=dict)

    def get_forecast(self, engine_id: str) -> Optional[StandardForecast]:
        eng = engine_id.upper()
        if eng in self.forecasts and self.forecasts[eng] is not None:
            return self.forecasts[eng]
        if eng == "KRONOS":
            return self.kronos_forecast
        if eng == "CHRONOS":
            return self.chronos_forecast
        return None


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
        title="[bold white]BINARYBOT — 5-MODEL AI FORECASTING & DERIV DEMO ENGINE[/bold white]",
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
) -> Panel:
    hc = state.model_health.get(model_key, {})
    ps = state.pred_summaries.get(engine_id, {})
    ts = state.trade_summaries.get(engine_id, {})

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
        pct_s = f"{forecast.predicted_pct_change * 100:+.3f}%" if forecast.predicted_pct_change is not None else "--"
        tgt_ts = forecast.target_expiry_ts.strftime("%H:%M:%S")
        lat_s = f"{forecast.inference_latency_ms:.0f}ms"
        t.add_row("Signal:", f"{st_label} | {_dir_style(forecast.predicted_direction)} | {pred_p} ({pct_s})")

        if forecast.uncertainty and "q10" in forecast.uncertainty:
            u = forecast.uncertainty
            t.add_row("Info:", f"Q10/90:{u.get('q10', 0):.2f}/{u.get('q90', 0):.2f} | {lat_s} | {tgt_ts}")
        elif forecast.uncertainty and "p_up" in forecast.uncertainty:
            u = forecast.uncertainty
            t.add_row("Info:", f"P(UP):{u.get('p_up', 0):.2f} | {lat_s} | {tgt_ts}Z")
        else:
            t.add_row("Info:", f"Ref:{forecast.reference_price:.3f} | {lat_s} | {tgt_ts}Z")
    else:
        t.add_row("Signal:", "[yellow]WAITING[/yellow]")
        t.add_row("Info:", "--")

    sig_w = int(ps.get("correct_predictions", 0))
    sig_l = int(ps.get("incorrect_predictions", 0))
    t.add_row("Sig W/L:", f"[green]{sig_w}[/green]/[red]{sig_l}[/red] ({ps.get('directional_accuracy_pct', 0.0):.2f}%)")

    demo_exec = state.engine_demo_exec.get(engine_id, True)
    lt = ts.get("last_trade")
    if not demo_exec and int(ts.get("purchased_contracts", 0)) == 0:
        t.add_row("Demo:", "[dim]OFF (Signal-only)[/dim]")
    else:
        pnl = float(ts.get("realized_pnl", 0.0))
        cid_txt = f" #{lt.get('contract_id')}" if isinstance(lt, dict) and lt.get("contract_id") else ""
        t.add_row(
            "Demo:",
            f"W:{ts.get('wins', 0)} L:{ts.get('losses', 0)} ({ts.get('demo_win_rate_pct', 0.0):.0f}%) | {_pnl_style(pnl, state.account_currency)}{cid_txt}",
        )

    return Panel(t, title=f"[bold cyan]{title}[/bold cyan]", border_style="cyan", padding=(0, 1))


def _render_combined_panel(state: MultiModelDashboardState, now_utc: datetime) -> Panel:
    dec = state.combined_decision
    hv = state.high_vote_decision
    ps = state.pred_summaries.get("COMBINED", {})
    hv_ps = state.pred_summaries.get("HIGH_VOTE", {})
    ts = state.trade_summaries.get("COMBINED", {})
    hv_ts = state.trade_summaries.get("HIGH_VOTE", {})

    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(style="bold", justify="left", no_wrap=True)
    t.add_column(ratio=1, justify="left", no_wrap=True, overflow="ellipsis")

    active_dec = dec or hv
    if active_dec is not None:
        dirs = active_dec.model_directions or {"KRONOS": active_dec.kronos_direction, "CHRONOS": active_dec.chronos_direction}
        chips = " ".join(_vote_chip(k, v) for k, v in dirs.items())
        votes_tail = f" ({active_dec.up_votes}U/{active_dec.down_votes}D)" if active_dec.total_models else ""
        t.add_row("Votes:", f"{chips}{votes_tail}")
    else:
        t.add_row("Votes:", "--")

    if dec is not None:
        expired = dec.is_expired(now_utc)
        agr_val = dec.agreement_status.value
        agr_color = "green" if agr_val.startswith("AGREE") else ("yellow" if "ABSTAIN" in agr_val or "DISAGREE" in agr_val else "red")
        dec_lbl = "[yellow]EXPIRED[/yellow]" if expired else _dir_style(dec.decision)
        t.add_row("Strict:", f"[{agr_color}]{agr_val}[/{agr_color}] -> {dec_lbl}")
    else:
        t.add_row("Strict:", "[yellow]WAITING[/yellow]")

    if hv is not None:
        hv_exp = hv.is_expired(now_utc)
        hv_lbl = "[yellow]EXPIRED[/yellow]" if hv_exp else _dir_style(hv.decision)
        hv_lt = hv_ts.get("last_trade")
        cid_s = f" #{hv_lt.get('contract_id')}" if isinstance(hv_lt, dict) and hv_lt.get("contract_id") else ""
        tgt_s = hv.target_expiry_ts.strftime("%H:%M:%S") if hv.target_expiry_ts else "--"
        t.add_row("HiVote:", f"{hv_lbl} ({hv.up_votes}U/{hv.down_votes}D) | {tgt_s}Z{cid_s}")
    else:
        t.add_row("HiVote:", "[yellow]WAITING[/yellow]")

    c_w, c_l = int(ps.get("correct_predictions", 0)), int(ps.get("incorrect_predictions", 0))
    h_w, h_l = int(hv_ps.get("correct_predictions", 0)), int(hv_ps.get("incorrect_predictions", 0))
    t.add_row(
        "SigW/L:",
        f"C:[green]{c_w}[/green]/[red]{c_l}[/red]({ps.get('directional_accuracy_pct', 0.0):.0f}%) HV:[green]{h_w}[/green]/[red]{h_l}[/red]({hv_ps.get('directional_accuracy_pct', 0.0):.0f}%)",
    )

    c_pnl = float(ts.get("realized_pnl", 0.0))
    h_pnl = float(hv_ts.get("realized_pnl", 0.0))
    t.add_row(
        "Demo:",
        f"C:{ts.get('wins', 0)}/{ts.get('losses', 0)} ({c_pnl:+.2f}) | HV:{hv_ts.get('wins', 0)}/{hv_ts.get('losses', 0)} ({h_pnl:+.2f} {state.account_currency})",
    )

    return Panel(t, title="[bold magenta]PANEL 6 — COMBINED / HIVOTE[/bold magenta]", border_style="magenta", padding=(0, 1))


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
    tbl.add_column("Sig W/L", justify="right", no_wrap=True)
    tbl.add_column("Pred.Acc", justify="right", no_wrap=True)
    tbl.add_column("Evaluated", justify="right", no_wrap=True)
    tbl.add_column("Demo W/L", justify="right", no_wrap=True)
    tbl.add_column("Demo Win%", justify="right", no_wrap=True)
    tbl.add_column("Demo P&L", justify="right", no_wrap=True)
    tbl.add_column("Open Exp.", justify="right", no_wrap=True)

    for label, eng in ALL_ENGINE_ROWS:
        ps = state.pred_summaries.get(eng, {})
        ts = state.trade_summaries.get(eng, {})
        sig_w = int(ps.get("correct_predictions", 0))
        sig_l = int(ps.get("incorrect_predictions", 0))
        w = int(ts.get("wins", 0))
        l = int(ts.get("losses", 0))
        pnl = float(ts.get("realized_pnl", 0.0))
        demo_exec = state.engine_demo_exec.get(eng, True)
        if not demo_exec and int(ts.get("purchased_contracts", 0)) == 0:
            demo_wl_str = "[dim]OFF[/dim]"
            demo_win_str = "[dim]--[/dim]"
        else:
            demo_wl_str = f"{w}/{l}"
            demo_win_str = f"{ts.get('demo_win_rate_pct', 0.0):.2f}%"
        tbl.add_row(
            label,
            f"[green]{sig_w}[/green]/[red]{sig_l}[/red]",
            f"{ps.get('directional_accuracy_pct', 0.0):.2f}%",
            str(ps.get("evaluated_predictions", 0)),
            demo_wl_str,
            demo_win_str,
            _pnl_style(pnl, state.account_currency),
            f"{float(ts.get('open_exposure', 0.0)):.2f} {state.account_currency}",
        )

    sub = (state.comparison or {}).get("agreement_subset_comparison") or {}
    sub_n = int(sub.get("agreed_opportunities_count", 0))
    parts: List[str] = []
    for label, eng in ALL_ENGINE_ROWS:
        if eng in sub:
            parts.append(f"{label}={float((sub.get(eng) or {}).get('directional_accuracy_pct', 0.0)):.1f}%")
    parity_body = " | ".join(parts) if parts else "--"
    footer = Text(
        f"Agreed Subset Parity (opps={sub_n}): {parity_body}",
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

    top_grid = Table.grid(expand=True)
    top_grid.add_column(ratio=1)
    top_grid.add_column(ratio=1)
    top_grid.add_column(ratio=1)
    top_grid.add_row(
        *[
            _render_model_panel(title, key, eng, state.get_forecast(eng), state, now_utc)
            for title, key, eng in MODEL_PANEL_META[:3]
        ]
    )

    bottom_grid = Table.grid(expand=True)
    bottom_grid.add_column(ratio=1)
    bottom_grid.add_column(ratio=1)
    bottom_grid.add_column(ratio=1)
    bottom_grid.add_row(
        *[
            _render_model_panel(title, key, eng, state.get_forecast(eng), state, now_utc)
            for title, key, eng in MODEL_PANEL_META[3:]
        ],
        _render_combined_panel(state, now_utc),
    )

    comparison = _render_comparison_table(state)
    return Group(header, top_grid, bottom_grid, comparison)

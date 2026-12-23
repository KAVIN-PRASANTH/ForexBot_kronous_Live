"""Idempotent migration of legacy single-engine Kronos data into multi-engine ledgers."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List

from config.settings import Settings
from src.storage.jsonl_store import export_csv_atomic, load_jsonl, write_jsonl
from src.utils.logger import get_logger

logger = get_logger("storage.migration")


def _normalize_legacy_prediction(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    interval_sec = int(out.get("interval_seconds") or 60)
    pred_len = int(out.get("prediction_length") or 1)
    cutoff_open = str(out.get("historical_cutoff_open_ts") or out.get("input_data_timestamp") or "")
    target_open = str(out.get("target_candle_open_ts") or out.get("prediction_timestamp") or "")
    if not out.get("historical_cutoff_close_ts") and cutoff_open:
        try:
            dt = datetime.fromisoformat(cutoff_open)
            out["historical_cutoff_close_ts"] = (dt + timedelta(seconds=interval_sec)).isoformat()
        except ValueError:
            pass
    if not out.get("target_expiry_ts"):
        if target_open:
            try:
                dt = datetime.fromisoformat(target_open)
                out["target_expiry_ts"] = (dt + timedelta(seconds=interval_sec * pred_len)).isoformat()
            except ValueError:
                out["target_expiry_ts"] = str(out.get("expiry_timestamp") or "")
        else:
            out["target_expiry_ts"] = str(out.get("expiry_timestamp") or "")

    out.setdefault("engine_id", "KRONOS")
    out.setdefault("model_name", "Kronos-base")
    out.setdefault("model_version", out.get("model_name", "Kronos-base"))
    out.setdefault("historical_cutoff_open_ts", cutoff_open)
    out.setdefault("target_candle_open_ts", target_open)
    out.setdefault("reference_price", out.get("reference_close"))
    out.setdefault("predicted_price", out.get("predicted_close"))
    out.setdefault("prediction_created_ts", out.get("created_at_utc") or out.get("prediction_timestamp"))
    out.setdefault("status", "OK")
    out.setdefault(
        "opportunity_id",
        f"{out.get('symbol', 'R_100')}:{interval_sec}:{target_open}",
    )
    out.setdefault(
        "prediction_id",
        f"KRONOS:{out.get('symbol', 'R_100')}:{interval_sec}:{target_open}",
    )
    return out


def _normalize_legacy_trade(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    out.setdefault("engine_id", "KRONOS")
    out.setdefault("trade_id", out.get("order_id"))
    out.setdefault("settlement_status", out.get("status", "OPEN"))
    out.setdefault("realized_pnl", float(out.get("profit") or 0.0))
    out.setdefault("quoted_payout", float(out.get("payout") or 0.0))
    out.setdefault("actual_entry_timestamp", out.get("entry_timestamp"))
    out.setdefault("actual_expiry_timestamp", out.get("expiry_timestamp"))
    out.setdefault("opportunity_id", out.get("prediction_timestamp") or out.get("client_order_key"))
    return out


def migrate_legacy_kronos_data(settings: Settings) -> Dict[str, int]:
    """Preserve existing Kronos predictions, evaluations, and trades in the new per-engine layout."""
    settings.ensure_directories()
    counts = {"predictions": 0, "evaluations": 0, "trades": 0}

    # 1. Predictions: data/predictions/predictions.jsonl -> data/predictions/kronos/predictions.jsonl
    legacy_pred_path = settings.predictions_data_dir / "predictions.jsonl"
    kronos_pred_dir = settings.engine_predictions_dir("KRONOS")
    target_pred_path = kronos_pred_dir / "predictions.jsonl"
    if legacy_pred_path.exists():
        existing_new = load_jsonl(target_pred_path)
        seen_keys = {str(r.get("prediction_id") or r.get("target_candle_open_ts") or "") for r in existing_new}
        merged: List[Dict[str, Any]] = list(existing_new)
        added = 0
        for row in load_jsonl(legacy_pred_path):
            norm = _normalize_legacy_prediction(row)
            key = str(norm.get("prediction_id") or "")
            if key and key not in seen_keys:
                seen_keys.add(key)
                merged.append(norm)
                added += 1
        if added > 0:
            write_jsonl(target_pred_path, merged)
            export_csv_atomic(kronos_pred_dir / "predictions.csv", merged)
            counts["predictions"] = added

    # 2. Evaluations: data/evaluation/evaluations.jsonl -> data/predictions/kronos/evaluations.jsonl
    legacy_eval_path = settings.evaluation_data_dir / "evaluations.jsonl"
    target_eval_path = kronos_pred_dir / "evaluations.jsonl"
    if legacy_eval_path.exists():
        existing_evals = load_jsonl(target_eval_path)
        seen_eval = {
            (str(r.get("symbol", "")), int(r.get("interval_seconds", 0)), str(r.get("target_candle_open_ts") or r.get("prediction_timestamp") or ""))
            for r in existing_evals
        }
        merged_evals = list(existing_evals)
        added_eval = 0
        for row in load_jsonl(legacy_eval_path):
            norm = dict(row)
            norm.setdefault("engine_id", "KRONOS")
            norm.setdefault("target_candle_open_ts", norm.get("prediction_timestamp"))
            key = (str(norm.get("symbol", "")), int(norm.get("interval_seconds", 0)), str(norm.get("target_candle_open_ts") or ""))
            if key not in seen_eval:
                seen_eval.add(key)
                merged_evals.append(norm)
                added_eval += 1
        if added_eval > 0:
            write_jsonl(target_eval_path, merged_evals)
            export_csv_atomic(kronos_pred_dir / "evaluations.csv", merged_evals)
            counts["evaluations"] = added_eval

    # 3. Trades: data/trades/demo_trades.jsonl -> data/trades/kronos/trades.jsonl
    legacy_trade_path = settings.trades_data_dir / "demo_trades.jsonl"
    kronos_trade_dir = settings.engine_trades_dir("KRONOS")
    target_trade_path = kronos_trade_dir / "trades.jsonl"
    if legacy_trade_path.exists():
        existing_trades = load_jsonl(target_trade_path)
        seen_trade = {str(r.get("contract_id") or r.get("order_id") or "") for r in existing_trades}
        merged_trades = list(existing_trades)
        added_trades = 0
        for row in load_jsonl(legacy_trade_path):
            norm = _normalize_legacy_trade(row)
            key = str(norm.get("contract_id") or norm.get("order_id") or "")
            if key and key not in seen_trade:
                seen_trade.add(key)
                merged_trades.append(norm)
                added_trades += 1
        if added_trades > 0:
            write_jsonl(target_trade_path, merged_trades)
            export_csv_atomic(kronos_trade_dir / "trades.csv", merged_trades)
            counts["trades"] = added_trades

    if any(counts.values()):
        logger.info("Migrated legacy Kronos records into multi-engine ledgers: %s", counts)
    return counts


def reset_saved_data(
    settings: Settings,
    *,
    include_historical: bool = True,
    include_logs: bool = False,
) -> Dict[str, int]:
    """Remove persisted prediction, evaluation, trade, and market history files for a clean start."""
    target_dirs = [
        settings.predictions_data_dir,
        settings.trades_data_dir,
        settings.evaluation_data_dir,
    ]
    if include_historical:
        target_dirs.extend([settings.historical_data_dir, settings.live_data_dir])

    removed_files = 0
    for base_dir in target_dirs:
        if not base_dir.exists():
            continue
        for file_path in sorted(base_dir.rglob("*")):
            if file_path.is_file():
                file_path.unlink(missing_ok=True)
                removed_files += 1

    removed_logs = 0
    if include_logs and settings.logs_dir.exists():
        for log_path in sorted(settings.logs_dir.rglob("*")):
            if log_path.is_file():
                try:
                    log_path.unlink(missing_ok=True)
                    removed_logs += 1
                except PermissionError:
                    pass

    settings.ensure_directories()
    logger.info("Reset saved data (%d data files removed, %d log files removed).", removed_files, removed_logs)
    return {"data_files_removed": removed_files, "log_files_removed": removed_logs}



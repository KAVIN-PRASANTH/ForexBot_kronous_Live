"""Persistent independent per-engine trade ledger and virtual accounting."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.deriv.settlement import ContractSettlement
from src.storage.jsonl_store import append_jsonl, export_csv_atomic, load_jsonl, write_jsonl


class EngineTradeLedger:
    """Maintains persistent trade records and virtual accounting strictly for one engine."""

    def __init__(self, engine_id: str, trades_dir: Path, research_budget: float = 100.0):
        self.engine_id = engine_id.upper()
        self.trades_dir = Path(trades_dir)
        self.trades_dir.mkdir(parents=True, exist_ok=True)
        self.research_budget = float(research_budget)

        self.trades_jsonl = self.trades_dir / "trades.jsonl"
        self.trades_csv = self.trades_dir / "trades.csv"
        self._records: List[Dict[str, Any]] = load_jsonl(self.trades_jsonl)

        self._seen_keys: Set[str] = set()
        self._seen_contracts: Set[str] = set()
        for r in self._records:
            if r.get("client_order_key"):
                self._seen_keys.add(str(r["client_order_key"]))
            if r.get("opportunity_id") and r.get("settlement_status") not in ("REJECTED", "SKIPPED"):
                self._seen_keys.add(f"{self.engine_id}:{r['opportunity_id']}")
            if r.get("contract_id"):
                self._seen_contracts.add(str(r["contract_id"]))

    def has_key(self, idempotency_key: str, opportunity_id: Optional[str] = None) -> bool:
        if idempotency_key in self._seen_keys:
            return True
        if opportunity_id and f"{self.engine_id}:{opportunity_id}" in self._seen_keys:
            return True
        return False

    def known_contract_ids(self) -> Set[str]:
        return set(self._seen_contracts)

    def open_records(self) -> List[Dict[str, Any]]:
        return [r for r in self._records if str(r.get("settlement_status") or r.get("status")) == "OPEN" and r.get("contract_id")]

    def open_contract_ids(self) -> List[str]:
        return [str(r["contract_id"]) for r in self.open_records()]

    def record_trade(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(rec.get("contract_id") or "")
        if cid and cid in self._seen_contracts:
            raise ValueError(f"Duplicate contract_id '{cid}' rejected for engine {self.engine_id}.")

        row = dict(rec)
        row["engine_id"] = self.engine_id
        self._records.append(row)
        if row.get("client_order_key"):
            self._seen_keys.add(str(row["client_order_key"]))
        if row.get("opportunity_id") and row.get("settlement_status") not in ("REJECTED", "SKIPPED"):
            self._seen_keys.add(f"{self.engine_id}:{row['opportunity_id']}")
        if cid:
            self._seen_contracts.add(cid)

        append_jsonl(self.trades_jsonl, row)
        export_csv_atomic(self.trades_csv, self._records)
        return row

    def apply_settlement(self, settlement: ContractSettlement) -> Optional[Dict[str, Any]]:
        if not settlement.finished:
            return None
        updated: Optional[Dict[str, Any]] = None
        for r in self._records:
            if str(r.get("contract_id") or "") == settlement.contract_id and str(r.get("settlement_status") or r.get("status")) == "OPEN":
                r["settlement_status"] = settlement.settlement_status
                r["status"] = settlement.settlement_status
                r["realized_pnl"] = round(float(settlement.profit), 2)
                r["profit"] = r["realized_pnl"]
                r["sell_price"] = round(float(settlement.sell_price), 2)
                r["settled_at_utc"] = (
                    settlement.settled_at_utc.isoformat()
                    if settlement.settled_at_utc
                    else datetime.now(timezone.utc).isoformat()
                )
                if settlement.entry_spot is not None and r.get("actual_entry_price") is None:
                    r["actual_entry_price"] = settlement.entry_spot
                if settlement.exit_spot is not None:
                    r["actual_exit_price"] = settlement.exit_spot
                if settlement.actual_entry_timestamp is not None:
                    r["actual_entry_timestamp"] = settlement.actual_entry_timestamp.isoformat()
                if settlement.actual_expiry_timestamp is not None:
                    r["actual_expiry_timestamp"] = settlement.actual_expiry_timestamp.isoformat()
                updated = dict(r)
                break

        if updated is not None:
            write_jsonl(self.trades_jsonl, self._records)
            export_csv_atomic(self.trades_csv, self._records)
        return updated

    def all_records(self) -> List[Dict[str, Any]]:
        return list(self._records)

    def stats(self) -> Dict[str, Any]:
        today = datetime.now(timezone.utc).date().isoformat()
        submitted = len(self._records)
        rejected = 0
        purchased = 0
        open_count = 0
        open_exposure = 0.0
        wins = 0
        losses = 0
        refunded = 0
        void = 0
        total_stake = 0.0
        total_payout = 0.0
        realized_pnl = 0.0
        daily_trades = 0
        daily_pnl = 0.0

        equity_points: List[float] = [self.research_budget]
        running_eq = self.research_budget
        consec_losses = 0
        max_consec_losses = 0

        for r in self._records:
            st = str(r.get("settlement_status") or r.get("status") or "").upper()
            if st in ("REJECTED", "SKIPPED"):
                rejected += 1
                continue

            purchased += 1
            stake = float(r.get("stake") or r.get("buy_price") or 0.0)
            total_stake += stake
            entry_ts = str(r.get("actual_entry_timestamp") or r.get("entry_timestamp") or "")
            is_today = entry_ts.startswith(today)
            if is_today:
                daily_trades += 1

            if st == "OPEN":
                open_count += 1
                open_exposure += stake
                continue

            pnl = float(r.get("realized_pnl") if r.get("realized_pnl") is not None else (r.get("profit") or 0.0))
            sell_p = float(r.get("sell_price") or 0.0)
            realized_pnl += pnl
            total_payout += sell_p
            if is_today:
                daily_pnl += pnl

            running_eq += pnl
            equity_points.append(running_eq)

            if st == "WIN":
                wins += 1
                consec_losses = 0
            elif st == "LOSS":
                losses += 1
                consec_losses += 1
                max_consec_losses = max(max_consec_losses, consec_losses)
            elif st in ("REFUNDED", "TIE"):
                refunded += 1
            elif st == "VOID":
                void += 1

        peak = equity_points[0]
        max_dd = 0.0
        for eq in equity_points:
            if eq > peak:
                peak = eq
            max_dd = max(max_dd, peak - eq)

        settled = wins + losses + refunded + void
        decided = wins + losses
        win_rate_pct = (wins / decided) * 100.0 if decided > 0 else 0.0
        settled_stake = sum(
            float(r.get("stake") or r.get("buy_price") or 0.0)
            for r in self._records
            if str(r.get("settlement_status") or r.get("status") or "").upper() in ("WIN", "LOSS", "REFUNDED", "TIE", "VOID")
        )
        ros_pct = (realized_pnl / settled_stake) * 100.0 if settled_stake > 0 else 0.0

        last_purchased = next(
            (
                r
                for r in reversed(self._records)
                if str(r.get("settlement_status") or r.get("status") or "").upper() not in ("REJECTED", "SKIPPED")
            ),
            None,
        )

        return {
            "engine_id": self.engine_id,
            "allocated_budget": round(self.research_budget, 2),
            "virtual_ledger_balance": round(self.research_budget + realized_pnl - open_exposure, 2),
            "submitted_trades": submitted,
            "purchased_contracts": purchased,
            "rejected_purchases": rejected,
            "open_contracts": open_count,
            "settled_contracts": settled,
            "wins": wins,
            "losses": losses,
            "refunded": refunded,
            "void": void,
            "demo_win_rate_pct": round(win_rate_pct, 2),
            "realized_pnl": round(realized_pnl, 2),
            "total_stake": round(total_stake, 2),
            "total_payout": round(total_payout, 2),
            "return_on_stake_pct": round(ros_pct, 2),
            "open_exposure": round(open_exposure, 2),
            "max_consecutive_losses": max_consec_losses,
            "current_consecutive_losses": consec_losses,
            "max_drawdown": round(max_dd, 2),
            "daily_trades": daily_trades,
            "daily_pnl": round(daily_pnl, 2),
            "last_trade": last_purchased,
        }


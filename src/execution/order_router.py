"""Serialized multi-engine demo order router with strict attribution and idempotency."""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Set

from src.deriv.client import DerivAPIError
from src.deriv.execution import DerivContractExecutor
from src.execution.safety import ExecutionSafetyGate, TradeIntent
from src.execution.trade_tracker import EngineTradeLedger
from src.utils.logger import get_logger, redact_sensitive

logger = get_logger("execution.order_router")


class OrderRouter:
    """Serializes demo purchases across engines, ensuring unique contract IDs and global exposure caps."""

    def __init__(
        self,
        *,
        executor: DerivContractExecutor,
        safety_gate: ExecutionSafetyGate,
        ledgers: Dict[str, EngineTradeLedger],
        global_open_count_fn: Callable[[], int],
        global_open_exposure_fn: Callable[[], float],
        global_known_contracts_fn: Callable[[], Set[str]],
    ):
        self.executor = executor
        self.safety_gate = safety_gate
        self.ledgers = ledgers
        self._global_open_count_fn = global_open_count_fn
        self._global_open_exposure_fn = global_open_exposure_fn
        self._global_known_contracts_fn = global_known_contracts_fn
        self._route_lock = asyncio.Lock()

    async def route_intent(self, intent: TradeIntent, *, record_rejected: bool = True) -> Dict[str, Any]:
        engine_id = intent.engine_id.upper()
        ledger = self.ledgers[engine_id]

        async with self._route_lock:
            stats = ledger.stats()
            is_dup = ledger.has_key(intent.idempotency_key, intent.opportunity_id)
            ok, reasons = self.safety_gate.check_pre_proposal(
                intent,
                engine_open_count=int(stats["open_contracts"]),
                engine_daily_trades=int(stats["daily_trades"]),
                engine_daily_pnl=float(stats["daily_pnl"]),
                engine_consecutive_losses=int(stats["current_consecutive_losses"]),
                is_duplicate=is_dup,
                global_open_count=self._global_open_count_fn(),
                global_open_exposure=self._global_open_exposure_fn(),
            )
            if not ok:
                if record_rejected and intent.direction in ("UP", "DOWN") and not is_dup:
                    ledger.record_trade(
                        {
                            "trade_id": f"{engine_id}-{uuid.uuid4().hex[:10].upper()}",
                            "order_id": f"{engine_id}-{uuid.uuid4().hex[:10].upper()}",
                            "engine_id": engine_id,
                            "opportunity_id": intent.opportunity_id,
                            "prediction_id": intent.prediction_id,
                            "client_order_key": intent.idempotency_key,
                            "symbol": intent.symbol,
                            "direction": intent.direction,
                            "stake": 0.0,
                            "settlement_status": "REJECTED",
                            "status": "REJECTED",
                            "rejection_reason": "; ".join(reasons),
                            "entry_timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                return {"accepted": False, "engine_id": engine_id, "status": "SKIPPED", "reasons": reasons}

            def _validate_prop(prop) -> None:
                prop_ok, prop_reasons = self.safety_gate.check_proposal(prop)
                if not prop_ok:
                    raise DerivAPIError("; ".join(prop_reasons), code="ProposalRejectedByRisk")

            try:
                receipt = await self.executor.purchase_demo_contract(
                    symbol=intent.symbol,
                    direction=intent.direction,
                    stake=intent.stake,
                    duration_seconds=intent.duration_seconds,
                    known_contract_ids=self._global_known_contracts_fn(),
                    proposal_validator=_validate_prop,
                )
            except Exception as exc:
                err_msg = redact_sensitive(str(exc))
                logger.error("Engine %s demo purchase failed: %s", engine_id, err_msg)
                if record_rejected:
                    ledger.record_trade(
                        {
                            "trade_id": f"{engine_id}-{uuid.uuid4().hex[:10].upper()}",
                            "order_id": f"{engine_id}-{uuid.uuid4().hex[:10].upper()}",
                            "engine_id": engine_id,
                            "opportunity_id": intent.opportunity_id,
                            "prediction_id": intent.prediction_id,
                            "client_order_key": intent.idempotency_key,
                            "symbol": intent.symbol,
                            "direction": intent.direction,
                            "stake": 0.0,
                            "settlement_status": "REJECTED",
                            "status": "REJECTED",
                            "rejection_reason": err_msg,
                            "entry_timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                return {"accepted": False, "engine_id": engine_id, "status": "REJECTED", "reasons": [err_msg]}

            trade_id = f"{engine_id}-{uuid.uuid4().hex[:10].upper()}"
            saved = ledger.record_trade(
                {
                    "trade_id": trade_id,
                    "order_id": trade_id,
                    "engine_id": engine_id,
                    "opportunity_id": intent.opportunity_id,
                    "prediction_id": intent.prediction_id,
                    "client_order_key": intent.idempotency_key,
                    "account_id": receipt.account_id,
                    "account_type": "demo",
                    "currency": receipt.currency,
                    "contract_id": receipt.contract_id,
                    "proposal_id": receipt.proposal_id,
                    "symbol": receipt.symbol,
                    "contract_type": receipt.contract_type,
                    "direction": receipt.direction,
                    "duration": receipt.duration,
                    "duration_unit": receipt.duration_unit,
                    "duration_seconds": receipt.duration_seconds,
                    "stake": receipt.buy_price,
                    "buy_price": receipt.buy_price,
                    "quoted_payout": receipt.quoted_payout,
                    "payout": receipt.quoted_payout,
                    "net_payout_rate": receipt.net_payout_rate,
                    "balance_after": receipt.balance_after,
                    "reference_price": intent.reference_price,
                    "predicted_price": intent.predicted_price,
                    "actual_entry_price": receipt.actual_entry_price,
                    "actual_entry_timestamp": receipt.actual_entry_timestamp.isoformat(),
                    "entry_timestamp": receipt.actual_entry_timestamp.isoformat(),
                    "actual_expiry_timestamp": receipt.actual_expiry_timestamp.isoformat(),
                    "expiry_timestamp": receipt.actual_expiry_timestamp.isoformat(),
                    "target_expiry_ts": intent.target_expiry_ts.isoformat(),
                    "settlement_status": "OPEN",
                    "status": "OPEN",
                    "realized_pnl": 0.0,
                    "profit": 0.0,
                    "sell_price": None,
                    "settled_at_utc": None,
                    "recovered_after_timeout": receipt.recovered_after_timeout,
                }
            )
            logger.info(
                "[%s] Purchased DEMO %s %s contract_id=%s stake=%.2f %s payout=%.2f",
                engine_id,
                receipt.contract_type,
                receipt.symbol,
                receipt.contract_id,
                receipt.buy_price,
                receipt.currency,
                receipt.quoted_payout,
            )
            return {"accepted": True, **saved}


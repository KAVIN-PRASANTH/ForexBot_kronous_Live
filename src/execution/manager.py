"""Multi-engine execution manager coordinating auth, startup reconciliation, routing, and settlement."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from config.execution_config import GlobalExecutionPolicy
from config.settings import Settings, get_settings
from src.deriv.authentication import DerivAuthenticator
from src.deriv.client import DerivWebSocketClient
from src.deriv.execution import DerivContractExecutor
from src.deriv.proposals import DerivProposalService
from src.deriv.settlement import DerivSettlementTracker
from src.execution.order_router import OrderRouter
from src.execution.safety import ExecutionSafetyGate, TradeIntent
from src.execution.trade_tracker import EngineTradeLedger
from src.utils.logger import get_logger

logger = get_logger("execution.manager")


class ExecutionManager:
    """Owns shared Deriv demo account session while maintaining isolated per-engine trade ledgers."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        policy: Optional[GlobalExecutionPolicy] = None,
        authenticator: Optional[DerivAuthenticator] = None,
        public_client: Optional[DerivWebSocketClient] = None,
    ):
        self.settings = settings or get_settings()
        self.policy = policy or self.settings.execution_policy()
        self.auth = authenticator or DerivAuthenticator(self.settings)
        self.proposals = DerivProposalService(self.auth, public_client=public_client, settings=self.settings)
        self.executor = DerivContractExecutor(self.auth, self.proposals)
        self.settlement_tracker = DerivSettlementTracker(self.auth)
        self.safety_gate = ExecutionSafetyGate(self.policy, self.auth)

        engine_ids = list(dict.fromkeys([
            "KRONOS",
            "CHRONOS",
            "XGBOOST",
            "LIGHTGBM",
            "CATBOOST",
            "COMBINED",
            "HIGH_VOTE",
            *list(self.policy.engines.keys()),
        ]))
        self.ledgers: Dict[str, EngineTradeLedger] = {
            eng: EngineTradeLedger(
                eng,
                self.settings.engine_trades_dir(eng),
                research_budget=(
                    self.policy.engines[eng].research_budget
                    if eng in self.policy.engines
                    else self.settings.engine_research_budget
                ),
            )
            for eng in engine_ids
        }

        self.router = OrderRouter(
            executor=self.executor,
            safety_gate=self.safety_gate,
            ledgers=self.ledgers,
            global_open_count_fn=self.aggregate_open_count,
            global_open_exposure_fn=self.aggregate_open_exposure,
            global_known_contracts_fn=self.all_known_contract_ids,
        )

    def all_known_contract_ids(self) -> Set[str]:
        ids: Set[str] = set()
        for ledger in self.ledgers.values():
            ids.update(ledger.known_contract_ids())
        return ids

    def aggregate_open_count(self) -> int:
        return sum(len(ledger.open_records()) for ledger in self.ledgers.values())

    def aggregate_open_exposure(self) -> float:
        total = 0.0
        for ledger in self.ledgers.values():
            for rec in ledger.open_records():
                total += float(rec.get("stake") or rec.get("buy_price") or 0.0)
        return round(total, 2)

    async def startup_initialize(self, *, verify_account: bool = True) -> bool:
        """Verify demo account positively and reconcile any pending open contracts from prior runs."""
        if verify_account:
            acct = await self.auth.verify_demo_account(refresh=True, strict=False)
            if acct is not None:
                try:
                    await self.auth.refresh_balance()
                except Exception as exc:
                    logger.warning("Balance refresh failed (using REST balance): %s", exc)
        await self.reconcile_open_contracts()
        return self.auth.verified

    async def reconcile_open_contracts(self) -> List[Dict[str, Any]]:
        """Check all persisted OPEN contracts against Deriv before placing any new orders."""
        return await self.settle_due_contracts(force_check_all=True)

    async def settle_due_contracts(self, force_check_all: bool = False) -> List[Dict[str, Any]]:
        now_utc = datetime.now(timezone.utc)
        due_ids: List[str] = []
        id_to_engine: Dict[str, str] = {}

        for eng, ledger in self.ledgers.items():
            for rec in ledger.open_records():
                cid = str(rec.get("contract_id") or "")
                if not cid:
                    continue
                if force_check_all:
                    due_ids.append(cid)
                    id_to_engine[cid] = eng
                    continue
                exp_raw = rec.get("actual_expiry_timestamp") or rec.get("expiry_timestamp")
                if not exp_raw:
                    due_ids.append(cid)
                    id_to_engine[cid] = eng
                    continue
                try:
                    exp_dt = datetime.fromisoformat(str(exp_raw))
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                    if now_utc >= exp_dt:
                        due_ids.append(cid)
                        id_to_engine[cid] = eng
                except ValueError:
                    due_ids.append(cid)
                    id_to_engine[cid] = eng

        if not due_ids or not self.auth.verified:
            return []

        settlements = await self.settlement_tracker.check_contracts(due_ids)
        settled_rows: List[Dict[str, Any]] = []
        for cid, s_info in settlements.items():
            if not s_info.finished:
                continue
            eng = id_to_engine[cid]
            updated = self.ledgers[eng].apply_settlement(s_info)
            if updated is not None:
                settled_rows.append(updated)
                logger.info(
                    "[%s] Settled contract_id=%s -> %s (pnl=%+.2f)",
                    eng,
                    cid,
                    s_info.settlement_status,
                    s_info.profit,
                )

        if settled_rows:
            try:
                await self.auth.refresh_balance()
            except Exception:
                pass
        return settled_rows

    async def submit_trade_intent(self, intent: TradeIntent, *, record_rejected: bool = True) -> Dict[str, Any]:
        return await self.router.route_intent(intent, record_rejected=record_rejected)

    def ledger_stats(self, engine_id: str) -> Dict[str, Any]:
        return self.ledgers[engine_id.upper()].stats()

    def shared_account_summary(self) -> Dict[str, Any]:
        return {
            "verified": self.auth.verified,
            "verification_error": self.auth.verification_error,
            "account_id": self.auth.account.account_id if self.auth.account else None,
            "account_type": self.auth.account.account_type if self.auth.account else None,
            "currency": self.auth.account.currency if self.auth.account else "USD",
            "balance": self.auth.account.balance if self.auth.account else None,
            "aggregate_open_contracts": self.aggregate_open_count(),
            "aggregate_open_exposure": self.aggregate_open_exposure(),
        }


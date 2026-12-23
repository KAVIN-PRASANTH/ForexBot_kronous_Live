"""Combined multi-model decision engine producing auditable agreement/abstention records."""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.ensemble.agreement import AgreementCheck, AgreementStatus, evaluate_agreement
from src.ensemble.voting import CombinedAction, resolve_combined_action
from src.forecasting.schemas import StandardForecast


@dataclass
class CombinedDecision:
    decision_id: str
    opportunity_id: str
    engine_id: str
    symbol: str
    timeframe: str
    interval_seconds: int
    decision_mode: str
    kronos_prediction_id: Optional[str]
    chronos_prediction_id: Optional[str]
    kronos_direction: str
    chronos_direction: str
    agreement_status: AgreementStatus
    decision: CombinedAction
    reason: str
    reference_price: Optional[float]
    predicted_price: Optional[float]
    predicted_pct_change: Optional[float]
    historical_cutoff_open_ts: Optional[datetime]
    historical_cutoff_close_ts: Optional[datetime]
    target_candle_open_ts: Optional[datetime]
    target_expiry_ts: Optional[datetime]
    decision_timestamp: datetime

    def is_expired(self, now_utc: Optional[datetime] = None) -> bool:
        if self.target_expiry_ts is None:
            return True
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now >= self.target_expiry_ts

    def is_eligible_for_trade(self, now_utc: Optional[datetime] = None) -> bool:
        return self.decision in ("UP", "DOWN") and not self.is_expired(now_utc)

    def to_record(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["agreement_status"] = self.agreement_status.value
        for k in (
            "historical_cutoff_open_ts",
            "historical_cutoff_close_ts",
            "target_candle_open_ts",
            "target_expiry_ts",
            "decision_timestamp",
        ):
            v = payload.get(k)
            if isinstance(v, datetime):
                payload[k] = v.isoformat()
        return payload


class CombinedDecisionEngine:
    """Combines independent Kronos and Chronos forecasts without overwriting either model's records."""

    def __init__(self, mode: str = "strict_agreement"):
        self.mode = mode

    def decide(
        self,
        kronos: Optional[StandardForecast],
        chronos: Optional[StandardForecast],
        *,
        now_utc: Optional[datetime] = None,
    ) -> CombinedDecision:
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        check: AgreementCheck = evaluate_agreement(kronos, chronos, now_utc=now)
        action: CombinedAction = resolve_combined_action(
            check,
            mode=self.mode,
            kronos_pct=kronos.predicted_pct_change if kronos else None,
            chronos_pct=chronos.predicted_pct_change if chronos else None,
        )

        anchor = kronos or chronos
        pred_price: Optional[float] = None
        pct_change: Optional[float] = None
        if action in ("UP", "DOWN") and kronos and chronos and kronos.predicted_price and chronos.predicted_price:
            pred_price = (float(kronos.predicted_price) + float(chronos.predicted_price)) / 2.0
            if anchor and anchor.reference_price:
                pct_change = (pred_price - anchor.reference_price) / anchor.reference_price

        opp_id = anchor.opportunity_id if anchor else f"UNKNOWN:{now.strftime('%Y%m%dT%H%M%SZ')}"
        return CombinedDecision(
            decision_id=f"COMBINED:{opp_id}:{uuid.uuid4().hex[:8]}",
            opportunity_id=opp_id,
            engine_id="COMBINED",
            symbol=anchor.symbol if anchor else "UNKNOWN",
            timeframe=anchor.timeframe if anchor else "60s",
            interval_seconds=anchor.interval_seconds if anchor else 60,
            decision_mode=self.mode,
            kronos_prediction_id=kronos.prediction_id if kronos else None,
            chronos_prediction_id=chronos.prediction_id if chronos else None,
            kronos_direction=check.kronos_direction,
            chronos_direction=check.chronos_direction,
            agreement_status=check.status,
            decision=action,
            reason=check.reason,
            reference_price=anchor.reference_price if anchor else None,
            predicted_price=pred_price,
            predicted_pct_change=pct_change,
            historical_cutoff_open_ts=anchor.historical_cutoff_open_ts if anchor else None,
            historical_cutoff_close_ts=anchor.historical_cutoff_close_ts if anchor else None,
            target_candle_open_ts=anchor.target_candle_open_ts if anchor else None,
            target_expiry_ts=anchor.target_expiry_ts if anchor else None,
            decision_timestamp=now,
        )


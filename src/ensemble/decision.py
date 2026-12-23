"""Combined multi-model decision engine producing auditable N-model agreement/abstention records."""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence, Union

from src.ensemble.agreement import AgreementCheck, AgreementStatus, evaluate_multi_agreement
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
    model_prediction_ids: Dict[str, Optional[str]] = field(default_factory=dict)
    model_directions: Dict[str, str] = field(default_factory=dict)
    up_votes: int = 0
    down_votes: int = 0
    total_models: int = 0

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
    """Combines independent multi-model forecasts without overwriting any individual model's records."""

    def __init__(
        self,
        mode: str = "strict_agreement",
        *,
        min_agreement_count: Optional[int] = None,
        engine_id: str = "COMBINED",
    ):
        self.mode = mode
        self.min_agreement_count = min_agreement_count
        self.engine_id = engine_id.strip().upper()

    def decide(
        self,
        forecasts_or_kronos: Union[Dict[str, Optional[StandardForecast]], Optional[StandardForecast]],
        chronos: Optional[StandardForecast] = None,
        *,
        now_utc: Optional[datetime] = None,
        expected_models: Optional[Sequence[str]] = None,
    ) -> CombinedDecision:
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        if isinstance(forecasts_or_kronos, dict):
            forecasts_map: Dict[str, Optional[StandardForecast]] = {
                k.upper(): v for k, v in forecasts_or_kronos.items()
            }
            ordered = [k.upper() for k in expected_models] if expected_models else list(forecasts_map.keys())
        else:
            forecasts_map = {"KRONOS": forecasts_or_kronos, "CHRONOS": chronos}
            ordered = ["KRONOS", "CHRONOS"]

        check: AgreementCheck = evaluate_multi_agreement(
            forecasts_map,
            now_utc=now,
            expected_models=ordered,
        )
        action: CombinedAction = resolve_combined_action(
            check,
            mode=self.mode,
            min_agreement_count=self.min_agreement_count,
        )

        # Preserve meaningful reason when majority/weighted mode approves despite minority disagreement
        reason = check.reason
        if action in ("UP", "DOWN") and check.status == AgreementStatus.DISAGREE:
            reason = f"{self.mode} selected {action} ({check.up_count} UP / {check.down_count} DOWN / {check.total_count} models)"

        present = [forecasts_map.get(k) for k in ordered if forecasts_map.get(k) is not None]
        anchor = present[0] if present else None

        pred_price: Optional[float] = None
        pct_change: Optional[float] = None
        if action in ("UP", "DOWN"):
            agreeing_prices = [
                float(fc.predicted_price)
                for k in ordered
                for fc in [forecasts_map.get(k)]
                if fc is not None and fc.predicted_price is not None and check.model_directions.get(k) == action
            ]
            if agreeing_prices:
                pred_price = sum(agreeing_prices) / len(agreeing_prices)
                if anchor and anchor.reference_price:
                    pct_change = (pred_price - anchor.reference_price) / anchor.reference_price

        opp_id = anchor.opportunity_id if anchor else f"UNKNOWN:{now.strftime('%Y%m%dT%H%M%SZ')}"
        pred_ids = {
            k: (forecasts_map[k].prediction_id if forecasts_map.get(k) is not None else None)
            for k in ordered
        }
        return CombinedDecision(
            decision_id=f"{self.engine_id}:{opp_id}:{uuid.uuid4().hex[:8]}",
            opportunity_id=opp_id,
            engine_id=self.engine_id,
            symbol=anchor.symbol if anchor else "UNKNOWN",
            timeframe=anchor.timeframe if anchor else "60s",
            interval_seconds=anchor.interval_seconds if anchor else 60,
            decision_mode=self.mode,
            kronos_prediction_id=pred_ids.get("KRONOS"),
            chronos_prediction_id=pred_ids.get("CHRONOS"),
            kronos_direction=check.kronos_direction,
            chronos_direction=check.chronos_direction,
            agreement_status=check.status,
            decision=action,
            reason=reason,
            reference_price=anchor.reference_price if anchor else None,
            predicted_price=pred_price,
            predicted_pct_change=pct_change,
            historical_cutoff_open_ts=anchor.historical_cutoff_open_ts if anchor else None,
            historical_cutoff_close_ts=anchor.historical_cutoff_close_ts if anchor else None,
            target_candle_open_ts=anchor.target_candle_open_ts if anchor else None,
            target_expiry_ts=anchor.target_expiry_ts if anchor else None,
            decision_timestamp=now,
            model_prediction_ids=pred_ids,
            model_directions=dict(check.model_directions),
            up_votes=check.up_count,
            down_votes=check.down_count,
            total_models=check.total_count,
        )

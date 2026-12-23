"""Opportunity alignment and agreement validation across independent model forecasts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from src.forecasting.schemas import PredictionStatus, StandardForecast


class AgreementStatus(str, Enum):
    AGREE_UP = "AGREE_UP"
    AGREE_DOWN = "AGREE_DOWN"
    DISAGREE = "DISAGREE"
    ABSTAIN_NEUTRAL = "ABSTAIN_NEUTRAL"
    ABSTAIN_STALE = "ABSTAIN_STALE"
    ABSTAIN_FAILED = "ABSTAIN_FAILED"
    ABSTAIN_MISSING = "ABSTAIN_MISSING"
    ABSTAIN_MISMATCH = "ABSTAIN_MISMATCH"


@dataclass(frozen=True)
class AgreementCheck:
    status: AgreementStatus
    eligible: bool
    reason: str
    kronos_direction: str
    chronos_direction: str


def _label_for(forecast: Optional[StandardForecast]) -> str:
    if forecast is None:
        return "MISSING"
    if forecast.status == PredictionStatus.FAILED:
        return "FAILED"
    if forecast.status == PredictionStatus.STALE:
        return "STALE"
    if forecast.status == PredictionStatus.SKIPPED:
        return "SKIPPED"
    return str(forecast.predicted_direction or "NEUTRAL")


def evaluate_agreement(
    kronos: Optional[StandardForecast],
    chronos: Optional[StandardForecast],
    *,
    now_utc: Optional[datetime] = None,
) -> AgreementCheck:
    """Validate opportunity alignment, freshness, and directional agreement between Kronos and Chronos."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    k_label = _label_for(kronos)
    c_label = _label_for(chronos)

    if kronos is None or chronos is None:
        missing = "Kronos" if kronos is None else "Chronos"
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_MISSING,
            eligible=False,
            reason=f"{missing} prediction unavailable",
            kronos_direction=k_label,
            chronos_direction=c_label,
        )

    # Opportunity alignment checks
    if (
        kronos.symbol != chronos.symbol
        or kronos.opportunity_id != chronos.opportunity_id
        or kronos.historical_cutoff_open_ts != chronos.historical_cutoff_open_ts
        or kronos.target_expiry_ts != chronos.target_expiry_ts
    ):
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_MISMATCH,
            eligible=False,
            reason="Predictions do not share identical symbol, opportunity_id, cutoff, and target timestamp",
            kronos_direction=k_label,
            chronos_direction=c_label,
        )

    if kronos.status == PredictionStatus.FAILED or chronos.status == PredictionStatus.FAILED:
        failed_who = "Kronos" if kronos.status == PredictionStatus.FAILED else "Chronos"
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_FAILED,
            eligible=False,
            reason=f"{failed_who} inference failed",
            kronos_direction=k_label,
            chronos_direction=c_label,
        )

    if (
        kronos.status in (PredictionStatus.STALE, PredictionStatus.SKIPPED)
        or chronos.status in (PredictionStatus.STALE, PredictionStatus.SKIPPED)
        or kronos.is_expired(now)
        or chronos.is_expired(now)
    ):
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_STALE,
            eligible=False,
            reason="One or both forecasts are stale/expired past target timestamp",
            kronos_direction="STALE" if (kronos.is_expired(now) or kronos.status == PredictionStatus.STALE) else k_label,
            chronos_direction="STALE" if (chronos.is_expired(now) or chronos.status == PredictionStatus.STALE) else c_label,
        )

    if k_label == "NEUTRAL" or c_label == "NEUTRAL":
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_NEUTRAL,
            eligible=False,
            reason=f"Neutral signal abstention (Kronos={k_label}, Chronos={c_label})",
            kronos_direction=k_label,
            chronos_direction=c_label,
        )

    if k_label == "UP" and c_label == "UP":
        return AgreementCheck(
            status=AgreementStatus.AGREE_UP,
            eligible=True,
            reason="Both Kronos and Chronos predict UP",
            kronos_direction=k_label,
            chronos_direction=c_label,
        )

    if k_label == "DOWN" and c_label == "DOWN":
        return AgreementCheck(
            status=AgreementStatus.AGREE_DOWN,
            eligible=True,
            reason="Both Kronos and Chronos predict DOWN",
            kronos_direction=k_label,
            chronos_direction=c_label,
        )

    return AgreementCheck(
        status=AgreementStatus.DISAGREE,
        eligible=False,
        reason=f"Model disagreement (Kronos={k_label}, Chronos={c_label})",
        kronos_direction=k_label,
        chronos_direction=c_label,
    )


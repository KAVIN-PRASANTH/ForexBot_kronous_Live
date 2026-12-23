"""Opportunity alignment and agreement validation across N independent model forecasts."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Optional, Sequence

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
    model_directions: Dict[str, str] = field(default_factory=dict)
    up_count: int = 0
    down_count: int = 0
    neutral_count: int = 0
    valid_count: int = 0
    total_count: int = 0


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


def evaluate_multi_agreement(
    forecasts: Dict[str, Optional[StandardForecast]],
    *,
    now_utc: Optional[datetime] = None,
    expected_models: Optional[Sequence[str]] = None,
) -> AgreementCheck:
    """Validate alignment, freshness, and directional agreement across all active forecasting models."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    ordered_keys = (
        [k.upper() for k in expected_models]
        if expected_models
        else [k.upper() for k in forecasts.keys()]
    )
    norm_forecasts: Dict[str, Optional[StandardForecast]] = {
        k.upper(): v for k, v in forecasts.items()
    }
    directions: Dict[str, str] = {
        k: _label_for(norm_forecasts.get(k)) for k in ordered_keys
    }
    k_dir = directions.get("KRONOS", _label_for(norm_forecasts.get("KRONOS")))
    c_dir = directions.get("CHRONOS", _label_for(norm_forecasts.get("CHRONOS")))

    missing_names = [k for k in ordered_keys if norm_forecasts.get(k) is None]
    if len(ordered_keys) < 2 or missing_names:
        missing_str = ", ".join(m.title() for m in missing_names) if missing_names else "Insufficient models"
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_MISSING,
            eligible=False,
            reason=f"{missing_str} prediction unavailable",
            kronos_direction=k_dir,
            chronos_direction=c_dir,
            model_directions=directions,
            total_count=len(ordered_keys),
        )

    present = [norm_forecasts[k] for k in ordered_keys if norm_forecasts[k] is not None]
    ref = present[0]
    assert ref is not None

    for fc in present[1:]:
        assert fc is not None
        if (
            fc.symbol != ref.symbol
            or fc.opportunity_id != ref.opportunity_id
            or fc.historical_cutoff_open_ts != ref.historical_cutoff_open_ts
            or fc.target_expiry_ts != ref.target_expiry_ts
        ):
            return AgreementCheck(
                status=AgreementStatus.ABSTAIN_MISMATCH,
                eligible=False,
                reason="Predictions do not share identical symbol, opportunity_id, cutoff, and target timestamp",
                kronos_direction=k_dir,
                chronos_direction=c_dir,
                model_directions=directions,
                total_count=len(ordered_keys),
            )

    failed_models = [k for k in ordered_keys if directions[k] == "FAILED"]
    if failed_models:
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_FAILED,
            eligible=False,
            reason=f"{', '.join(m.title() for m in failed_models)} inference failed",
            kronos_direction=k_dir,
            chronos_direction=c_dir,
            model_directions=directions,
            total_count=len(ordered_keys),
        )

    stale_flags = {
        k: (
            directions[k] in ("STALE", "SKIPPED")
            or (norm_forecasts[k] is not None and norm_forecasts[k].is_expired(now))  # type: ignore[union-attr]
        )
        for k in ordered_keys
    }
    if any(stale_flags.values()):
        adj_dirs = {k: ("STALE" if stale_flags[k] else directions[k]) for k in ordered_keys}
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_STALE,
            eligible=False,
            reason="One or more forecasts are stale/expired past target timestamp",
            kronos_direction=adj_dirs.get("KRONOS", k_dir),
            chronos_direction=adj_dirs.get("CHRONOS", c_dir),
            model_directions=adj_dirs,
            total_count=len(ordered_keys),
        )

    up_count = sum(1 for k in ordered_keys if directions[k] == "UP")
    down_count = sum(1 for k in ordered_keys if directions[k] == "DOWN")
    neutral_count = sum(1 for k in ordered_keys if directions[k] == "NEUTRAL")
    valid_count = up_count + down_count + neutral_count

    if up_count == len(ordered_keys):
        reason = (
            "Both Kronos and Chronos predict UP"
            if len(ordered_keys) == 2 and set(ordered_keys) == {"KRONOS", "CHRONOS"}
            else f"All {len(ordered_keys)} models agree UP ({up_count}/{len(ordered_keys)})"
        )
        return AgreementCheck(
            status=AgreementStatus.AGREE_UP,
            eligible=True,
            reason=reason,
            kronos_direction=k_dir,
            chronos_direction=c_dir,
            model_directions=directions,
            up_count=up_count,
            down_count=down_count,
            neutral_count=neutral_count,
            valid_count=valid_count,
            total_count=len(ordered_keys),
        )

    if down_count == len(ordered_keys):
        reason = (
            "Both Kronos and Chronos predict DOWN"
            if len(ordered_keys) == 2 and set(ordered_keys) == {"KRONOS", "CHRONOS"}
            else f"All {len(ordered_keys)} models agree DOWN ({down_count}/{len(ordered_keys)})"
        )
        return AgreementCheck(
            status=AgreementStatus.AGREE_DOWN,
            eligible=True,
            reason=reason,
            kronos_direction=k_dir,
            chronos_direction=c_dir,
            model_directions=directions,
            up_count=up_count,
            down_count=down_count,
            neutral_count=neutral_count,
            valid_count=valid_count,
            total_count=len(ordered_keys),
        )

    if neutral_count > 0 and (up_count == 0 or down_count == 0):
        summary = ", ".join(f"{k.title()}={directions[k]}" for k in ordered_keys)
        return AgreementCheck(
            status=AgreementStatus.ABSTAIN_NEUTRAL,
            eligible=False,
            reason=f"Neutral signal abstention ({summary})",
            kronos_direction=k_dir,
            chronos_direction=c_dir,
            model_directions=directions,
            up_count=up_count,
            down_count=down_count,
            neutral_count=neutral_count,
            valid_count=valid_count,
            total_count=len(ordered_keys),
        )

    if len(ordered_keys) == 2 and set(ordered_keys) == {"KRONOS", "CHRONOS"}:
        reason = f"Model disagreement (Kronos={k_dir}, Chronos={c_dir})"
    else:
        reason = f"Model disagreement (UP:{up_count}, DOWN:{down_count}, NEUTRAL:{neutral_count})"
    return AgreementCheck(
        status=AgreementStatus.DISAGREE,
        eligible=False,
        reason=reason,
        kronos_direction=k_dir,
        chronos_direction=c_dir,
        model_directions=directions,
        up_count=up_count,
        down_count=down_count,
        neutral_count=neutral_count,
        valid_count=valid_count,
        total_count=len(ordered_keys),
    )


def evaluate_agreement(
    kronos: Optional[StandardForecast],
    chronos: Optional[StandardForecast],
    *,
    now_utc: Optional[datetime] = None,
) -> AgreementCheck:
    """Validate alignment, freshness, and directional agreement between Kronos and Chronos."""
    return evaluate_multi_agreement({"KRONOS": kronos, "CHRONOS": chronos}, now_utc=now_utc)

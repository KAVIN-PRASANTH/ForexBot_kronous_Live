"""Voting strategies for combining multi-model predictions (strict agreement + future extensible modes)."""
from __future__ import annotations

from typing import Literal, Optional

from src.ensemble.agreement import AgreementCheck, AgreementStatus

CombinedDecisionMode = Literal["strict_agreement", "weighted_voting"]
CombinedAction = Literal["UP", "DOWN", "NO_TRADE"]


def resolve_combined_action(
    check: AgreementCheck,
    *,
    mode: str = "strict_agreement",
    kronos_weight: float = 0.5,
    chronos_weight: float = 0.5,
    kronos_pct: Optional[float] = None,
    chronos_pct: Optional[float] = None,
) -> CombinedAction:
    """Resolve final combined decision from agreement check (strict agreement by default)."""
    norm_mode = (mode or "strict_agreement").strip().lower()
    if norm_mode == "strict_agreement":
        if check.eligible and check.status == AgreementStatus.AGREE_UP:
            return "UP"
        if check.eligible and check.status == AgreementStatus.AGREE_DOWN:
            return "DOWN"
        return "NO_TRADE"

    if norm_mode == "weighted_voting":
        # Requires both forecasts to be non-failed/non-stale/aligned; still respects strict safety abstentions
        if check.status in (
            AgreementStatus.ABSTAIN_MISSING,
            AgreementStatus.ABSTAIN_MISMATCH,
            AgreementStatus.ABSTAIN_FAILED,
            AgreementStatus.ABSTAIN_STALE,
        ):
            return "NO_TRADE"
        if check.status == AgreementStatus.AGREE_UP:
            return "UP"
        if check.status == AgreementStatus.AGREE_DOWN:
            return "DOWN"
        k_score = (1.0 if check.kronos_direction == "UP" else (-1.0 if check.kronos_direction == "DOWN" else 0.0)) * kronos_weight
        c_score = (1.0 if check.chronos_direction == "UP" else (-1.0 if check.chronos_direction == "DOWN" else 0.0)) * chronos_weight
        net = k_score + c_score
        if abs(net) < 1e-6:
            return "NO_TRADE"
        return "UP" if net > 0 else "DOWN"

    raise ValueError(f"Unsupported combined decision mode: {mode}")


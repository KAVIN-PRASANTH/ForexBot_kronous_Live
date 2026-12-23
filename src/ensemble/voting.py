"""Voting strategies for combining multi-model predictions (strict agreement, majority, and weighted)."""
from __future__ import annotations

from typing import Dict, Literal, Optional

from src.ensemble.agreement import AgreementCheck, AgreementStatus

CombinedDecisionMode = Literal["strict_agreement", "majority_vote", "weighted_voting"]
CombinedAction = Literal["UP", "DOWN", "NO_TRADE"]


def resolve_combined_action(
    check: AgreementCheck,
    *,
    mode: str = "strict_agreement",
    kronos_weight: float = 0.5,
    chronos_weight: float = 0.5,
    kronos_pct: Optional[float] = None,
    chronos_pct: Optional[float] = None,
    weights: Optional[Dict[str, float]] = None,
    min_agreement_count: Optional[int] = None,
) -> CombinedAction:
    """Resolve final combined decision from agreement check across N models."""
    _ = kronos_pct, chronos_pct
    norm_mode = (mode or "strict_agreement").strip().lower()

    if norm_mode == "strict_agreement":
        if check.eligible and check.status == AgreementStatus.AGREE_UP:
            return "UP"
        if check.eligible and check.status == AgreementStatus.AGREE_DOWN:
            return "DOWN"
        return "NO_TRADE"

    # Non-strict modes still strictly abstain on missing/mismatch/failed/stale forecasts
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

    dirs = check.model_directions or {"KRONOS": check.kronos_direction, "CHRONOS": check.chronos_direction}

    if norm_mode == "majority_vote":
        up_votes = sum(1 for v in dirs.values() if v == "UP")
        down_votes = sum(1 for v in dirs.values() if v == "DOWN")
        n_models = max(len(dirs), 1)
        quorum = int(min_agreement_count) if min_agreement_count is not None else (n_models // 2) + 1
        if up_votes > down_votes and up_votes >= quorum:
            return "UP"
        if down_votes > up_votes and down_votes >= quorum:
            return "DOWN"
        return "NO_TRADE"

    if norm_mode == "weighted_voting":
        w_map: Dict[str, float]
        if weights:
            w_map = {k.upper(): float(v) for k, v in weights.items()}
        elif set(dirs.keys()) == {"KRONOS", "CHRONOS"}:
            w_map = {"KRONOS": float(kronos_weight), "CHRONOS": float(chronos_weight)}
        else:
            equal = 1.0 / max(len(dirs), 1)
            w_map = {k.upper(): equal for k in dirs}

        net = 0.0
        for k, d in dirs.items():
            w = w_map.get(k.upper(), 1.0 / max(len(dirs), 1))
            if d == "UP":
                net += w
            elif d == "DOWN":
                net -= w
        if abs(net) < 1e-6:
            return "NO_TRADE"
        return "UP" if net > 0 else "DOWN"

    raise ValueError(f"Unsupported combined decision mode: {mode}")

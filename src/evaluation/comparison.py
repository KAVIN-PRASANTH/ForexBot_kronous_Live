"""Cross-engine performance comparison including matched agreement-subset analysis across all engines."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set

from src.evaluation.prediction_evaluator import EnginePredictionEvaluator
from src.evaluation.trade_evaluator import EngineTradeEvaluator

DEFAULT_ENGINE_ORDER = ("KRONOS", "CHRONOS", "XGBOOST", "LIGHTGBM", "CATBOOST", "COMBINED", "HIGH_VOTE")


def _subset_accuracy(evals: List[Dict[str, Any]], opp_ids: Set[str]) -> Dict[str, Any]:
    matched = [e for e in evals if str(e.get("opportunity_id") or "") in opp_ids]
    correct = sum(1 for e in matched if e.get("is_correct") is True)
    incorrect = sum(1 for e in matched if e.get("is_correct") is False)
    total = correct + incorrect
    return {
        "sample_size": total,
        "correct": correct,
        "incorrect": incorrect,
        "directional_accuracy_pct": round((correct / total) * 100.0, 2) if total > 0 else 0.0,
    }


def build_engine_comparison(
    pred_evaluators: Dict[str, EnginePredictionEvaluator],
    trade_evaluators: Dict[str, EngineTradeEvaluator],
    *,
    engine_order: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Summarize all active individual engines and COMBINED performance plus matched agreement-subset parity."""
    ordered = list(
        dict.fromkeys(
            list(engine_order)
            if engine_order
            else [e for e in DEFAULT_ENGINE_ORDER if e in pred_evaluators or e in trade_evaluators]
            + [e for e in pred_evaluators.keys() if e not in DEFAULT_ENGINE_ORDER]
        )
    )
    rows: Dict[str, Dict[str, Any]] = {}
    for eng in ordered:
        p_sum = pred_evaluators[eng].summary() if eng in pred_evaluators else {}
        t_sum = trade_evaluators[eng].summary() if eng in trade_evaluators else {}
        rows[eng] = {
            "prediction": p_sum,
            "trading": t_sum,
        }

    agreed_opps: Set[str] = set()
    if "COMBINED" in pred_evaluators:
        for p in pred_evaluators["COMBINED"].scoped_predictions():
            status = str(p.get("agreement_status") or "").upper()
            decision = str(p.get("decision") or p.get("predicted_direction") or "").upper()
            if (status in ("AGREE_UP", "AGREE_DOWN") or decision in ("UP", "DOWN")) and p.get("opportunity_id"):
                agreed_opps.add(str(p["opportunity_id"]))

    agreement_subset: Dict[str, Any] = {
        "agreed_opportunities_count": len(agreed_opps),
    }
    for eng in ordered:
        if eng in pred_evaluators:
            agreement_subset[eng] = _subset_accuracy(pred_evaluators[eng].scoped_evaluations(), agreed_opps)

    return {
        "engines": rows,
        "agreement_subset_comparison": agreement_subset,
    }

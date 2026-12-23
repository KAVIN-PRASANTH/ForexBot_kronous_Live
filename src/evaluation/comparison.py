"""Cross-engine performance comparison including matched agreement-subset analysis."""
from __future__ import annotations

from typing import Any, Dict, List, Set

from src.evaluation.prediction_evaluator import EnginePredictionEvaluator
from src.evaluation.trade_evaluator import EngineTradeEvaluator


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
) -> Dict[str, Any]:
    """Summarize KRONOS, CHRONOS, and COMBINED performance plus exact agreement-subset parity."""
    rows: Dict[str, Dict[str, Any]] = {}
    for eng in ("KRONOS", "CHRONOS", "COMBINED"):
        p_sum = pred_evaluators[eng].summary() if eng in pred_evaluators else {}
        t_sum = trade_evaluators[eng].summary() if eng in trade_evaluators else {}
        rows[eng] = {
            "prediction": p_sum,
            "trading": t_sum,
        }

    agreed_opps: Set[str] = set()
    if "COMBINED" in pred_evaluators:
        for p in pred_evaluators["COMBINED"].scoped_predictions():
            if str(p.get("agreement_status") or "").upper() in ("AGREE_UP", "AGREE_DOWN"):
                if p.get("opportunity_id"):
                    agreed_opps.add(str(p["opportunity_id"]))

    agreement_subset: Dict[str, Any] = {
        "agreed_opportunities_count": len(agreed_opps),
    }
    for eng in ("KRONOS", "CHRONOS", "COMBINED"):
        if eng in pred_evaluators:
            agreement_subset[eng] = _subset_accuracy(pred_evaluators[eng].scoped_evaluations(), agreed_opps)

    return {
        "engines": rows,
        "agreement_subset_comparison": agreement_subset,
    }


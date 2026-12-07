"""Reusable binary-classification and fraud-cost metrics.

No business cost is silently assumed. Monetary cost is returned only when the
team explicitly supplies review_cost_per_fp and loss_fraction.
"""
from __future__ import annotations

def _safe_div(n, d):
    return float(n / d) if d else 0.0

def binary_metrics(y_true, y_pred, y_score=None, amounts=None):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    tp = sum(int(a == 1 and b == 1) for a, b in zip(y_true, y_pred))
    tn = sum(int(a == 0 and b == 0) for a, b in zip(y_true, y_pred))
    fp = sum(int(a == 0 and b == 1) for a, b in zip(y_true, y_pred))
    fn = sum(int(a == 1 and b == 0) for a, b in zip(y_true, y_pred))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    out = {
        "rows": len(y_true), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "alerts": tp + fp, "precision": precision, "recall": recall,
        "f1": f1, "specificity": _safe_div(tn, tn + fp),
        "alert_rate": _safe_div(tp + fp, len(y_true)),
    }
    if amounts is not None:
        if len(amounts) != len(y_true):
            raise ValueError("amounts must have the same length as y_true")
        missed = sum(float(a) for a, y, p in zip(amounts, y_true, y_pred) if y == 1 and p == 0)
        total = sum(float(a) for a, y in zip(amounts, y_true) if y == 1)
        out["missed_fraud_amount"] = missed
        out["missed_fraud_amount_fraction"] = _safe_div(missed, total)
    if y_score is not None:
        if len(y_score) != len(y_true):
            raise ValueError("y_score must have the same length as y_true")
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
            out["average_precision"] = float(average_precision_score(y_true, y_score))
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ImportError:
            out["average_precision"] = None
            out["roc_auc"] = None
    return out

def cost_metrics(*, false_positives, missed_fraud_amount,
                 review_cost_per_fp=None, loss_fraction=None):
    """Expected-cost components; requires explicit assumptions for total cost."""
    fp_cost = None if review_cost_per_fp is None else float(false_positives) * float(review_cost_per_fp)
    fn_cost = None if loss_fraction is None else float(missed_fraud_amount) * float(loss_fraction)
    total = None if fp_cost is None or fn_cost is None else fp_cost + fn_cost
    return {
        "false_positive_review_cost": fp_cost,
        "false_negative_loss_cost": fn_cost,
        "total_cost": total,
        "assumptions": {
            "review_cost_per_fp": review_cost_per_fp,
            "loss_fraction": loss_fraction,
        },
    }

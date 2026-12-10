from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def top_fraction_metrics(
    y_true: Iterable[int], probabilities: Iterable[float], fraction: float
) -> dict[str, float | int]:
    """Evaluate reviewing the highest-risk fraction of transactions."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and no more than 1")
    y = np.asarray(list(y_true), dtype=int)
    scores = np.asarray(list(probabilities), dtype=float)
    if len(y) != len(scores) or len(y) == 0:
        raise ValueError("y_true and probabilities must be non-empty and equal length")
    review_count = max(1, int(np.ceil(len(y) * fraction)))
    selected = np.argsort(-scores, kind="mergesort")[:review_count]
    captured = int(y[selected].sum())
    total_fraud = int(y.sum())
    return {
        "review_rate": float(review_count / len(y)),
        "review_count": review_count,
        "threshold": float(scores[selected[-1]]),
        "precision": float(captured / review_count),
        "recall": float(captured / total_fraud) if total_fraud else 0.0,
        "fraud_capture_rate": float(captured / total_fraud) if total_fraud else 0.0,
        "flagged_fraud_count": captured,
        "flagged_legitimate_count": int(review_count - captured),
    }


def threshold_metrics(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    threshold: float,
    missed_fraud_cost: float = 100.0,
    false_positive_cost: float = 5.0,
    review_cost: float = 1.0,
) -> dict[str, float | int]:
    """Evaluate a decision at a fixed score threshold."""
    y = np.asarray(list(y_true), dtype=int)
    scores = np.asarray(list(probabilities), dtype=float)
    predicted = scores >= threshold
    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    tn = int(((predicted == 0) & (y == 0)).sum())
    flagged = tp + fp
    return {
        "threshold": float(threshold),
        "flagged_count": flagged,
        "review_rate": float(flagged / len(y)),
        "precision": float(tp / flagged) if flagged else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "estimated_cost": float(
            fn * missed_fraud_cost + fp * false_positive_cost + flagged * review_cost
        ),
    }


def operating_report(
    y_true: pd.Series,
    probabilities: np.ndarray,
    fractions: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict[str, object]:
    return {
        "top_fraction": {
            f"top_{int(fraction * 100)}_percent": top_fraction_metrics(
                y_true, probabilities, fraction
            )
            for fraction in fractions
        },
        "thresholds": {
            str(threshold): threshold_metrics(y_true, probabilities, threshold)
            for threshold in (0.10, 0.25, 0.50, 0.75)
        },
    }

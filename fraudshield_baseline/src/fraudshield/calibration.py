from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from .evaluation import threshold_metrics


@dataclass(frozen=True)
class CalibratedEvaluation:
    calibrator: IsotonicRegression
    threshold: float
    validation_brier: float
    test_brier: float
    validation_metrics: dict[str, float | int]
    test_metrics: dict[str, float | int]


def calibrate_and_select_threshold(
    validation_y,
    validation_scores,
    test_y,
    test_scores,
    missed_fraud_cost: float = 100.0,
    false_positive_cost: float = 5.0,
    review_cost: float = 1.0,
) -> CalibratedEvaluation:
    """Calibrate on validation data and select a threshold without using test labels."""
    calibrator = IsotonicRegression(out_of_bounds="clip")
    validation_probabilities = calibrator.fit_transform(validation_scores, validation_y)
    test_probabilities = calibrator.predict(test_scores)

    candidates = np.unique(np.quantile(validation_probabilities, np.linspace(0.01, 0.99, 199)))
    scored = [
        threshold_metrics(
            validation_y,
            validation_probabilities,
            float(threshold),
            missed_fraud_cost,
            false_positive_cost,
            review_cost,
        )
        for threshold in candidates
    ]
    selected = min(scored, key=lambda result: result["estimated_cost"])
    threshold = float(selected["threshold"])
    return CalibratedEvaluation(
        calibrator=calibrator,
        threshold=threshold,
        validation_brier=float(brier_score_loss(validation_y, validation_probabilities)),
        test_brier=float(brier_score_loss(test_y, test_probabilities)),
        validation_metrics=selected,
        test_metrics=threshold_metrics(
            test_y,
            test_probabilities,
            threshold,
            missed_fraud_cost,
            false_positive_cost,
            review_cost,
        ),
    )

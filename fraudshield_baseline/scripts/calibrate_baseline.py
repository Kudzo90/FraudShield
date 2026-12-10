#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from fraudshield.baseline import fit_baseline
from fraudshield.calibration import calibrate_and_select_threshold
from fraudshield.data import chronological_split, load_baseline_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and threshold the FraudShield baseline")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    args = parser.parse_args()

    split = chronological_split(load_baseline_data(args.input_csv))
    result = fit_baseline(split)
    prepared = result.prepared_split
    validation_scores = result.model.predict_proba(prepared.validation[result.features])[:, 1]
    test_scores = result.model.predict_proba(prepared.test[result.features])[:, 1]
    evaluation = calibrate_and_select_threshold(
        prepared.validation["isFraud"].to_numpy(),
        validation_scores,
        prepared.test["isFraud"].to_numpy(),
        test_scores,
    )
    print(
        json.dumps(
            {
                "selected_threshold": evaluation.threshold,
                "validation_brier": evaluation.validation_brier,
                "test_brier": evaluation.test_brier,
                "validation_metrics": evaluation.validation_metrics,
                "test_metrics": evaluation.test_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from fraudshield.data import chronological_split, load_baseline_data
from fraudshield.monitoring import drift_report, performance_by_time
from fraudshield.tree_model import fit_tree_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor the FraudShield champion model")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    args = parser.parse_args()

    split = chronological_split(load_baseline_data(args.input_csv))
    result = fit_tree_model(split, engineer=False)
    prepared = result.prepared_split
    scores = result.model.predict_proba(prepared.test[result.features])[:, 1]
    drift_columns = ["TransactionAmt", "card1", "card2", "addr1", "dist1", "C1", "C13", "D1", "D2"]
    print(
        json.dumps(
            {
                "time_performance": performance_by_time(prepared.test, scores),
                "train_to_test_drift": drift_report(
                    prepared.train, prepared.test, drift_columns
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

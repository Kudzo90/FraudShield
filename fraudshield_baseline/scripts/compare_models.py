#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from fraudshield.baseline import fit_baseline
from fraudshield.data import chronological_split, load_baseline_data
from fraudshield.tree_model import fit_tree_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare FraudShield baseline models")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    args = parser.parse_args()

    split = chronological_split(load_baseline_data(args.input_csv))
    logistic = fit_baseline(split)
    tree = fit_tree_model(split)
    print(
        json.dumps(
            {
                "logistic_regression": {
                    "validation": logistic.validation_metrics,
                    "test": logistic.test_metrics,
                },
                "histogram_gradient_boosting": {
                    "validation": tree.validation_metrics,
                    "test": tree.test_metrics,
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from fraudshield.baseline import fit_baseline
from fraudshield.data import chronological_split, load_baseline_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the FraudShield baseline")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    args = parser.parse_args()

    frame = load_baseline_data(args.input_csv)
    split = chronological_split(
        frame,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    result = fit_baseline(split)
    print(
        json.dumps(
            {
                "rows": {"train": len(split.train), "validation": len(split.validation), "test": len(split.test)},
                "features": result.features,
                "validation_metrics": result.validation_metrics,
                "test_metrics": result.test_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

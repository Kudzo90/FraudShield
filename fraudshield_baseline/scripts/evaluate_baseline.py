#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from fraudshield.baseline import fit_baseline
from fraudshield.data import chronological_split, load_baseline_data
from fraudshield.evaluation import operating_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FraudShield operating metrics")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    args = parser.parse_args()

    split = chronological_split(load_baseline_data(args.input_csv))
    result = fit_baseline(split)
    prepared = result.prepared_split
    probabilities = result.model.predict_proba(prepared.test[result.features])[:, 1]
    print(json.dumps(operating_report(prepared.test["isFraud"], probabilities), indent=2))


if __name__ == "__main__":
    main()

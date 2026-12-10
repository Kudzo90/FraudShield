#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from fraudshield.data import chronological_split, load_baseline_data
from fraudshield.error_analysis import segment_report
from fraudshield.tree_model import fit_tree_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze FraudShield tree-model segments")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    args = parser.parse_args()

    split = chronological_split(load_baseline_data(args.input_csv))
    result = fit_tree_model(split)
    prepared = result.prepared_split
    probabilities = result.model.predict_proba(prepared.test[result.features])[:, 1]
    print(
        json.dumps(
            {
                "by_transaction_amount": segment_report(
                    prepared.test, probabilities, "TransactionAmt"
                ),
                "by_transaction_time": segment_report(
                    prepared.test, probabilities, "TransactionDT"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

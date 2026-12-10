#!/usr/bin/env python3
from __future__ import annotations

import argparse

from fraudshield.audit import audit_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile FraudShield transaction data")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    parser.add_argument("output_json", help="Path for the generated quality report")
    args = parser.parse_args()

    profile = audit_file(args.input_csv, args.output_json)
    print(f"Rows: {profile['rows']}")
    print(f"Columns: {profile['columns']}")
    print(f"Fraud rate: {profile['fraud_rate']:.4%}")
    print(f"Duplicate rows: {profile['duplicate_rows']}")
    print(f"Quality report: {args.output_json}")


if __name__ == "__main__":
    main()

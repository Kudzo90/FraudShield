from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .data import load_transaction_data


def profile_transactions(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a JSON-serializable quality profile for a transaction table."""
    if "isFraud" not in frame or "TransactionDT" not in frame:
        raise ValueError("Frame must contain TransactionDT and isFraud")

    fraud_counts = frame["isFraud"].value_counts(dropna=False).to_dict()
    missing = frame.isna().sum().sort_values(ascending=False)
    numeric_summary = frame.select_dtypes(include="number").describe().round(4).to_dict()

    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": list(frame.columns),
        "duplicate_rows": int(frame.duplicated().sum()),
        "fraud_counts": {str(key): int(value) for key, value in fraud_counts.items()},
        "fraud_rate": float(frame["isFraud"].mean()),
        "missing_columns": {
            str(column): int(count) for column, count in missing.items() if count > 0
        },
        "transaction_dt_min": float(frame["TransactionDT"].min()),
        "transaction_dt_max": float(frame["TransactionDT"].max()),
        "numeric_summary": numeric_summary,
    }


def audit_file(input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Profile a CSV and save the result as formatted JSON."""
    profile = profile_transactions(load_transaction_data(input_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile

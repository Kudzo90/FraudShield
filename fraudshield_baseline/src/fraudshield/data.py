from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


# Compact first-pass feature set so the baseline runs on ordinary laptops.
BASELINE_COLUMNS = [
    "TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
    "card1", "card2", "card3", "card5", "addr1", "addr2",
    "dist1", "dist2", "C1", "C2", "C13", "D1", "D2", "V1", "V2",
]


def load_transaction_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the transaction table without creating features."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Transaction file not found: {path}")

    frame = pd.read_csv(path)
    return _validate_transaction_frame(frame)


def load_baseline_data(path: str | Path) -> pd.DataFrame:
    """Load only compact, transaction-time columns for the laptop baseline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Transaction file not found: {path}")
    try:
        frame = pd.read_csv(path, usecols=BASELINE_COLUMNS, low_memory=True)
    except ValueError as error:
        raise ValueError(
            "The CSV does not contain the expected IEEE-CIS transaction columns"
        ) from error
    return _validate_transaction_frame(frame)


def _validate_transaction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"TransactionDT", "isFraud"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Transaction table is empty")
    if frame["TransactionDT"].isna().any():
        raise ValueError("TransactionDT contains missing values")
    if not set(frame["isFraud"].dropna().unique()).issubset({0, 1}):
        raise ValueError("isFraud must contain only 0 and 1")
    return frame


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> TimeSplit:
    """Split rows in time order; no later row can enter an earlier split."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must leave test data")

    ordered = frame.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_fraction)
    validation_end = int(n_rows * (train_fraction + validation_fraction))
    if min(train_end, validation_end - train_end, n_rows - validation_end) < 1:
        raise ValueError("Fractions create an empty split")
    return TimeSplit(
        train=ordered.iloc[:train_end].copy(),
        validation=ordered.iloc[train_end:validation_end].copy(),
        test=ordered.iloc[validation_end:].copy(),
    )


def numeric_features(frame: pd.DataFrame) -> list[str]:
    """Return safe baseline predictors, excluding target and time/index columns."""
    excluded = {"isFraud", "TransactionID", "TransactionDT"}
    return [
        column
        for column in frame.select_dtypes(include="number").columns
        if column not in excluded
    ]

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TimeSplit


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create transaction-time features without looking across rows or into labels."""
    engineered = frame.copy()
    if "TransactionAmt" in engineered:
        engineered["TransactionAmtLog"] = np.log1p(engineered["TransactionAmt"].clip(lower=0))
    if "TransactionDT" in engineered:
        seconds_per_day = 24 * 60 * 60
        engineered["TransactionHour"] = (engineered["TransactionDT"] % seconds_per_day) // 3600
        engineered["TransactionDay"] = engineered["TransactionDT"] // seconds_per_day
    signal_columns = [
        column
        for column in engineered.columns
        if column.startswith(("C", "D", "V")) or column in {"TransactionAmt", "dist1", "dist2"}
    ]
    if signal_columns:
        engineered["FeatureMissingCount"] = engineered[signal_columns].isna().sum(axis=1)
    return engineered


def engineer_split(split: TimeSplit) -> TimeSplit:
    return TimeSplit(
        train=engineer_features(split.train),
        validation=engineer_features(split.validation),
        test=engineer_features(split.test),
    )

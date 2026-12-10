from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def performance_by_time(
    frame: pd.DataFrame, probabilities: np.ndarray, bins: int = 6
) -> list[dict[str, float | int | str]]:
    """Report fraud prevalence and ranking performance across time slices."""
    work = frame[["TransactionDT", "isFraud"]].copy()
    work["probability"] = probabilities
    work["time_slice"] = pd.qcut(work["TransactionDT"], q=bins, duplicates="drop")
    report = []
    for time_slice, group in work.groupby("time_slice", observed=True):
        report.append(
            {
                "time_slice": str(time_slice),
                "rows": int(len(group)),
                "fraud_rate": float(group["isFraud"].mean()),
                "pr_auc": float(average_precision_score(group["isFraud"], group["probability"])),
                "roc_auc": float(roc_auc_score(group["isFraud"], group["probability"])),
            }
        )
    return report


def population_stability_index(
    reference: pd.Series, current: pd.Series, bins: int = 10
) -> float:
    """Calculate PSI using reference quantile bins."""
    reference = reference.dropna().astype(float)
    current = current.dropna().astype(float)
    if reference.empty or current.empty:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)
    reference_share = np.maximum(reference_counts / len(reference), 1e-6)
    current_share = np.maximum(current_counts / len(current), 1e-6)
    return float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]
) -> list[dict[str, float | str]]:
    report = []
    for column in columns:
        report.append(
            {
                "feature": column,
                "psi": population_stability_index(reference[column], current[column]),
                "reference_missing_rate": float(reference[column].isna().mean()),
                "current_missing_rate": float(current[column].isna().mean()),
                "missing_rate_delta": float(
                    current[column].isna().mean() - reference[column].isna().mean()
                ),
            }
        )
    return report

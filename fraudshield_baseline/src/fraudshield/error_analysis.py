from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def segment_report(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    column: str,
    bins: int = 5,
) -> list[dict[str, float | int | str]]:
    """Report fraud rate and ranking metrics across quantile segments."""
    if column not in frame:
        raise ValueError(f"Unknown segment column: {column}")
    work = frame[[column, "isFraud"]].copy()
    work["probability"] = probabilities
    work["segment"] = pd.qcut(work[column], q=bins, duplicates="drop")
    report = []
    for segment, group in work.groupby("segment", observed=True):
        if group["isFraud"].nunique() < 2:
            pr_auc = float("nan")
            roc_auc = float("nan")
        else:
            pr_auc = float(average_precision_score(group["isFraud"], group["probability"]))
            roc_auc = float(roc_auc_score(group["isFraud"], group["probability"]))
        report.append(
            {
                "segment": str(segment),
                "rows": int(len(group)),
                "fraud_rate": float(group["isFraud"].mean()),
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
            }
        )
    return report

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TimeSplit, numeric_features
from .features import engineer_split


@dataclass
class BaselineResult:
    model: Pipeline
    features: list[str]
    prepared_split: TimeSplit
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]


def build_baseline(features: list[str]) -> Pipeline:
    """Build preprocessing and model as one fitted-artifact pipeline."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                features,
            )
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=500)),
        ]
    )


def _metrics(y_true: pd.Series, probabilities) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def fit_baseline(split: TimeSplit) -> BaselineResult:
    """Fit only on train; evaluate validation and test without refitting."""
    split = engineer_split(split)
    features = numeric_features(split.train)
    if not features:
        raise ValueError("No numeric predictor columns found")

    model = build_baseline(features)
    model.fit(split.train[features], split.train["isFraud"])
    validation_probabilities = model.predict_proba(split.validation[features])[:, 1]
    test_probabilities = model.predict_proba(split.test[features])[:, 1]
    return BaselineResult(
        model=model,
        features=features,
        prepared_split=split,
        validation_metrics=_metrics(split.validation["isFraud"], validation_probabilities),
        test_metrics=_metrics(split.test["isFraud"], test_probabilities),
    )

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .baseline import _metrics
from .data import TimeSplit, numeric_features
from .features import engineer_split


@dataclass
class TreeResult:
    model: Pipeline
    features: list[str]
    prepared_split: TimeSplit
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]


def build_tree_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=180,
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )


def fit_tree_model(split: TimeSplit, engineer: bool = False) -> TreeResult:
    """Fit a nonlinear model on train and evaluate later periods."""
    if engineer:
        split = engineer_split(split)
    features = numeric_features(split.train)
    model = build_tree_model()
    weights = split.train["isFraud"].map({0: 1.0, 1: 10.0}).to_numpy()
    model.fit(split.train[features], split.train["isFraud"], classifier__sample_weight=weights)
    validation_probabilities = model.predict_proba(split.validation[features])[:, 1]
    test_probabilities = model.predict_proba(split.test[features])[:, 1]
    return TreeResult(
        model=model,
        features=features,
        prepared_split=split,
        validation_metrics=_metrics(split.validation["isFraud"], validation_probabilities),
        test_metrics=_metrics(split.test["isFraud"], test_probabilities),
    )

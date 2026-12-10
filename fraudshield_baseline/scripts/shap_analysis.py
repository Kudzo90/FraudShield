#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import numpy as np
import shap

from fraudshield.data import chronological_split, load_baseline_data
from fraudshield.tree_model import fit_tree_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain the FraudShield champion tree model")
    parser.add_argument("input_csv", help="Path to train_transaction.csv")
    parser.add_argument("--sample-size", type=int, default=500)
    args = parser.parse_args()

    split = chronological_split(load_baseline_data(args.input_csv))
    result = fit_tree_model(split, engineer=False)
    prepared = result.prepared_split
    sample = prepared.test[result.features].head(args.sample_size)
    transformed = result.model.named_steps["imputer"].transform(sample)
    classifier = result.model.named_steps["classifier"]
    feature_names = result.model.named_steps["imputer"].get_feature_names_out(result.features)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-mean_abs)
    global_importance = [
        {"feature": str(feature_names[index]), "mean_abs_shap": float(mean_abs[index])}
        for index in order[:20]
    ]

    local_explanations = []
    for row_index in range(min(5, len(sample))):
        local_order = np.argsort(-np.abs(shap_values[row_index]))[:5]
        local_explanations.append(
            {
                "test_row": int(row_index),
                "model_score": float(result.model.predict_proba(sample.iloc[[row_index]])[0, 1]),
                "top_reasons": [
                    {
                        "feature": str(feature_names[index]),
                        "shap_value": float(shap_values[row_index, index]),
                        "direction": "increases_fraud_score"
                        if shap_values[row_index, index] > 0
                        else "decreases_fraud_score",
                    }
                    for index in local_order
                ],
            }
        )

    print(json.dumps({"global_importance": global_importance, "local_explanations": local_explanations}, indent=2))


if __name__ == "__main__":
    main()

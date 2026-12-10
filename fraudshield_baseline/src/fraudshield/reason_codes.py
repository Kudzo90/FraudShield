from __future__ import annotations

import re
from typing import Iterable


def _feature_description(feature: str) -> str:
    if feature.startswith("missingindicator_"):
        return "Missingness in an input field"
    if feature == "TransactionAmt":
        return "Transaction amount"
    if feature.startswith("card"):
        return "An anonymized card-related attribute"
    if feature.startswith("addr"):
        return "An anonymized address-related attribute"
    if feature.startswith("dist"):
        return "An anonymized distance-related attribute"
    if re.match(r"^C\d+$", feature):
        return "An anonymized count-style signal"
    if re.match(r"^D\d+$", feature):
        return "An anonymized time-delta signal"
    if re.match(r"^V\d+$", feature):
        return "An anonymized engineered Vesta signal"
    return f"Input feature {feature}"


def reason_codes(feature_names: Iterable[str], shap_values, top_n: int = 5):
    """Convert model contributions into cautious investigator-facing wording."""
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda pair: abs(float(pair[1])), reverse=True)
    reasons = []
    for feature, value in pairs[:top_n]:
        value = float(value)
        direction = "increased" if value > 0 else "decreased"
        description = _feature_description(str(feature))
        reasons.append(
            {
                "feature": str(feature),
                "description": description,
                "direction": direction,
                "shap_value": value,
                "message": f"{description} {direction} the model fraud score.",
            }
        )
    return reasons

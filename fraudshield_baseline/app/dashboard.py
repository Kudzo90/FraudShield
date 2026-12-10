from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
import streamlit as st

from fraudshield.data import chronological_split, load_baseline_data
from fraudshield.copilot import build_case_context, generate_case_summary, mask_card_identifier
from fraudshield.reason_codes import reason_codes
from fraudshield.tree_model import fit_tree_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "train_transaction.csv"


@st.cache_resource(show_spinner="Training champion fraud model...")
def load_model():
    split = chronological_split(load_baseline_data(DATA_PATH))
    result = fit_tree_model(split, engineer=False)
    return result.model, result.features, result.prepared_split.test


def explain_transaction(model, features: list[str], row: pd.DataFrame):
    transformed = model.named_steps["imputer"].transform(row[features])
    classifier = model.named_steps["classifier"]
    names = model.named_steps["imputer"].get_feature_names_out(features)
    values = shap.TreeExplainer(classifier).shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return reason_codes(names, values[0], top_n=5)


st.set_page_config(page_title="FraudShield Investigator", layout="wide")
st.title("FraudShield Investigator Console")
st.caption("Champion model: cost-sensitive tree model using the raw compact feature set.")

if not DATA_PATH.exists():
    st.error(f"Dataset not found at {DATA_PATH}")
    st.stop()

model, features, test_transactions = load_model()
scores = model.predict_proba(test_transactions[features])[:, 1]

left, right = st.columns([1, 2])
with left:
    st.subheader("Investigation queue")
    review_rate = st.slider("Review queue size (%)", 1, 20, 5)
    queue_size = max(1, int(len(scores) * review_rate / 100))
    queue_indices = np.argsort(-scores)[:queue_size]
    selected = st.selectbox("Transaction row", queue_indices.tolist())

with right:
    st.subheader("Portfolio overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Transactions", f"{len(scores):,}")
    m2.metric("Queue size", f"{queue_size:,}")
    m3.metric("Highest model risk score", f"{scores.max():.3f}")

row = test_transactions.iloc[[selected]]
score = float(scores[selected])
st.divider()
st.subheader(f"Transaction {int(row['TransactionID'].iloc[0])}")
c1, c2, c3 = st.columns(3)
c1.metric("Model risk score", f"{score:.3f}")
c2.metric("Transaction amount", f"${row['TransactionAmt'].iloc[0]:,.2f}")
c3.metric("Recommended action", "Review" if score >= 0.05 else "Approve")

st.subheader("Analyst-safe reason codes")
reasons = explain_transaction(model, features, row)
for reason in reasons:
    icon = "🔴" if reason["direction"] == "increased" else "🟢"
    st.write(f"{icon} {reason['message']}")

st.subheader("Investigator Copilot")
st.caption("The copilot summarizes model evidence; it does not determine whether fraud occurred.")
if st.button("Generate case summary"):
    context = build_case_context(row.iloc[0].to_dict(), score, "Review" if score >= 0.05 else "Approve", reasons)
    st.info(generate_case_summary(context))

with st.expander("Raw model inputs"):
    display_inputs = row[features].copy()
    for field in {"card1", "card2", "card3", "card5"}.intersection(display_inputs.columns):
        display_inputs[field] = display_inputs[field].map(mask_card_identifier)
    st.dataframe(display_inputs.T, use_container_width=True)

st.caption("Reason codes describe model contribution, not proof of fraud or customer intent.")

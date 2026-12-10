# FraudShield baseline pipeline

This implementation slice provides a leakage-safe data loader, chronological train/validation/test split, and a class-weighted logistic-regression baseline.

FraudShield is an educational, portfolio-grade fraud-risk system demonstrating data validation, leakage-safe modeling, cost-sensitive decisions, explainability, monitoring, and an investigator dashboard. It's an explainable fraud-risk modelling and investigator-copilot project, rather than a full banking case-management system

## Installation

Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

The dataset is intentionally excluded from Git. Keep `train_transaction.csv` under `data/raw/` locally, but never commit it to the repository.

It also includes a data-quality audit for schema, missingness, duplicates, fraud prevalence, and temporal coverage.

## Run tests

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Run a data audit

```bash
PYTHONPATH=src python3 scripts/audit_data.py \
  /path/to/train_transaction.csv \
  reports/transaction_quality.json
```

## Run the baseline

```bash
PYTHONPATH=src python3 scripts/run_baseline.py /path/to/train_transaction.csv
```

The command reads a compact set of transaction-time columns rather than expanding all 394 columns in memory. It sorts by `TransactionDT`, fits only on the earliest 70% of rows, uses the next 15% for validation, and evaluates the final 15% as an untouched test period.

## Evaluate operating metrics

```bash
PYTHONPATH=src python3 scripts/evaluate_baseline.py data/raw/train_transaction.csv
```

This reports precision, recall, and fraud capture when reviewing the highest-risk 1%, 2%, and 5% of transactions, plus metrics at fixed score thresholds.

## Calibrate scores and select a threshold

```bash
PYTHONPATH=src python3 scripts/calibrate_baseline.py data/raw/train_transaction.csv
```

Calibration is fitted on the validation period. The threshold is selected using validation cost and then evaluated once on the untouched test period.

## Compare against a nonlinear model

```bash
PYTHONPATH=src python3 scripts/compare_models.py data/raw/train_transaction.csv
```

This compares the logistic baseline with histogram gradient boosting using the same time split and compact feature set.

Both models now add row-local features for log transaction amount, transaction hour/day, and missing-value count. These features use only information available on the transaction itself.

## Explain the champion model with SHAP

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/fraudshield-mpl \
  python3 scripts/shap_analysis.py data/raw/train_transaction.csv
```

The SHAP script intentionally explains the previous non-engineered tree model, which is the current champion under the selected cost assumptions. It reports global feature importance and local reasons for five test transactions.

## Launch the investigator dashboard

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/fraudshield-mpl \
  streamlit run app/dashboard.py
```

The dashboard reads the local transaction file, trains the champion model, ranks a review queue, and displays cautious analyst-facing reason codes for a selected transaction.

The optional Investigator Copilot uses Groq when `GROQ_API_KEY` is configured and falls back to a deterministic local summary when it is not. Set the key only in your shell or a local secrets manager; never commit it.

To enable the Groq-backed summary:

```bash
export GROQ_API_KEY="your-key"
export FRAUDSHIELD_GROQ_MODEL="openai/gpt-oss-120b"  # optional
PYTHONPATH=src streamlit run app/dashboard.py
```

## Portfolio materials

- [Architecture](docs/ARCHITECTURE.md)
- [Results summary](docs/RESULTS_SUMMARY.md)
- [Model card](docs/MODEL_CARD.md)
- [Demo script](docs/DEMO_SCRIPT.md)

## Run monitoring

```bash
PYTHONPATH=src python3 scripts/monitor_model.py data/raw/train_transaction.csv
```

This reports performance across time slices and train-to-test distribution drift for selected numeric features. See `docs/MODEL_CARD.md` for intended use and limitations.

To calibrate the tree model and select its operating threshold:

```bash
PYTHONPATH=src python3 scripts/calibrate_tree.py data/raw/train_transaction.csv
```

## Run error analysis

```bash
PYTHONPATH=src python3 scripts/error_analysis.py data/raw/train_transaction.csv
```

This compares fraud prevalence and ranking performance across transaction-amount and time segments.

## Design choices

- `TransactionDT` controls the split but is not used as a predictor.
- `TransactionID` is excluded as an identifier.
- Imputation and scaling are fitted inside a scikit-learn pipeline on training data only.
- The model is fitted on the training split, with validation and test used only for evaluation.
- PR-AUC is emphasized because fraud is a rare positive class.

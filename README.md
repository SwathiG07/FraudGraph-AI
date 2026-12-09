# FraudGraph AI

FraudGraph AI is planned as a decision-support platform for analysing financial
transactions, identifying risk patterns, and supporting human investigation. It
will not autonomously block transactions or declare a person guilty of fraud.

## Current status

Phases 0–4 are complete. The project includes a lightweight Python foundation,
CSV ingestion and profiling, leakage-aware preprocessing, causal transaction
features, and a validation-driven classification model comparison engine. An API
server, dashboard, and external services are not included. Later phases require
explicit approval before work begins.

## Requirements

- Python 3.11 or newer
- Git (recommended for version control)
- scikit-learn, NumPy, and joblib (preprocessing pipelines, arrays, and fitted-artifact persistence)
- Optional Optuna extra for hyperparameter search (`pip install -e ".[tuning]"`)
- Optional SHAP extra for model explanations (`pip install -e ".[explainability]"`)
- No additional runtime dependencies for ingestion or transaction features

The development machine currently has Python 3.11, 3.12, and 3.14 available.
Use Python 3.11 as the project baseline. Python 3.14 has not been separately
validated with future ML libraries.

## Run on Windows PowerShell

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python main.py
```

With no arguments, the application prints a JSON process-health response. To
validate and profile a local CSV file without changing it:

```powershell
python main.py profile-csv .\path\to\transactions.csv
python main.py profile-csv .\path\to\transactions.csv --target is_fraud
python main.py profile-csv .\path\to\transactions.csv --target is_fraud --json
python main.py profile-csv .\path\to\transactions.csv --max-file-size-mb 10 --max-rows 250000 --max-columns 100
```

Only CSV files are currently supported. The loader applies configurable byte,
row, and column limits; validates UTF-8, headers, quoting, and row widths; and
does not write to the input file. Ingestion and profiling are also available as
Python functions from `fraudgraph.ingestion`.

To install optional development tools when package installation is available:

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
```

The `.env.example` file documents supported local configuration. `.env` is
ignored by Git; set `FRAUDGRAPH_LOG_LEVEL` in the PowerShell environment to
configure logging (`DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`). No dotenv
loader is included.

## Dataset intelligence

The profiler detects numerical, categorical, datetime, and unknown columns. It
reports missing values, exact duplicate rows and columns, constants,
high-cardinality signals, numeric summaries and IQR outliers, categorical
frequencies, and possible identifier or target columns. A target is only
analysed when explicitly selected with `--target`; class counts and imbalance
are reported for low-cardinality targets.

The quality score is a transparent heuristic: it starts at 100 and subtracts
up to 40 points for missing cells, 20 for duplicate rows, 20 for constant
columns, and 20 for high-cardinality columns. Each component scales with the
corresponding share and is capped at its stated maximum. Empty datasets score 0.
It is a triage aid, not a universal measure of dataset fitness.

Leakage results separate **detected issues**, currently exact copies of a
selected target, from **heuristic warnings** based on names such as `post_event`
or `chargeback_date`. Name-based warnings do not prove leakage. The profiler
cannot establish when a field became available, and users must review
prediction-time availability.

## Preprocessing and feature engineering

Preprocessing uses a scikit-learn `ColumnTransformer` pipeline with configurable
numeric imputation and scaling, categorical imputation and one-hot encoding,
unknown-category handling, training-only constant filtering, optional variance
filtering, and explicit include/exclude feature settings. Categorical encoding
groups infrequent values when the configured category cap is reached and ignores
categories not seen during fit.

`prepare_dataset` creates non-empty train, validation, and test partitions.
`auto` stratifies low-cardinality classification targets and uses a random split
for other targets. Choose `chronological` with an explicit timestamp column when
ordered evaluation is appropriate. All learned feature types, imputers, scales,
category vocabularies, and feature filters are fit on training indices only.
Validation and test rows are transformed by that already-fitted pipeline. The
manifest records configuration, feature types, dropped-feature reasons, output
feature names, and training indices. The fitted pipeline can be saved and loaded
for inference; only load joblib artifacts from trusted sources.

Class imbalance handling is opt-in. `balanced_class_weight` returns weights
calculated from training labels only; this phase does not resample data or apply
SMOTE.

Example preprocessing call:

```python
from fraudgraph.ingestion import load_csv
from fraudgraph.preprocessing import (
    PreprocessingConfig,
    SplitConfig,
    prepare_dataset,
    FittedPreprocessor,
)

dataset = load_csv("transactions.csv")
prepared = prepare_dataset(
    dataset,
    target_column="label",  # choose the dataset's actual target column
    preprocessing_config=PreprocessingConfig(
        numerical_imputation="median",
        numerical_scaling="standard",
        categorical_imputation="most_frequent",
        imbalance_strategy="balanced_class_weight",
    ),
    split_config=SplitConfig(strategy="auto"),
)
prepared.fitted_preprocessor.save("artifacts/preprocessor.joblib")
```

For time-ordered validation, pass `SplitConfig(strategy="chronological",
timestamp_column="created_at")`. At inference, load the artifact and transform a
CSV with the same required input features:

```python
from fraudgraph.ingestion import load_csv
from fraudgraph.preprocessing import FittedPreprocessor

processor = FittedPreprocessor.load("artifacts/preprocessor.joblib")
inference_features = processor.transform(load_csv("new_transactions.csv"))
```

Transaction history features are a separate function. Select the account,
timestamp, and optional amount columns explicitly. It returns row-aligned
features without changing the source dataset:

```python
from fraudgraph.features import TransactionFeatureConfig, engineer_transaction_features

history = engineer_transaction_features(
    dataset,
    TransactionFeatureConfig(
        account_column="sender_account",
        timestamp_column="transaction_time",
        amount_column="amount",
    ),
)
```

Available history measures include prior transaction counts and frequency,
time since the previous transaction, cumulative account amount mean and
deviation, and rolling counts and amount averages over configured trailing day
windows. Each row uses only strictly earlier transactions; rows at the same
timestamp do not contribute to one another. This assumes account, timestamp,
and selected amount values are known at prediction time. Missing accounts receive
null history features; missing or invalid amounts are excluded from amount
averages and reported in feature metadata.

## Automated classification (Phase 3)

`train_and_compare` accepts the Phase 2 `PreprocessedData` object. Candidate
classifiers are logistic regression, random forest, Extra Trees, and
HistGradientBoosting. The defaults are deliberately small and single-process.
Models fit on the training partition; candidate choice, optional threshold
selection, and Optuna search use validation only. After the winner is fixed, its
metrics are calculated on the untouched test partition once. The default
selection metric is average precision, which is useful for imbalanced binary
labels. Undefined ROC-AUC and average precision on single-class partitions are
reported as `null`.

Binary thresholds can use the default 0.5, maximize validation F1 or F2, minimize
false-positive rate while meeting minimum validation recall, or minimize a
configured validation error cost. Threshold policies are business choices and
need operational review. For multiclass classification, only the default
argmax decision is supported. Class weights are used only when explicitly
requested during Phase 2 preprocessing and are learned from training labels.
Sparse one-hot data skip HistGradientBoosting rather than being densified.

Basic CLI run (replace `label` with the selected target column):

```powershell
python main.py train-automl .\transactions.csv --target label --artifacts .\artifacts\run-001
python main.py train-automl .\transactions.csv --target label --models logistic_regression extra_trees --threshold max_f2
python main.py train-automl .\transactions.csv --target label --split chronological --timestamp-column created_at
```

Optuna is optional and never imported during ordinary training. Install its
extra and opt into a bounded search explicitly:

```powershell
python -m pip install -e ".[tuning]"
python main.py train-automl .\transactions.csv --target label --trials 10
```

The output directory contains `model_bundle.joblib` (the estimator, fitted
Phase 2 preprocessor, decision threshold, metrics, and package versions) and
`results.json` (candidate validation results, selected-model test results, and
feature metadata). Load joblib files only from trusted sources. Raw CSV-shaped
inference uses the saved transform and never fits new preprocessing state:

```python
from fraudgraph.automl import load_model_bundle
from fraudgraph.ingestion import load_csv

bundle = load_model_bundle("artifacts/run-001")
predictions = bundle.predict(load_csv("new_transactions.csv"))
```

The classifier phase handles supervised classification only. It does not
download datasets, train graph models, deploy models, or claim operational
fraud detection quality. Chronological split validity depends on the chosen
timestamp and intended prediction horizon; the engine cannot infer whether
features were actually available at decision time. Validation and test
partitions can contain only one class on small or highly imbalanced datasets,
so some ranking metrics may be undefined. Hyperparameter search is opt-in,
limited to 1,000 trials, and uses no untouched-test observations.

## Explainability and diagnostics (Phase 4)

The `fraudgraph.explainability` package consumes the saved Phase 3 `ModelBundle`.
It calls the existing fitted preprocessor for raw inputs and never fits or
re-trains it. Install SHAP only when you request SHAP output:

```powershell
python -m pip install -e ".[explainability]"
python main.py explain-local .\artifacts\run-001 .\transactions.csv --background .\training_rows.csv --row-index 0 --background-size 40
python main.py explain-global .\artifacts\run-001 .\transactions.csv --background .\training_rows.csv --max-samples 50
python main.py diagnose-model .\artifacts\run-001 .\heldout.csv --target label --partition test
```

Local SHAP output includes the raw model probability, stored decision threshold,
predicted class, transformed feature names and values, contribution direction,
and baseline with its output scale. Tree models use TreeExplainer, Logistic
Regression uses LinearExplainer. SHAP currently reports HistGradientBoosting as
unsupported rather than generating a model-agnostic explanation that could be
expensive or unreliable. Validation permutation importance remains available
for that model. One-hot
contributions remain available by encoded feature and global importance can
also group them back to the source column. Contributions describe model
attribution and do not establish causation. Logistic contributions are on the
log-odds scale; tree contributions are on the probability scale.

Validation permutation importance operates on Phase 2's already transformed
validation matrix and never reads test labels or alters the estimator. It uses
Average Precision by default and is bounded by repeat and feature limits. The
API accepts `PreprocessedData`, so callers should retain the prepared validation
object from the initial training workflow; Phase 3 artifacts intentionally do
not archive raw customer data or train/validation matrices.

`diagnose_partition` reports a named Phase 2 partition, while
`diagnose_raw_dataset` evaluates a supplied labeled CSV through the saved
preprocessor and requires the caller to identify its partition. Reports include
confusion values, precision-recall and ROC curve points where defined,
threshold metrics, calibration points and Brier score, probability summaries,
and false-positive/false-negative rows. Error grouping is descriptive; groups
with few rows are unstable. Single-class partitions omit undefined ranking
curves and metrics. Calibration describes this evaluation sample and does not
guarantee real-world fraud probabilities. Correlated features can divide or
mask permutation importance. SHAP explanation input and background datasets
must be selected deliberately; background partition names are recorded and
default to `unspecified` unless the caller sets them.

## Test

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check fraudgraph tests main.py
```

## Current layout

```text
FraudGraph-AI/
├── fraudgraph/
│   ├── __init__.py
│   ├── config.py
│   ├── health.py
│   ├── features/
│   │   └── transactions.py
│   └── ingestion/
│       ├── __init__.py
│       ├── csv_loader.py
│       ├── errors.py
│       ├── profiler.py
│       ├── report.py
│       └── schemas.py
│   └── preprocessing/
│       ├── config.py
│       ├── errors.py
│       ├── pipeline.py
│       ├── schemas.py
│       └── splitting.py
│   └── automl/
│       ├── artifacts.py
│       ├── config.py
│       ├── evaluation.py
│       ├── model.py
│       ├── registry.py
│       ├── thresholds.py
│       ├── trainer.py
│       └── tuning.py
│   └── explainability/
│       ├── config.py
│       ├── diagnostics.py
│       ├── errors.py
│       ├── permutation.py
│       ├── schemas.py
│       └── shap_explanations.py
├── tests/
│   ├── test_health.py
│   ├── features/
│   │   └── test_transactions.py
│   ├── ingestion/
│   │   └── test_ingestion.py
│   └── preprocessing/
│       └── test_preprocessing.py
│   └── automl/
│       └── test_automl.py
│   └── explainability/
│       └── test_explainability.py
├── .env.example
├── .gitignore
├── main.py
├── pyproject.toml
└── README.md
```

The layout stays small and adds domain-specific modules as their phases begin,
avoiding empty directories and placeholder features.

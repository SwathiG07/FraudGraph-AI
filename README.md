# FraudGraph AI

FraudGraph AI is planned as a decision-support platform for analysing financial
transactions, identifying risk patterns, and supporting human investigation. It
will not autonomously block transactions or declare a person guilty of fraud.

## Current status

Phases 0–6 are complete. Phase 7 Stage B2.2 and Stage B3 Checkpoint 2 are
approved. Stage B3 Checkpoint 3 is currently under review. The project includes
a lightweight Python foundation, CSV ingestion and profiling, leakage-aware
preprocessing, causal transaction features, a validation-driven classification
model comparison engine, model explanations and diagnostics, and typed
transaction relationship graphs. An API server, dashboard, and external
services are not included. Later phases require explicit approval before work
begins.

## Requirements

- Python 3.11 or newer
- Git (recommended for version control)
- scikit-learn, NumPy, and joblib (preprocessing pipelines, arrays, and fitted-artifact persistence)
- NetworkX (typed transaction relationship graphs)
- Optional Optuna extra for hyperparameter search (`pip install -e ".[tuning]"`)
- Optional SHAP extra for model explanations (`pip install -e ".[explainability]"`)
- Optional CrewAI extra for explicit agentic evidence review (`pip install -e ".[agents]"`)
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

## Phase 7 agentic investigation (optional)

The default workflow remains deterministic and offline. CrewAI is an optional
extra and is imported only when the explicitly enabled agentic runner is called.
Install the pinned optional version with:

```powershell
python -m pip install -e ".[agents]"
$env:CREWAI_TRACING_ENABLED = "false"
$env:PYTHONIOENCODING = "utf-8"
```

Set a provider/model identifier and the provider's credential in the process
environment. The application does not load `.env`; `.env.example` contains only
configuration guidance. For example, set `FRAUDGRAPH_AGENT_MODEL` to a valid
`provider/model` identifier and configure the provider's required credential
separately using the provider's secure credential mechanism.

The agentic API first executes only the Phase 1–6 analyses explicitly selected
in an `AnalysisPlan`, validates their deterministic evidence, and assembles the
same deterministic findings and numeric report. Specialists can read only the
sanitized evidence IDs allowed for their role. The lead receives only specialist
observations that passed the closed-code validator and can only prioritize
those exact observations. The LLM does not receive raw transactions or source
rows and cannot add metrics, findings, evidence references, or free-form factual
claims. Agent review data is returned separately from deterministic report
findings. If dependencies, provider setup, execution, or validation fail, the
complete agent review is discarded and the deterministic report is returned
with a fallback status. Every report requires human review and never determines
fraud or blocks a transaction.

Example Python call (choose the actual target and mappings for the dataset):

```python
from fraudgraph.ingestion import load_csv
from fraudgraph.orchestration import (
    AnalysisPlan,
    AgenticConfig,
    InvestigationRequest,
    run_agentic_investigation,
)

dataset = load_csv("transactions.csv")
request = InvestigationRequest(
    dataset,
    target_column="label",
    requested_mode="agentic",
)
result = run_agentic_investigation(
    request,
    AnalysisPlan(run_profile=True),
    agentic_config=AgenticConfig.from_environment(enabled=True),
)
print(result.to_dict())
```

Setting `enabled=True` is required; without it, the API returns deterministic
results without importing CrewAI. The model identifier can also be passed
directly with `AgenticConfig(enabled=True, model="provider/model")`. CrewAI
requires provider credentials only when an LLM call is attempted. Agent calls
can incur provider costs and send the bounded sanitized evidence summaries to
that provider. Sanitization is defense in depth and cannot guarantee detection
of arbitrary sensitive text, so use only data and providers approved for this
processing.

The Flow runner is available as an explicit alternative that coordinates the
same deterministic baseline, specialists, and lead review using CrewAI 1.15.51
Flows. It returns the same `AgenticInvestigationResult` contract and applies the
same atomic fallback. Use `run_flow_investigation()` with the same request,
analysis plan, and agentic configuration. It does not change the default offline
workflow or make provider calls unless agentic review is enabled and invoked.

```python
from fraudgraph.orchestration import run_flow_investigation

flow_result = run_flow_investigation(
    request,
    AnalysisPlan(run_profile=True),
    agentic_config=AgenticConfig.from_environment(enabled=True),
)
print(flow_result.to_dict())
```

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

## Graph intelligence (Phase 5)

The `fraudgraph.graph` package builds an undirected heterogeneous NetworkX graph
from explicitly mapped CSV columns. Nodes are `account`, `device`, `merchant`,
`transaction`, or optionally `ip`. Typed relationships include
`ACCOUNT_USES_DEVICE`, `ACCOUNT_VISITS_MERCHANT`,
`ACCOUNT_INITIATES_TRANSACTION`, `TRANSACTION_USES_DEVICE`,
`TRANSACTION_OCCURS_AT_MERCHANT`, and IP relationships when mapped. A simple
graph stores one edge per entity pair and increments typed relationship
weights for distinct transaction observations. Duplicate transaction IDs reuse
their transaction node and do not double-count the same typed relationship.
Blank identifiers are omitted; they never become a shared entity.

Build and analyze a static graph by mapping the columns that exist in your data:

```powershell
python main.py graph-build .\transactions.csv --account-column sender_id --device-column device_id --merchant-column merchant_id --transaction-id-column transaction_id --timestamp-column created_at --target-column is_fraud --output .\artifacts\graph.json
python main.py graph-analyze .\transactions.csv --account-column sender_id --device-column device_id --merchant-column merchant_id
```

Identifiers in reports are masked by default. `--no-mask-identifiers` opts into
raw identifiers in the report; `--hash-salt` changes deterministic identifier
hashes. Hash masking is pseudonymization, not a guarantee of anonymity; use a
private salt and protect generated reports. Graph JSON contains typed nodes, weighted relationships, row-to-
transaction-node alignment, graph counts, components, high-degree entities,
structural evidence, and warnings. Shared devices, many-device accounts,
accounts sharing device and merchant combinations, and dense account
projections are explainable investigation signals, not fraud findings or risk
probabilities. Pair expansion is bounded by per-entity and total-pair limits.

Static reports describe the supplied rows as a whole. Even when a timestamp is
present, they are **exploratory** and are marked unsuitable as leakage-safe
predictive features. For prediction, use the separate historical feature
builder. It requires valid timestamps, computes each row from strictly earlier
timestamp batches, and delays state updates until all equal-time rows are
scored. Give it the Phase 2 `DataSplit` to isolate histories by training,
validation, and test partition. Later partitions cannot influence earlier
partition features, even if their timestamps happen to be earlier. Without a
split, features are marked `predictive_safe=false` and cannot be appended for
predictive use unless `allow_unsafe=True` is explicitly requested.

```powershell
python main.py graph-features .\transactions.csv --account-column sender_id --device-column device_id --merchant-column merchant_id --timestamp-column created_at --split-manifest .\phase2-split.json --output .\artifacts\graph-features.json
```

`phase2-split.json` is the serialized `DataSplit.to_dict()` from the exact
Phase 2 split used for model development. Feature names are stable, including
`graph_prior_account_transaction_count`,
`graph_prior_account_distinct_device_count`,
`graph_prior_device_distinct_account_count`,
`graph_prior_account_shared_device_count`, and
`graph_prior_related_account_count`. Missing IDs produce null values for
features that require those IDs. Account transaction counts are prior transaction
rows; distinct-entity counts use prior unique identifiers; shared-device,
merchant, and IP counts count the current account's prior entities linked to at
least one other account; related-account count is the union of those other
accounts across configured entity types. `append_graph_features` returns a new
`TabularDataset` in original row order; `append_engineered_features` can combine
these records with existing Phase 2 transaction-feature records. Source rows
are not modified, and graph features are not enabled in default Phase 3
training.

Graph construction is linear in rows and unique relationships, connected
components are O(V+E), and account-pair signals can be quadratic in the number
of accounts sharing one entity. Configurable row, estimated-memory, node, edge,
per-entity and global pair limits bound work. The memory guard estimates graph
structure at 2 KiB per node and 1 KiB per edge; Python allocator overhead,
string lengths, and other process memory are additional, so treat it as a
conservative planning limit rather than an exact RSS cap. NetworkX keeps the
full graph in memory, so use limits appropriate to the machine. Never map a target/outcome column as an
entity; `--target-column` and the Phase 2 split metadata provide an explicit
guard.

## Temporal intelligence and anomaly detection (Phase 6)

The `fraudgraph.temporal` package generates as-of-transaction behavior features
and offers three independent unsupervised anomaly detectors: Isolation Forest,
novelty-mode Local Outlier Factor (LOF), and a robust median/MAD statistical
baseline. It does not train a supervised fraud model or produce fraud
probabilities.

Choose source columns explicitly. The engine supports prior transaction count
and velocity, trailing-window transaction counts and amount sum/mean/standard
deviation/maximum, amount deviation from prior account history, seconds since
the previous event, frequency and spending changes, typical and unusual hours,
merchant/device use frequencies and diversity, and consecutive merchant/device
patterns. Windows are configurable in hours. The feature result is row aligned,
does not mutate the source data, and includes metadata explaining unavailable
features and prediction-time assumptions.

For predictive use, pass the exact Phase 2 `DataSplit` JSON manifest. Temporal
history is isolated by train, validation, and test partition; within each
partition, only strictly earlier events are used and equal-time rows share the
same pre-event history. Chronological manifests are checked for strictly
increasing partition boundaries. Without a manifest, results are labeled
exploratory and `append_temporal_features` refuses predictive use unless
`allow_unsafe=True` is deliberately set. Features assume identifiers, values,
and timestamps are available at the scoring decision time.

Create a manifest from the same Phase 2 split configuration used for model
preparation. Keep this manifest with the run so feature generation and model
evaluation share the same row indices:

```powershell
python -c "import json; from pathlib import Path; from fraudgraph.ingestion import load_csv; from fraudgraph.preprocessing import SplitConfig; from fraudgraph.preprocessing.splitting import split_dataset; d=load_csv('transactions.csv'); s=split_dataset(d, 'label', SplitConfig(strategy='chronological', timestamp_column='created_at')); Path('phase2-split.json').write_text(json.dumps(s.to_dict(), indent=2), encoding='utf-8')"
```

Anomaly model fitting requires the Phase 2 split and explicit numeric feature
columns. Imputation medians, constant-column filtering, robust evidence
baselines, Isolation Forest, and LOF are fit on training rows only. The target
column in the split is rejected as a feature. Score validation or test rows with
the same fitted detector; LOF uses `novelty=True` for unseen rows. Missing and
non-finite values use training medians. Features constant in training are
ignored, while an all-constant feature set is rejected. Statistical detection
uses the maximum absolute robust z-score against the training median/MAD and
flags scores at 3.5 or greater. Isolation Forest and LOF use their learned
decision labels and expose the negated `score_samples` value as a ranking score.
Scores are algorithm-specific and uncalibrated. Evidence describes historical
or robust feature deviations; these are investigation signals, not proof of
fraud. Account identifiers are hashed in reports by default;
`--no-mask-identifiers` explicitly opts into raw identifiers.

For independent inference rows, keep the fitted `FittedAnomalyDetector` and
call `score_anomaly_detector(detector, inference_dataset, partition="inference")`.
This path applies the stored training medians, constant-feature filter, robust
baselines, and estimator without requiring or inspecting inference labels.

Generate causal features, using a split manifest from `prepare_dataset`:

```powershell
python main.py temporal-features .\transactions.csv --timestamp-column created_at --account-column account_id --amount-column amount --merchant-column merchant_id --device-column device_id --window-hours 1 24 168 --split-manifest .\phase2-split.json --output .\artifacts\temporal-features.json
```

Fit and score a detector using numeric columns from the CSV. The untouched test
partition is scored only after fitting on training rows; it is not used for
feature selection or detector fitting:

```powershell
python main.py detect-anomalies .\transactions.csv --split-manifest .\phase2-split.json --features amount prior_count --algorithm isolation_forest --partition test --contamination 0.02 --random-state 42 --output .\artifacts\anomalies.json
python main.py detect-anomalies .\transactions.csv --split-manifest .\phase2-split.json --features amount prior_count --algorithm lof --partition validation
python main.py detect-anomalies .\transactions.csv --split-manifest .\phase2-split.json --features amount prior_count --algorithm statistical --partition test
```

Run end-to-end temporal feature extraction and detector fitting. If `--features`
is omitted, all generated temporal features are considered, then constant
features are filtered using training rows only:

```powershell
python main.py temporal-analyze .\transactions.csv --timestamp-column created_at --account-column account_id --amount-column amount --merchant-column merchant_id --device-column device_id --split-manifest .\phase2-split.json --algorithm isolation_forest --partition test --output .\artifacts\temporal-analysis.json
```

Reports contain anomaly counts and proportions, score ranges, top rows with
evidence, masked entity references, detector settings, training/scoring
partition names, and limitations. A named split is required for detector
fitting. Temporal history isolation is conservative: validation/test history
does not inherit earlier partition rows, so interpret features according to
that evaluation policy. Exploratory batch analysis without partition metadata
is not safe to feed into model training. Runtime scales approximately with row
count times configured window count, plus detector cost; keep CSV size limits
and the number of windows appropriate for a laptop.

The row-indexed `TemporalFeatureResult.records` can also be passed to
`append_engineered_features` with Phase 2 transaction records or Phase 5 graph
records. `append_temporal_features` adds the temporal output to an immutable
`TabularDataset` and enforces partition-safety metadata. Pass that augmented
dataset into Phase 2 preprocessing to make temporal fields available to Phase 3;
this remains opt-in and does not change AutoML defaults. Use the exact same
split strategy, fractions, seed, and timestamp column when constructing the
feature result and preparing model inputs.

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
│   └── graph/
│       ├── analysis.py
│       ├── builder.py
│       ├── config.py
│       ├── errors.py
│       ├── features.py
│       ├── historical.py
│       └── schemas.py
│   └── temporal/
│       ├── __init__.py
│       ├── anomaly.py
│       ├── config.py
│       ├── errors.py
│       ├── features.py
│       ├── integration.py
│       └── schemas.py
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
│   └── graph/
│       └── test_graph.py
│   └── temporal/
│       └── test_temporal.py
├── .env.example
├── .gitignore
├── main.py
├── pyproject.toml
└── README.md
```

The layout stays small and adds domain-specific modules as their phases begin,
avoiding empty directories and placeholder features.

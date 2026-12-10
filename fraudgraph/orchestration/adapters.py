"""Allowlisted, validating adapters for Phase 1–6 result schemas."""

import math
import re

from fraudgraph.automl.schemas import AutoMLResult
from fraudgraph.explainability.schemas import (
    DiagnosticReport,
    GlobalExplanation,
    PermutationImportanceResult,
)
from fraudgraph.graph.schemas import GraphBuildResult, GraphFeatureResult, GraphReport
from fraudgraph.ingestion.schemas import DatasetProfile, TabularDataset
from fraudgraph.orchestration.config import InvestigationConfig
from fraudgraph.orchestration.errors import EvidenceValidationError
from fraudgraph.orchestration.evidence import make_evidence
from fraudgraph.orchestration.schemas import Evidence
from fraudgraph.preprocessing.schemas import DataSplit, PreprocessedData
from fraudgraph.temporal.schemas import AnomalyReport, TemporalFeatureResult

_PARTITIONS = {"training", "validation", "test", "inference"}
_MODELS = {"logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting"}
_SELECTION_METRICS = {
    "average_precision",
    "f1",
    "f2",
    "recall",
    "precision",
    "roc_auc",
    "balanced_accuracy",
    "matthews_correlation",
}
_GRAPH_PATTERNS = {
    "shared_device",
    "shared_merchant",
    "shared_ip",
    "account_many_devices",
    "accounts_share_entities",
    "accounts_share_devices_and_merchants",
    "dense_shared_entity_account_cluster",
}
_ANOMALY_ALGORITHMS = {"isolation_forest", "lof", "statistical"}
_METRICS = {
    "precision",
    "recall",
    "f1",
    "f2",
    "roc_auc",
    "average_precision",
    "false_positive_rate",
    "false_negative_rate",
    "specificity",
    "balanced_accuracy",
    "matthews_correlation",
    "fraud_prevalence",
    "threshold",
}
_TOKEN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def adapt_phase_result(
    result: object,
    dataset: TabularDataset,
    investigation_id: str,
    limits: InvestigationConfig | None = None,
    target_column: str | None = None,
) -> Evidence:
    """Convert one supported phase result to bounded evidence; unknown text is omitted."""
    try:
        return _adapt_phase_result(
            result,
            dataset,
            investigation_id,
            limits,
            target_column,
            dataset_association="caller_supplied_unverified",
        )
    except EvidenceValidationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EvidenceValidationError(
            f"Malformed {type(result).__name__} phase result: {exc}"
        ) from exc


def _adapt_collected_phase_result(
    result, dataset, investigation_id, limits=None, target_column=None
) -> Evidence:
    """Adapt a result returned directly by a Phase API invoked by the collector."""
    try:
        return _adapt_phase_result(
            result,
            dataset,
            investigation_id,
            limits,
            target_column,
            dataset_association="direct_input",
        )
    except EvidenceValidationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EvidenceValidationError(
            f"Malformed collected {type(result).__name__} phase result."
        ) from exc


def _adapt_phase_result(
    result, dataset, investigation_id, limits, target_column, *, dataset_association
):
    provenance_method = (
        "deterministic" if dataset_association == "direct_input" else "supplied_result"
    )
    if isinstance(result, DatasetProfile):
        return adapt_profile(
            result,
            dataset,
            investigation_id,
            limits,
            target_column,
            method=(
                "deterministic" if dataset_association == "direct_input" else "supplied_result"
            ),
        )
    if isinstance(result, DataSplit):
        _validate_split(result, dataset, target_column)
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="2",
            api="fraudgraph.preprocessing.split_dataset",
            kind="data_split",
            summary={
                "strategy": result.strategy,
                "row_count": result.row_count,
                "train_rows": len(result.train_indices),
                "validation_rows": len(result.validation_indices),
                "test_rows": len(result.test_indices),
                "target_task": result.target_task,
                "chronological": result.strategy == "chronological",
                "dataset_association": dataset_association,
            },
            caveats=(
                "Partition membership and row indices are omitted.",
                _association_caveat(dataset_association),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, PreprocessedData):
        _validate_split(result.split, dataset, target_column)
        if not result.fitted_preprocessor.is_fitted:
            raise EvidenceValidationError("Phase 2 preprocessor is not fitted.")
        metadata = result.manifest.metadata
        if metadata.target_column != result.split.target_column:
            raise EvidenceValidationError("Phase 2 target metadata does not match its split.")
        _count(len(metadata.numeric_features), "numeric feature count")
        _count(len(metadata.categorical_features), "categorical feature count")
        _count(len(metadata.datetime_features), "datetime feature count")
        _count(len(metadata.dropped_features), "dropped feature count")
        _count(len(metadata.transformed_feature_names), "transformed feature count")
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="2",
            api="fraudgraph.preprocessing.prepare_dataset",
            kind="preprocessing_summary",
            summary={
                "split_strategy": result.split.strategy,
                "train_rows": len(result.split.train_indices),
                "validation_rows": len(result.split.validation_indices),
                "test_rows": len(result.split.test_indices),
                "numeric_feature_count": len(metadata.numeric_features),
                "categorical_feature_count": len(metadata.categorical_features),
                "datetime_feature_count": len(metadata.datetime_features),
                "dropped_feature_count": len(metadata.dropped_features),
                "transformed_feature_count": len(metadata.transformed_feature_names),
                "class_weight_count": len(result.class_weights),
                "dataset_association": dataset_association,
            },
            caveats=(
                "Feature matrices, feature names, and partition row indices are omitted.",
                _association_caveat(dataset_association),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, AutoMLResult):
        metrics = result.test_metrics
        _model(result.selected_model)
        if target_column is not None:
            bundle_target = result.model_bundle.preprocessor.manifest.metadata.target_column
            if bundle_target != target_column:
                raise EvidenceValidationError(
                    "Phase 3 model target does not match the selected target."
                )
        if not isinstance(result.candidate_runs, tuple) or not isinstance(
            result.skipped_models, tuple
        ):
            raise EvidenceValidationError(
                "Phase 3 candidate and skipped-model results must be tuples."
            )
        selection_metric = _selection_metric(result.selection_metric)
        selection_bounds = (-1, 1) if selection_metric == "matthews_correlation" else (0, 1)
        _metric_value(result.selection_value, "selection_value", *selection_bounds)
        numeric_metrics = _evaluation_metrics(metrics)
        numeric_metrics["confusion_matrix"] = _confusion_matrix(metrics.confusion_matrix)
        if sum(sum(row) for row in metrics.confusion_matrix) > dataset.row_count:
            raise EvidenceValidationError(
                "Phase 3 test confusion matrix exceeds dataset row count."
            )
        _count(len(result.candidate_runs), "candidate count")
        _count(len(result.skipped_models), "skipped model count")
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="3",
            api="fraudgraph.automl.train_and_compare",
            kind="model_evaluation",
            summary={
                "selected_model": result.selected_model,
                "selection_metric": selection_metric,
                "selection_value": result.selection_value,
                "test_metrics": numeric_metrics,
                "candidate_count": len(result.candidate_runs),
                "skipped_model_count": len(result.skipped_models),
                "dataset_association": dataset_association,
            },
            caveats=(
                _association_caveat(dataset_association),
                "Predictions are decision-support signals and are not proof of fraud.",
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, DiagnosticReport):
        _partition(result.dataset_partition, {"training", "validation", "test"})
        _count(result.sample_count, "diagnostic sample_count", minimum=1, maximum=dataset.row_count)
        confusion = _confusion_matrix(result.confusion_matrix)
        if sum(sum(row) for row in confusion) != result.sample_count:
            raise EvidenceValidationError("Phase 4 confusion matrix does not match sample_count.")
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="4",
            api="fraudgraph.explainability.diagnose_partition",
            kind="model_diagnostics",
            summary={
                "model_name": _model(result.model_name),
                "partition": result.dataset_partition,
                "sample_count": result.sample_count,
                "metrics": _allowlisted_metrics(result.metrics),
                "brier_score": _optional_metric(result.brier_score, "brier_score"),
                "confusion_matrix": confusion,
                "false_positive_count": _count(len(result.false_positives), "false positive count"),
                "false_negative_count": _count(len(result.false_negatives), "false negative count"),
                "dataset_association": dataset_association,
            },
            caveats=(
                "Individual error cases, feature values, curves, and free-text notes are omitted.",
                _association_caveat(dataset_association),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, GlobalExplanation):
        _partition(result.dataset_partition)
        _count(
            result.sample_count, "explanation sample_count", minimum=1, maximum=dataset.row_count
        )
        top = tuple(result.ranked_importance[:20])
        if not isinstance(result.ranked_importance, tuple):
            raise EvidenceValidationError("Phase 4 ranked importance must be a tuple.")
        for item in top:
            _metric_value(item.mean_absolute_contribution, "mean_absolute_contribution", minimum=0)
            _metric_value(item.mean_contribution, "mean_contribution", minimum=None, maximum=None)
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="4",
            api="fraudgraph.explainability.explain_global",
            kind="global_explanation",
            summary={
                "model_name": _model(result.model_name),
                "partition": result.dataset_partition,
                "sample_count": result.sample_count,
                "top_feature_importance": [item.mean_absolute_contribution for item in top],
                "dataset_association": dataset_association,
            },
            caveats=(
                "Feature names and raw feature values are omitted.",
                "Importance is not causal evidence.",
                _association_caveat(dataset_association),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, PermutationImportanceResult):
        _partition(result.dataset_partition)
        if not isinstance(result.metric, str) or result.metric not in _SELECTION_METRICS:
            raise EvidenceValidationError("Phase 4 permutation metric is not supported.")
        _count(result.repeat_count, "repeat_count", minimum=1)
        if not isinstance(result.results, tuple):
            raise EvidenceValidationError("Phase 4 permutation results must be a tuple.")
        score_bounds = (-1, 1) if result.metric == "matthews_correlation" else (0, 1)
        _optional_metric(result.baseline_score, "baseline_score", *score_bounds)
        top = tuple(result.results[:20])
        for item in top:
            _optional_metric(item.mean_score_drop, "mean_score_drop", None, None)
            _optional_metric(item.standard_deviation, "standard_deviation", minimum=0)
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="4",
            api="fraudgraph.explainability.permutation_importance",
            kind="permutation_importance",
            summary={
                "model_name": _model(result.model_name),
                "partition": result.dataset_partition,
                "metric": result.metric,
                "baseline_score": result.baseline_score,
                "repeat_count": result.repeat_count,
                "top_feature_score_drops": [item.mean_score_drop for item in top],
                "dataset_association": dataset_association,
            },
            caveats=(
                "Feature names and free-text notes are omitted; importance is model-specific.",
                _association_caveat(dataset_association),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, GraphBuildResult):
        return _adapt_phase_result(
            result.report,
            dataset,
            investigation_id,
            limits,
            target_column,
            dataset_association=dataset_association,
        )
    if isinstance(result, GraphReport):
        _same_dataset_name(result.source_name, dataset)
        _count(result.node_count, "graph node_count")
        _count(result.edge_count, "graph edge_count")
        _count(result.connected_component_count, "connected component count")
        if (
            not isinstance(result.suspicious_patterns, tuple)
            or len(result.suspicious_patterns) > 500
        ):
            raise EvidenceValidationError(
                "Phase 5 suspicious patterns exceed the 500 item adapter limit."
            )
        for pattern in result.suspicious_patterns:
            if (
                not isinstance(pattern.pattern_type, str)
                or pattern.pattern_type not in _GRAPH_PATTERNS
            ):
                raise EvidenceValidationError("Phase 5 graph pattern type is not allowlisted.")
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="5",
            api="fraudgraph.graph.analyze_graph",
            kind="graph_analysis",
            summary={
                "analysis_mode": _graph_analysis_mode(result.analysis_mode),
                "predictive_safe": _boolean(result.predictive_safe, "predictive_safe"),
                "node_count": result.node_count,
                "edge_count": result.edge_count,
                "node_counts_by_type": _count_pairs(result.node_counts_by_type, "node type counts"),
                "relationship_counts": _count_pairs(
                    result.relationship_counts, "relationship counts"
                ),
                "connected_component_count": result.connected_component_count,
                "duplicate_transaction_records": _count(
                    result.duplicate_transaction_records, "duplicate transaction count"
                ),
                "suspicious_pattern_count": len(result.suspicious_patterns),
                "dataset_association": dataset_association,
            },
            caveats=(
                "Entity identifiers, patterns, warnings, and interpretations are omitted.",
                _association_caveat(
                    dataset_association,
                    "Only the source filename was checked; matching filenames do not verify "
                    "dataset content identity.",
                ),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, GraphFeatureResult):
        metadata = result.metadata
        _same_dataset_name(metadata.source_name, dataset)
        _count(metadata.row_count, "graph feature row_count", minimum=0, maximum=dataset.row_count)
        if metadata.row_count != dataset.row_count:
            raise EvidenceValidationError(
                "Graph feature result row count does not match the dataset."
            )
        if (
            type(metadata.partition_isolation) is not bool
            or type(metadata.predictive_safe) is not bool
        ):
            raise EvidenceValidationError("Phase 5 graph feature safety flags must be booleans.")
        if metadata.predictive_safe != metadata.partition_isolation:
            raise EvidenceValidationError("Phase 5 graph feature safety flags are inconsistent.")
        if not isinstance(metadata.unavailable_features, tuple):
            raise EvidenceValidationError("Phase 5 unavailable-feature metadata is malformed.")
        _validate_feature_records(result.records, metadata.generated_columns, dataset.row_count)
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="5",
            api="fraudgraph.graph.build_historical_graph_features",
            kind="graph_features",
            summary={
                "generated_feature_count": _count(
                    len(metadata.generated_columns), "generated feature count"
                ),
                "unavailable_feature_count": _count(
                    len(metadata.unavailable_features), "unavailable feature count"
                ),
                "row_count": metadata.row_count,
                "partition_isolation": _boolean(
                    metadata.partition_isolation, "partition_isolation"
                ),
                "predictive_safe": _boolean(metadata.predictive_safe, "predictive_safe"),
                "dataset_association": dataset_association,
            },
            caveats=(
                "Feature names, per-row records, assumptions, and warnings are omitted.",
                _association_caveat(
                    dataset_association,
                    "Source filename and row count were checked; they do not verify "
                    "dataset content identity.",
                ),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, TemporalFeatureResult):
        metadata = result.metadata
        _same_dataset_name(metadata.source_name, dataset)
        _count(
            metadata.row_count, "temporal feature row_count", minimum=0, maximum=dataset.row_count
        )
        if metadata.row_count != dataset.row_count:
            raise EvidenceValidationError(
                "Temporal feature result row count does not match the dataset."
            )
        if (
            type(metadata.partition_isolation) is not bool
            or type(metadata.predictive_safe) is not bool
        ):
            raise EvidenceValidationError("Phase 6 temporal feature safety flags must be booleans.")
        if metadata.predictive_safe != metadata.partition_isolation:
            raise EvidenceValidationError("Phase 6 temporal feature safety flags are inconsistent.")
        if not isinstance(metadata.unavailable_features, tuple):
            raise EvidenceValidationError("Phase 6 unavailable-feature metadata is malformed.")
        _validate_feature_records(result.records, metadata.generated_columns, dataset.row_count)
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="6",
            api="fraudgraph.temporal.engineer_temporal_features",
            kind="temporal_features",
            summary={
                "generated_feature_count": _count(
                    len(metadata.generated_columns), "generated feature count"
                ),
                "unavailable_feature_count": _count(
                    len(metadata.unavailable_features), "unavailable feature count"
                ),
                "row_count": metadata.row_count,
                "partition_isolation": _boolean(
                    metadata.partition_isolation, "partition_isolation"
                ),
                "predictive_safe": _boolean(metadata.predictive_safe, "predictive_safe"),
                "dataset_association": dataset_association,
            },
            caveats=(
                "Feature names, per-row values, prediction-time text, and warnings are omitted.",
                _association_caveat(
                    dataset_association,
                    "Source filename and row count were checked; they do not verify "
                    "dataset content identity.",
                ),
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    if isinstance(result, AnomalyReport):
        _partition(result.scored_partition)
        _count(result.scored_row_count, "scored_row_count", minimum=1, maximum=dataset.row_count)
        _count(
            result.training_row_count, "training_row_count", minimum=2, maximum=dataset.row_count
        )
        _count(result.anomaly_count, "anomaly_count", maximum=result.scored_row_count)
        proportion = _metric_value(
            result.anomaly_proportion, "anomaly_proportion", minimum=0, maximum=1
        )
        if not math.isclose(
            proportion, result.anomaly_count / result.scored_row_count, rel_tol=1e-9
        ):
            raise EvidenceValidationError(
                "anomaly_proportion does not match anomaly_count and scored_row_count."
            )
        minimum = _metric_value(result.score_minimum, "score_minimum", minimum=None, maximum=None)
        median = _metric_value(result.score_median, "score_median", minimum=None, maximum=None)
        maximum = _metric_value(result.score_maximum, "score_maximum", minimum=None, maximum=None)
        if minimum > median or median > maximum:
            raise EvidenceValidationError(
                "Anomaly score summary minimum, median, and maximum are inconsistent."
            )
        if not isinstance(result.feature_columns, tuple) or any(
            name not in dataset.columns for name in result.feature_columns
        ):
            raise EvidenceValidationError(
                "Anomaly feature columns do not match the supplied dataset."
            )
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="6",
            api="fraudgraph.temporal.score_anomaly_detector",
            kind="anomaly_summary",
            summary={
                "algorithm": _anomaly_algorithm(result.algorithm),
                "scored_partition": result.scored_partition,
                "scored_row_count": result.scored_row_count,
                "anomaly_count": result.anomaly_count,
                "anomaly_proportion": proportion,
                "score_minimum": minimum,
                "score_median": median,
                "score_maximum": maximum,
                "feature_count": len(result.feature_columns),
                "dataset_association": dataset_association,
            },
            caveats=(
                "Per-row scores, entity IDs, configuration, and warnings are omitted.",
                _association_caveat(dataset_association),
                "Anomaly scores identify unusual observations, not fraud.",
            ),
            method=provenance_method,
            dataset_association=dataset_association,
            limits=limits,
        )
    raise EvidenceValidationError(
        f"Unsupported phase result type: {type(result).__name__}; accepted Phase 1–6 schemas only."
    )


def adapt_profile(
    profile: DatasetProfile,
    dataset: TabularDataset,
    investigation_id: str,
    limits: InvestigationConfig | None = None,
    target_column: str | None = None,
    *,
    method: str = "supplied_result",
) -> Evidence:
    """Reduce validated Phase 1 profiling output to positional, non-text summaries."""
    try:
        settings = limits or InvestigationConfig()
        if profile.source_name != dataset.source_name:
            raise EvidenceValidationError("Phase 1 profile source name does not match the dataset.")
        if profile.row_count != dataset.row_count or profile.column_count != dataset.column_count:
            raise EvidenceValidationError("Phase 1 profile dimensions do not match the dataset.")
        if len(profile.columns) != dataset.column_count:
            raise EvidenceValidationError("Phase 1 column profile count is malformed.")
        _count(profile.size_bytes, "profile size_bytes", maximum=dataset.size_bytes)
        if profile.size_bytes != dataset.size_bytes:
            raise EvidenceValidationError("Phase 1 profile size does not match the dataset.")
        columns = []
        for index, item in enumerate(profile.columns):
            if item.name != dataset.columns[index]:
                raise EvidenceValidationError(
                    "Phase 1 column metadata does not match dataset order."
                )
            _count(item.count, "profile column count", maximum=dataset.row_count)
            _count(item.missing_count, "missing count", maximum=item.count)
            _ratio(item.missing_percentage, "missing percentage", maximum=100)
            _ratio(item.distinct_ratio, "distinct ratio")
            _count(item.distinct_count, "distinct count", maximum=item.count - item.missing_count)
            if type(item.constant) is not bool or type(item.high_cardinality) is not bool:
                raise EvidenceValidationError("Phase 1 column flags must be booleans.")
            if (
                type(item.identifier_suggested) is not bool
                or type(item.target_suggested) is not bool
            ):
                raise EvidenceValidationError("Phase 1 column suggestions must be booleans.")
            if item.inferred_type not in {"numerical", "categorical", "datetime", "unknown"}:
                raise EvidenceValidationError("Phase 1 inferred column type is invalid.")
            non_missing_count = item.count - item.missing_count
            if item.inferred_type == "numerical" and non_missing_count and item.numeric is None:
                raise EvidenceValidationError("Phase 1 numerical column summary is missing.")
            if item.numeric is not None and item.numeric.count != non_missing_count:
                raise EvidenceValidationError("Phase 1 numerical summary count is inconsistent.")
            if (
                item.inferred_type == "categorical"
                and non_missing_count
                and item.categorical is None
            ):
                raise EvidenceValidationError("Phase 1 categorical summary is missing.")
            if item.categorical is not None and (
                item.categorical.count != non_missing_count
                or item.categorical.distinct_count != item.distinct_count
            ):
                raise EvidenceValidationError(
                    "Phase 1 categorical summary counts are inconsistent."
                )
            outlier_count = None
            if item.numeric is not None:
                _count(
                    item.numeric.count,
                    "numeric profile count",
                    minimum=1,
                    maximum=dataset.row_count,
                )
                outlier_count = _count(
                    item.numeric.outlier_count, "outlier_count", maximum=item.numeric.count
                )
                for name in (
                    "minimum",
                    "maximum",
                    "mean",
                    "median",
                    "standard_deviation",
                    "first_quartile",
                    "third_quartile",
                ):
                    _metric_value(getattr(item.numeric, name), name, minimum=None, maximum=None)
                if (
                    item.numeric.standard_deviation < 0
                    or item.numeric.minimum > item.numeric.maximum
                ):
                    raise EvidenceValidationError("Phase 1 numerical summary is inconsistent.")
                if not (
                    item.numeric.minimum
                    <= item.numeric.first_quartile
                    <= item.numeric.median
                    <= item.numeric.third_quartile
                    <= item.numeric.maximum
                ):
                    raise EvidenceValidationError("Phase 1 numerical quantiles are inconsistent.")
            columns.append(
                {
                    "column_index": index,
                    "inferred_type": item.inferred_type,
                    "count": item.count,
                    "missing_count": item.missing_count,
                    "missing_percentage": item.missing_percentage,
                    "distinct_count": item.distinct_count,
                    "constant": item.constant,
                    "high_cardinality": item.high_cardinality,
                    "outlier_count": outlier_count,
                }
            )
        _count(profile.duplicate_row_count, "duplicate_row_count", maximum=profile.row_count)
        _metric_value(profile.quality.score, "quality score", minimum=0, maximum=100)
        _ratio(profile.quality.missing_cell_ratio, "missing cell ratio")
        _ratio(profile.quality.duplicate_row_ratio, "duplicate row ratio")
        _ratio(profile.quality.constant_column_ratio, "constant column ratio")
        _ratio(profile.quality.high_cardinality_column_ratio, "high-cardinality ratio")
        for label, ratio in profile.quality.penalties:
            _token(label, "quality penalty label")
            _metric_value(ratio, "quality penalty", minimum=0, maximum=100)
        if not isinstance(profile.duplicate_column_groups, tuple):
            raise EvidenceValidationError("Phase 1 duplicate-column metadata is malformed.")
        if not isinstance(profile.leakage.detected_issues, tuple) or not isinstance(
            profile.leakage.heuristic_warnings, tuple
        ):
            raise EvidenceValidationError("Phase 1 leakage metadata is malformed.")
        for group in profile.duplicate_column_groups:
            if (
                not isinstance(group, tuple)
                or len(group) < 2
                or any(name not in dataset.columns for name in group)
            ):
                raise EvidenceValidationError("Phase 1 duplicate-column group is invalid.")
        target = profile.target_analysis
        if target_column is not None and (target is None or target.column_name != target_column):
            raise EvidenceValidationError("Phase 1 target metadata does not match the request.")
        if target is not None:
            if target.column_name not in dataset.columns or target.task_type not in {
                "classification",
                "regression",
                "unknown",
            }:
                raise EvidenceValidationError("Phase 1 target analysis metadata is invalid.")
            if target.imbalance_ratio is not None:
                _metric_value(target.imbalance_ratio, "imbalance_ratio", minimum=1, maximum=None)
            if (
                target.imbalance_detected is not None
                and type(target.imbalance_detected) is not bool
            ):
                raise EvidenceValidationError("Phase 1 imbalance flag is invalid.")
            if target.imbalance_detected and target.imbalance_ratio is None:
                raise EvidenceValidationError("Phase 1 imbalance flag requires an imbalance ratio.")
            if not isinstance(target.class_counts, tuple):
                raise EvidenceValidationError("Phase 1 target class counts are malformed.")
            class_total = 0
            for item in target.class_counts:
                _count(item.count, "target class count", minimum=1, maximum=profile.row_count)
                _ratio(item.proportion, "target class proportion")
                class_total += item.count
            if class_total > profile.row_count:
                raise EvidenceValidationError("Phase 1 target class counts exceed dataset rows.")
        detected = []
        heuristic = []
        column_index = {name: index for index, name in enumerate(dataset.columns)}
        for finding in profile.leakage.detected_issues:
            if finding.column_name not in column_index:
                raise EvidenceValidationError(
                    "Phase 1 leakage finding refers to an unknown column."
                )
            detected.append(
                {
                    "column_index": column_index[finding.column_name],
                    "finding_code": "exact_target_match",
                }
            )
        for finding in profile.leakage.heuristic_warnings:
            if finding.column_name not in column_index:
                raise EvidenceValidationError(
                    "Phase 1 leakage warning refers to an unknown column."
                )
            heuristic.append(
                {
                    "column_index": column_index[finding.column_name],
                    "finding_code": "name_heuristic",
                }
            )
        constant_column_count = sum(item["constant"] for item in columns)
        outlier_column_count = sum(bool(item["outlier_count"]) for item in columns)
        visible_columns = (
            columns[: settings.max_evidence_list_length]
            if settings.include_column_summaries
            else []
        )
        visible_detected = detected[: settings.max_evidence_list_length]
        visible_heuristic = heuristic[: settings.max_evidence_list_length]
        return make_evidence(
            dataset=dataset,
            investigation_id=investigation_id,
            phase="1",
            api="fraudgraph.ingestion.profile_dataset",
            kind="dataset_profile",
            summary={
                "row_count": profile.row_count,
                "column_count": profile.column_count,
                "duplicate_row_count": profile.duplicate_row_count,
                "duplicate_column_group_count": len(profile.duplicate_column_groups),
                "quality_score": profile.quality.score,
                "missing_cell_ratio": profile.quality.missing_cell_ratio,
                "constant_column_ratio": profile.quality.constant_column_ratio,
                "high_cardinality_column_ratio": profile.quality.high_cardinality_column_ratio,
                "constant_column_count": constant_column_count,
                "outlier_column_count": outlier_column_count,
                "columns": visible_columns,
                "column_summaries_included": settings.include_column_summaries,
                "columns_truncated": settings.include_column_summaries
                and len(visible_columns) < len(columns),
                "target": (
                    {
                        "column_index": dataset.columns.index(target.column_name),
                        "task_type": target.task_type,
                        "class_count": len(target.class_counts),
                        "imbalance_ratio": target.imbalance_ratio,
                        "imbalance_detected": target.imbalance_detected,
                    }
                    if target
                    else None
                ),
                "detected_leakage_issues": visible_detected,
                "detected_leakage_issue_count": len(detected),
                "heuristic_leakage_warnings": visible_heuristic,
                "heuristic_leakage_warning_count": len(heuristic),
            },
            caveats=(
                "Column names, category labels, free-text explanations, and rows are omitted.",
                *(
                    ()
                    if method == "deterministic"
                    else (
                        "Profile association is caller-supplied; matching filename and "
                        "dimensions do not verify dataset content identity.",
                    )
                ),
            ),
            method=method,
            limits=limits,
        )
    except EvidenceValidationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EvidenceValidationError(f"Malformed DatasetProfile result: {exc}") from exc


def _validate_split(
    split: DataSplit, dataset: TabularDataset, target_column: str | None = None
) -> None:
    if split.strategy not in {"random", "stratified", "chronological"}:
        raise EvidenceValidationError("Phase 2 split strategy is invalid.")
    if split.target_column not in dataset.columns or split.row_count != dataset.row_count:
        raise EvidenceValidationError("Phase 2 split does not match dataset rows or target column.")
    if target_column is not None and split.target_column != target_column:
        raise EvidenceValidationError("Phase 2 split target does not match the selected target.")
    if split.strategy == "chronological" and split.timestamp_column not in dataset.columns:
        raise EvidenceValidationError(
            "Chronological split timestamp column is missing from the dataset."
        )
    partitions = (split.train_indices, split.validation_indices, split.test_indices)
    if any(not isinstance(partition, tuple) for partition in partitions):
        raise EvidenceValidationError("Phase 2 split partitions must be tuples.")
    indices = (*split.train_indices, *split.validation_indices, *split.test_indices)
    if any(
        not partition
        for partition in (split.train_indices, split.validation_indices, split.test_indices)
    ):
        raise EvidenceValidationError("Phase 2 split partitions must be non-empty.")
    if any(type(index) is not int or not 0 <= index < dataset.row_count for index in indices):
        raise EvidenceValidationError("Phase 2 split contains invalid row indices.")
    if len(indices) != dataset.row_count or len(set(indices)) != dataset.row_count:
        raise EvidenceValidationError(
            "Phase 2 partitions do not cover each dataset row exactly once."
        )
    if split.target_task not in {"classification", "regression", "unknown"}:
        raise EvidenceValidationError("Phase 2 target task is invalid.")


def _same_dataset_name(source_name: str, dataset: TabularDataset) -> None:
    if not isinstance(source_name, str) or source_name != dataset.source_name:
        raise EvidenceValidationError(
            "Phase result source name does not match the supplied dataset."
        )


def _association_caveat(dataset_association: str, unverified_note: str | None = None) -> str:
    if dataset_association == "direct_input":
        return "The Phase API was invoked directly by the collector with this in-memory dataset."
    return unverified_note or (
        "This result was caller-supplied; matching metadata cannot verify source dataset content."
    )


def _metric_value(value, name, minimum=0, maximum=1):
    if type(value) not in {int, float} or not math.isfinite(float(value)):
        raise EvidenceValidationError(f"{name} must be a finite number.")
    result = float(value)
    if minimum is not None and result < minimum or maximum is not None and result > maximum:
        raise EvidenceValidationError(f"{name} is outside its permitted range.")
    return value


def _optional_metric(value, name, minimum=0, maximum=1):
    return None if value is None else _metric_value(value, name, minimum, maximum)


def _ratio(value, name, maximum=1):
    return _metric_value(value, name, minimum=0, maximum=maximum)


def _count(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or maximum is not None and value > maximum:
        raise EvidenceValidationError(f"{name} must be an integer within its permitted range.")
    return value


def _boolean(value, name):
    if type(value) is not bool:
        raise EvidenceValidationError(f"{name} must be a boolean.")
    return value


def _partition(value, allowed=None):
    if not isinstance(value, str) or value not in (allowed or _PARTITIONS):
        raise EvidenceValidationError(
            "Phase result partition must be training, validation, test, or inference."
        )
    return value


def _token(value, name):
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise EvidenceValidationError(f"{name} must be a lowercase allowlisted-style token.")
    return value


def _selection_metric(value):
    if not isinstance(value, str) or value not in _SELECTION_METRICS:
        raise EvidenceValidationError("Model selection metric is not supported.")
    return value


def _graph_analysis_mode(value):
    if value != "static_exploratory":
        raise EvidenceValidationError("Phase 5 graph analysis mode is not supported.")
    return value


def _anomaly_algorithm(value):
    if not isinstance(value, str) or value not in _ANOMALY_ALGORITHMS:
        raise EvidenceValidationError("Phase 6 anomaly algorithm is not supported.")
    return value


def _model(value):
    if not isinstance(value, str) or value not in _MODELS:
        raise EvidenceValidationError("Model name is not in the supported model allowlist.")
    return value


def _evaluation_metrics(metrics):
    result = {}
    for name in (
        "precision",
        "recall",
        "f1",
        "f2",
        "roc_auc",
        "average_precision",
        "false_positive_rate",
        "false_negative_rate",
        "specificity",
        "balanced_accuracy",
        "matthews_correlation",
        "fraud_prevalence",
        "threshold",
    ):
        value = getattr(metrics, name)
        low, high = (-1, 1) if name == "matthews_correlation" else (0, 1)
        result[name] = _optional_metric(value, name, low, high)
        if (
            name
            in {
                "precision",
                "recall",
                "f1",
                "f2",
                "matthews_correlation",
                "fraud_prevalence",
                "threshold",
            }
            and value is None
        ):
            raise EvidenceValidationError(f"Required model metric {name} is missing.")
    _confusion_matrix(metrics.confusion_matrix)
    return result


def _allowlisted_metrics(metrics):
    if not isinstance(metrics, dict):
        raise EvidenceValidationError("Diagnostic metrics must be a dictionary.")
    if any(not isinstance(key, str) for key in metrics):
        raise EvidenceValidationError("Diagnostic metric names must be strings.")
    safe_extras = {"confusion_matrix", "classification_report", "positive_label"}
    unknown = set(metrics) - _METRICS - safe_extras
    if unknown:
        raise EvidenceValidationError(
            f"Diagnostic metrics contain unknown names: {sorted(unknown)}."
        )
    if "confusion_matrix" in metrics:
        _confusion_matrix(metrics["confusion_matrix"])
    if "classification_report" in metrics and not isinstance(
        metrics["classification_report"], dict
    ):
        raise EvidenceValidationError("classification_report must be a dictionary.")
    if "positive_label" in metrics and (
        not isinstance(metrics["positive_label"], str) or len(metrics["positive_label"]) > 128
    ):
        raise EvidenceValidationError("positive_label metadata is malformed.")
    safe = {}
    for name, value in metrics.items():
        if name in safe_extras:
            continue
        low, high = (-1, 1) if name == "matthews_correlation" else (0, 1)
        safe[name] = _optional_metric(value, name, low, high)
    return safe


def _confusion_matrix(value):
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(not isinstance(row, tuple) or len(row) != 2 for row in value)
    ):
        raise EvidenceValidationError(
            "confusion_matrix must be a 2 by 2 tuple of non-negative integers."
        )
    return tuple(tuple(_count(item, "confusion matrix value") for item in row) for row in value)


def _count_pairs(value, name):
    if not isinstance(value, tuple):
        raise EvidenceValidationError(f"{name} must be a tuple of pairs.")
    safe = []
    for pair in value:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise EvidenceValidationError(f"{name} contains a malformed pair.")
        if not isinstance(pair[0], str):
            raise EvidenceValidationError(f"{name} key must be text.")
        safe.append((_token(pair[0].lower(), f"{name} key"), _count(pair[1], f"{name} value")))
    return tuple(safe)


def _validate_feature_records(records, column_names, row_count):
    if not isinstance(column_names, tuple) or not isinstance(records, tuple):
        raise EvidenceValidationError("Feature result records and column names must be tuples.")
    if len(records) != row_count or len(set(column_names)) != len(column_names):
        raise EvidenceValidationError("Feature result row or column dimensions are inconsistent.")
    for index, record in enumerate(records):
        if (
            type(record.row_index) is not int
            or record.row_index != index
            or not isinstance(record.values, tuple)
        ):
            raise EvidenceValidationError("Feature result records must match source row order.")
        if tuple(name for name, _ in record.values) != column_names:
            raise EvidenceValidationError(
                "Feature result row schema does not match declared columns."
            )
        for _, value in record.values:
            if value is not None:
                _metric_value(value, "engineered feature value", minimum=None, maximum=None)

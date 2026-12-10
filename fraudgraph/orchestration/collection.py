"""Deterministic Phase 1–6 analysis collection and safe evidence adaptation."""

from dataclasses import dataclass
from typing import Literal

from fraudgraph.automl import AutoMLError, train_and_compare
from fraudgraph.explainability import (
    ExplainabilityError,
    diagnose_partition,
    permutation_importance,
)
from fraudgraph.graph import (
    GraphConfig,
    GraphError,
    build_historical_graph_features,
    build_transaction_graph,
)
from fraudgraph.ingestion import profile_dataset
from fraudgraph.ingestion.errors import DatasetIngestionError
from fraudgraph.ingestion.schemas import TabularDataset
from fraudgraph.orchestration.adapters import _adapt_collected_phase_result, adapt_profile
from fraudgraph.orchestration.analysis_plan import AnalysisPlan
from fraudgraph.orchestration.config import InvestigationConfig
from fraudgraph.orchestration.errors import EvidenceValidationError, OrchestrationError
from fraudgraph.orchestration.schemas import Evidence, InvestigationRequest
from fraudgraph.preprocessing import PreprocessingError, prepare_dataset, split_dataset
from fraudgraph.preprocessing.schemas import PreprocessedData
from fraudgraph.temporal import (
    AnomalyError,
    TemporalError,
    engineer_temporal_features,
    fit_anomaly_detector,
    score_anomaly_detector,
)

AnalysisState = Literal["not_requested", "completed", "skipped", "failed"]
_ANALYSES = tuple(name for name, _ in AnalysisPlan().selections)


@dataclass(frozen=True)
class AnalysisStatus:
    """Bounded outcome metadata for one planned operation."""

    analysis: str
    status: AnalysisState
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.analysis, str) or self.analysis not in _ANALYSES:
            raise OrchestrationError("analysis status name is not supported.")
        if not isinstance(self.status, str) or self.status not in {
            "not_requested",
            "completed",
            "skipped",
            "failed",
        }:
            raise OrchestrationError("analysis status must be a supported literal value.")
        if self.status in {"skipped", "failed"}:
            if not isinstance(self.reason, str) or not self.reason or len(self.reason) > 300:
                raise OrchestrationError(
                    "skipped and failed analysis statuses require a short safe reason."
                )
        elif self.reason is not None:
            raise OrchestrationError(
                "completed and not_requested statuses cannot include a reason."
            )


@dataclass(frozen=True)
class EvidenceCollectionResult:
    """Safe output; runtime datasets, matrices, and models are not retained."""

    evidence: tuple[Evidence, ...]
    statuses: tuple[AnalysisStatus, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, tuple) or len(self.evidence) > len(_ANALYSES):
            raise OrchestrationError("collection evidence must be a bounded tuple.")
        if any(not isinstance(item, Evidence) for item in self.evidence):
            raise OrchestrationError("collection evidence must contain Evidence objects only.")
        if not isinstance(self.statuses, tuple) or len(self.statuses) != len(_ANALYSES):
            raise OrchestrationError("collection statuses must cover every analysis exactly once.")
        if any(not isinstance(item, AnalysisStatus) for item in self.statuses):
            raise OrchestrationError(
                "collection statuses must contain AnalysisStatus objects only."
            )
        if tuple(item.analysis for item in self.statuses) != _ANALYSES:
            raise OrchestrationError(
                "collection statuses must use the complete stable analysis order."
            )
        evidence_ids = tuple(item.evidence_id for item in self.evidence)
        if len(set(evidence_ids)) != len(evidence_ids):
            raise OrchestrationError("collection evidence IDs must be unique.")

    def to_dict(self) -> dict[str, object]:
        """Serialize aggregate evidence and statuses, never source records."""
        return {
            "evidence": [item.to_dict() for item in self.evidence],
            "analyses": [
                {"analysis": item.analysis, "status": item.status, "reason": item.reason}
                for item in self.statuses
            ],
        }


def collect_evidence(
    request: InvestigationRequest,
    plan: AnalysisPlan,
    *,
    config: InvestigationConfig | None = None,
) -> EvidenceCollectionResult:
    """Run selected Phase APIs and return validated, sanitized Stage A evidence.

    Calls are deterministic and local. This function never opens a dataset path,
    imports CrewAI, returns source rows, or changes the input dataset.
    """
    if not isinstance(request, InvestigationRequest):
        raise OrchestrationError("request must be a validated InvestigationRequest.")
    if not isinstance(plan, AnalysisPlan):
        raise OrchestrationError("plan must be a validated AnalysisPlan.")
    settings = config or InvestigationConfig()
    if not isinstance(settings, InvestigationConfig):
        raise OrchestrationError("config must be an InvestigationConfig.")

    statuses = {name: AnalysisStatus(name, "not_requested") for name in _ANALYSES}
    evidence: list[Evidence] = []
    dataset = request.dataset
    target = request.target_column

    if plan.run_profile:
        try:
            profile = profile_dataset(dataset, target_column=target)
            evidence.append(
                adapt_profile(
                    profile,
                    dataset,
                    request.investigation_id,
                    settings,
                    target,
                    method="deterministic",
                )
            )
            statuses["profile"] = AnalysisStatus("profile", "completed")
        except Exception as exc:
            statuses["profile"] = _failed_status("profile", exc)

    prepared: PreprocessedData | None = None
    split_result = None
    if plan.run_preprocessing:
        if target is None:
            statuses["preprocessing"] = AnalysisStatus(
                "preprocessing", "skipped", "No target_column was selected in the request."
            )
            statuses["splitting"] = AnalysisStatus(
                "splitting", "skipped", "No target_column was selected in the request."
            )
        else:
            try:
                prepared = prepare_dataset(
                    dataset,
                    target,
                    preprocessing_config=plan.preprocessing_config,
                    split_config=plan.split_config,
                )
                split_result = prepared.split
                evidence.append(
                    _adapt_collected_phase_result(
                        prepared, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["preprocessing"] = AnalysisStatus("preprocessing", "completed")
                statuses["splitting"] = AnalysisStatus("splitting", "completed")
                if plan.run_splitting:
                    evidence.append(
                        _adapt_collected_phase_result(
                            prepared.split, dataset, request.investigation_id, settings, target
                        )
                    )
            except Exception as exc:
                statuses["preprocessing"] = _failed_status("preprocessing", exc)
                statuses["splitting"] = _failed_status("splitting", exc)
    elif plan.run_splitting:
        if target is None:
            statuses["splitting"] = AnalysisStatus(
                "splitting", "skipped", "No target_column was selected in the request."
            )
        else:
            try:
                split_result = split_dataset(dataset, target, config=plan.split_config)
                evidence.append(
                    _adapt_collected_phase_result(
                        split_result, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["splitting"] = AnalysisStatus("splitting", "completed")
            except Exception as exc:
                statuses["splitting"] = _failed_status("splitting", exc)

    automl_result = None
    if plan.run_automl:
        if prepared is None:
            statuses["automl"] = _dependency_skipped("automl", "preprocessing")
        elif prepared.split.target_task != "classification":
            statuses["automl"] = AnalysisStatus(
                "automl", "skipped", "Phase 3 supports classification targets only."
            )
        else:
            try:
                automl_result = train_and_compare(
                    prepared,
                    config=plan.automl_config,
                    threshold_config=plan.threshold_config,
                    optuna_config=plan.optuna_config,
                )
                evidence.append(
                    _adapt_collected_phase_result(
                        automl_result, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["automl"] = AnalysisStatus("automl", "completed")
            except Exception as exc:
                statuses["automl"] = _failed_status("automl", exc)

    if plan.run_diagnostics:
        if prepared is None or automl_result is None:
            dependency = "automl" if prepared is not None else "preprocessing"
            statuses["diagnostics"] = _dependency_skipped("diagnostics", dependency)
        else:
            try:
                report = diagnose_partition(
                    automl_result.model_bundle,
                    prepared,
                    partition=plan.diagnostic_partition,
                    raw_dataset=dataset,
                    calibration_bins=plan.calibration_bins,
                )
                evidence.append(
                    _adapt_collected_phase_result(
                        report, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["diagnostics"] = AnalysisStatus("diagnostics", "completed")
            except Exception as exc:
                statuses["diagnostics"] = _failed_status("diagnostics", exc)

    if plan.run_permutation_importance:
        if prepared is None or automl_result is None:
            dependency = "automl" if prepared is not None else "preprocessing"
            statuses["permutation_importance"] = _dependency_skipped(
                "permutation_importance", dependency
            )
        else:
            try:
                result = permutation_importance(
                    automl_result.model_bundle, prepared, config=plan.permutation_config
                )
                evidence.append(
                    _adapt_collected_phase_result(
                        result, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["permutation_importance"] = AnalysisStatus(
                    "permutation_importance", "completed"
                )
            except Exception as exc:
                statuses["permutation_importance"] = _failed_status("permutation_importance", exc)

    if plan.run_static_graph:
        reason = _graph_mapping_problem(dataset, plan.graph_config, historical=False)
        if reason:
            statuses["static_graph"] = AnalysisStatus("static_graph", "skipped", reason)
        else:
            try:
                result = build_transaction_graph(dataset, plan.graph_config)
                evidence.append(
                    _adapt_collected_phase_result(
                        result, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["static_graph"] = AnalysisStatus("static_graph", "completed")
            except Exception as exc:
                statuses["static_graph"] = _failed_status("static_graph", exc)

    split = prepared.split if prepared is not None else split_result
    partition_requested = plan.run_preprocessing or plan.run_splitting
    split_dependency = "preprocessing" if plan.run_preprocessing else "splitting"
    can_run_unpartitioned = not partition_requested and plan.allow_unpartitioned_features
    if plan.run_historical_graph_features:
        if partition_requested and split is None:
            statuses["historical_graph_features"] = _dependency_skipped(
                "historical_graph_features", split_dependency
            )
        elif split is None and not can_run_unpartitioned:
            statuses["historical_graph_features"] = AnalysisStatus(
                "historical_graph_features",
                "skipped",
                "A Phase 2 split is required for partition-isolated graph features.",
            )
        else:
            reason = _graph_mapping_problem(dataset, plan.graph_config, historical=True)
            if reason:
                statuses["historical_graph_features"] = AnalysisStatus(
                    "historical_graph_features", "skipped", reason
                )
            else:
                try:
                    result = build_historical_graph_features(
                        dataset, plan.graph_config, split=split
                    )
                    evidence.append(
                        _adapt_collected_phase_result(
                            result, dataset, request.investigation_id, settings, target
                        )
                    )
                    statuses["historical_graph_features"] = AnalysisStatus(
                        "historical_graph_features", "completed"
                    )
                except Exception as exc:
                    statuses["historical_graph_features"] = _failed_status(
                        "historical_graph_features", exc
                    )

    if plan.run_temporal_features:
        if partition_requested and split is None:
            statuses["temporal_features"] = _dependency_skipped(
                "temporal_features", split_dependency
            )
        elif split is None and not can_run_unpartitioned:
            statuses["temporal_features"] = AnalysisStatus(
                "temporal_features",
                "skipped",
                "A Phase 2 split is required for partition-isolated temporal features.",
            )
        elif _missing_temporal_columns(dataset, plan.temporal_config):
            statuses["temporal_features"] = AnalysisStatus(
                "temporal_features",
                "skipped",
                "One or more configured temporal columns are absent from the dataset.",
            )
        else:
            try:
                result = engineer_temporal_features(dataset, plan.temporal_config, split=split)
                evidence.append(
                    _adapt_collected_phase_result(
                        result, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["temporal_features"] = AnalysisStatus("temporal_features", "completed")
            except Exception as exc:
                statuses["temporal_features"] = _failed_status("temporal_features", exc)

    if plan.run_anomaly_detection:
        if target is None:
            statuses["anomaly_detection"] = AnalysisStatus(
                "anomaly_detection",
                "skipped",
                "The existing anomaly API requires a Phase 2 split, which requires "
                "a selected target.",
            )
        elif split is None:
            statuses["anomaly_detection"] = _dependency_skipped(
                "anomaly_detection", split_dependency
            )
        elif set(plan.anomaly_features) - set(dataset.columns):
            statuses["anomaly_detection"] = AnalysisStatus(
                "anomaly_detection",
                "skipped",
                "One or more selected anomaly features are absent from the dataset.",
            )
        elif target in plan.anomaly_features:
            statuses["anomaly_detection"] = AnalysisStatus(
                "anomaly_detection", "skipped", "The target column cannot be an anomaly feature."
            )
        else:
            try:
                detector = fit_anomaly_detector(
                    dataset,
                    split,
                    plan.anomaly_features,
                    algorithm=plan.anomaly_algorithm,
                    config=plan.anomaly_config,
                )
                report = score_anomaly_detector(
                    detector,
                    dataset,
                    split=split,
                    partition=plan.anomaly_partition,
                )
                evidence.append(
                    _adapt_collected_phase_result(
                        report, dataset, request.investigation_id, settings, target
                    )
                )
                statuses["anomaly_detection"] = AnalysisStatus("anomaly_detection", "completed")
            except Exception as exc:
                statuses["anomaly_detection"] = _failed_status("anomaly_detection", exc)

    return EvidenceCollectionResult(tuple(evidence), tuple(statuses[name] for name in _ANALYSES))


def _graph_mapping_problem(
    dataset: TabularDataset, config: GraphConfig | None, *, historical: bool
) -> str | None:
    if not isinstance(config, GraphConfig):
        return "No GraphConfig with caller-supplied column mappings was provided."
    if historical and config.timestamp_column is None:
        return "Historical graph features require an explicit timestamp-column mapping."
    role_names = {"account", "device", "merchant", "transaction", "ip"}
    mappings = tuple(
        (role, column)
        for role, column in config.column_mappings
        if role in role_names and column is not None
    )
    if not mappings:
        return "No graph entity or transaction column mapping was configured."
    if any(column not in dataset.columns for _, column in mappings):
        return "One or more configured graph columns are absent from the dataset."
    if historical and config.timestamp_column not in dataset.columns:
        return "The configured historical graph timestamp column is absent from the dataset."
    return None


def _missing_temporal_columns(dataset: TabularDataset, temporal_config) -> bool:
    if temporal_config is None:
        return True
    required = {
        name
        for name in (
            temporal_config.timestamp_column,
            temporal_config.account_column,
            temporal_config.amount_column,
            temporal_config.merchant_column,
            temporal_config.device_column,
        )
        if name is not None
    }
    return not required <= set(dataset.columns)


def _dependency_skipped(analysis: str, dependency: str) -> AnalysisStatus:
    return AnalysisStatus(
        analysis, "skipped", f"The selected {dependency} prerequisite did not complete."
    )


def _failed_status(analysis: str, exc: Exception) -> AnalysisStatus:
    if isinstance(exc, EvidenceValidationError):
        reason = "The Phase result failed Stage A evidence validation; raw details are withheld."
    elif isinstance(exc, DatasetIngestionError):
        reason = "Phase 1 dataset profiling failed validation or a configured limit."
    elif isinstance(exc, PreprocessingError):
        reason = "Phase 2 splitting or preprocessing requirements were not met."
    elif isinstance(exc, AutoMLError):
        reason = "Phase 3 model training or evaluation did not complete."
    elif isinstance(exc, ExplainabilityError):
        reason = "Phase 4 diagnostics or permutation analysis did not complete."
    elif isinstance(exc, GraphError):
        reason = "Phase 5 graph requirements or resource limits were not met."
    elif isinstance(exc, TemporalError):
        reason = "Phase 6 timestamp or temporal-feature requirements were not met."
    elif isinstance(exc, AnomalyError):
        reason = "Phase 6 anomaly fitting or scoring requirements were not met."
    else:
        reason = (
            f"The {analysis.replace('_', ' ')} operation failed ({type(exc).__name__}); "
            "exception details are withheld."
        )
    return AnalysisStatus(analysis, "failed", reason[:300])

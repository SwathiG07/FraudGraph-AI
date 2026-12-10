"""Explicit, validated selection of deterministic Phase 1–6 analyses."""

from dataclasses import dataclass
from typing import Literal

from fraudgraph.automl import AutoMLConfig, OptunaConfig, ThresholdConfig
from fraudgraph.explainability import PermutationConfig
from fraudgraph.graph import GraphConfig
from fraudgraph.orchestration.errors import OrchestrationError
from fraudgraph.preprocessing import PreprocessingConfig, SplitConfig
from fraudgraph.temporal import AnomalyConfig, TemporalFeatureConfig

DiagnosticPartition = Literal["validation", "test"]
AnomalyPartition = Literal["validation", "test"]
AnomalyAlgorithm = Literal["isolation_forest", "lof", "statistical"]


@dataclass(frozen=True)
class AnalysisPlan:
    """Select operations and supply all mappings/configuration explicitly.

    Phase 1–6 work is opt-in. ``run_preprocessing`` also creates the Phase 2
    split used by model, graph, temporal, and anomaly operations. ``run_splitting``
    selects the standalone splitter when preprocessing is not requested. Historical
    graph and temporal features may run without that split only when
    ``allow_unpartitioned_features`` is explicitly enabled; their source APIs
    then mark the output exploratory and unsafe for predictive fitting.
    """

    run_profile: bool = False
    run_splitting: bool = False
    run_preprocessing: bool = False
    run_automl: bool = False
    run_diagnostics: bool = False
    run_permutation_importance: bool = False
    run_static_graph: bool = False
    run_historical_graph_features: bool = False
    run_temporal_features: bool = False
    run_anomaly_detection: bool = False
    preprocessing_config: PreprocessingConfig | None = None
    split_config: SplitConfig | None = None
    automl_config: AutoMLConfig | None = None
    threshold_config: ThresholdConfig | None = None
    optuna_config: OptunaConfig | None = None
    diagnostic_partition: DiagnosticPartition = "test"
    calibration_bins: int = 10
    permutation_config: PermutationConfig | None = None
    graph_config: GraphConfig | None = None
    temporal_config: TemporalFeatureConfig | None = None
    anomaly_features: tuple[str, ...] = ()
    anomaly_algorithm: AnomalyAlgorithm = "isolation_forest"
    anomaly_config: AnomalyConfig | None = None
    anomaly_partition: AnomalyPartition = "test"
    allow_unpartitioned_features: bool = False

    def __post_init__(self) -> None:
        for field in (
            "run_profile",
            "run_splitting",
            "run_preprocessing",
            "run_automl",
            "run_diagnostics",
            "run_permutation_importance",
            "run_static_graph",
            "run_historical_graph_features",
            "run_temporal_features",
            "run_anomaly_detection",
            "allow_unpartitioned_features",
        ):
            if type(getattr(self, field)) is not bool:
                raise OrchestrationError(f"{field} must be a boolean.")

        for field, expected in (
            ("preprocessing_config", PreprocessingConfig),
            ("split_config", SplitConfig),
            ("automl_config", AutoMLConfig),
            ("threshold_config", ThresholdConfig),
            ("optuna_config", OptunaConfig),
            ("permutation_config", PermutationConfig),
            ("graph_config", GraphConfig),
            ("temporal_config", TemporalFeatureConfig),
            ("anomaly_config", AnomalyConfig),
        ):
            value = getattr(self, field)
            if value is not None and not isinstance(value, expected):
                raise OrchestrationError(f"{field} must be a {expected.__name__} or None.")

        if self.run_automl and not self.run_preprocessing:
            raise OrchestrationError("run_automl requires run_preprocessing=True.")
        if (self.run_diagnostics or self.run_permutation_importance) and not self.run_automl:
            raise OrchestrationError(
                "Diagnostics and permutation importance require run_automl=True."
            )
        if self.run_anomaly_detection and not (self.run_preprocessing or self.run_splitting):
            raise OrchestrationError(
                "Anomaly detection requires run_preprocessing=True or run_splitting=True "
                "to provide a Phase 2 split."
            )
        if (
            (self.run_historical_graph_features or self.run_temporal_features)
            and not (self.run_preprocessing or self.run_splitting)
            and not self.allow_unpartitioned_features
        ):
            raise OrchestrationError(
                "Historical graph and temporal features require run_preprocessing=True "
                "or run_splitting=True, "
                "or explicit allow_unpartitioned_features=True for exploratory output."
            )

        if self.run_static_graph and not isinstance(self.graph_config, GraphConfig):
            raise OrchestrationError("run_static_graph requires an explicit GraphConfig.")
        if self.run_historical_graph_features:
            if not isinstance(self.graph_config, GraphConfig):
                raise OrchestrationError(
                    "run_historical_graph_features requires an explicit GraphConfig."
                )
            if self.graph_config.timestamp_column is None:
                raise OrchestrationError(
                    "Historical graph features require GraphConfig.timestamp_column."
                )
            if not any(
                getattr(self.graph_config, f"{role}_column") is not None
                for role in ("account", "device", "merchant", "ip")
            ):
                raise OrchestrationError(
                    "Historical graph features require at least one explicit entity mapping."
                )
        if self.run_temporal_features and not isinstance(
            self.temporal_config, TemporalFeatureConfig
        ):
            raise OrchestrationError(
                "run_temporal_features requires an explicit TemporalFeatureConfig."
            )

        if (
            not isinstance(self.anomaly_features, tuple)
            or any(not isinstance(name, str) or not name.strip() for name in self.anomaly_features)
            or len(set(self.anomaly_features)) != len(self.anomaly_features)
        ):
            raise OrchestrationError("anomaly_features must contain unique non-empty strings.")
        if self.run_anomaly_detection:
            if not self.anomaly_features:
                raise OrchestrationError(
                    "Anomaly detection requires unique, explicitly selected feature columns."
                )

        if not isinstance(self.diagnostic_partition, str) or self.diagnostic_partition not in {
            "validation",
            "test",
        }:
            raise OrchestrationError("diagnostic_partition must be 'validation' or 'test'.")
        if not isinstance(self.anomaly_partition, str) or self.anomaly_partition not in {
            "validation",
            "test",
        }:
            raise OrchestrationError("anomaly_partition must be 'validation' or 'test'.")
        if type(self.calibration_bins) is not int or not 2 <= self.calibration_bins <= 100:
            raise OrchestrationError("calibration_bins must be an integer in [2, 100].")
        if not isinstance(self.anomaly_algorithm, str) or self.anomaly_algorithm not in {
            "isolation_forest",
            "lof",
            "statistical",
        }:
            raise OrchestrationError(
                "anomaly_algorithm must be isolation_forest, lof, or statistical."
            )

    @property
    def selections(self) -> tuple[tuple[str, bool], ...]:
        """Stable operation names used by the collector status report."""
        return (
            ("profile", self.run_profile),
            ("splitting", self.run_splitting),
            ("preprocessing", self.run_preprocessing),
            ("automl", self.run_automl),
            ("diagnostics", self.run_diagnostics),
            ("permutation_importance", self.run_permutation_importance),
            ("static_graph", self.run_static_graph),
            ("historical_graph_features", self.run_historical_graph_features),
            ("temporal_features", self.run_temporal_features),
            ("anomaly_detection", self.run_anomaly_detection),
        )

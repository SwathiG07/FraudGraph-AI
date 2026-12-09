"""SHAP explanations, validation importance and model diagnostics."""

from fraudgraph.explainability.config import ExplainabilityConfig, PermutationConfig
from fraudgraph.explainability.diagnostics import diagnose_partition, diagnose_raw_dataset
from fraudgraph.explainability.errors import (
    ExplainabilityError,
    OptionalExplainabilityDependencyError,
)
from fraudgraph.explainability.permutation import permutation_importance
from fraudgraph.explainability.schemas import (
    DiagnosticReport,
    GlobalExplanation,
    LocalExplanation,
    PermutationImportanceResult,
)
from fraudgraph.explainability.shap_explanations import explain_global, explain_local

__all__ = [
    "DiagnosticReport",
    "ExplainabilityConfig",
    "ExplainabilityError",
    "GlobalExplanation",
    "LocalExplanation",
    "OptionalExplainabilityDependencyError",
    "PermutationConfig",
    "PermutationImportanceResult",
    "diagnose_partition",
    "diagnose_raw_dataset",
    "explain_global",
    "explain_local",
    "permutation_importance",
]

"""Safe deterministic evidence orchestration; CrewAI remains optional."""

from fraudgraph.orchestration.agentic import AgenticInvestigationResult, run_agentic_investigation
from fraudgraph.orchestration.analysis_plan import AnalysisPlan
from fraudgraph.orchestration.collection import (
    AnalysisStatus,
    EvidenceCollectionResult,
    collect_evidence,
)
from fraudgraph.orchestration.config import AgenticConfig, InvestigationConfig
from fraudgraph.orchestration.errors import EvidenceValidationError, OrchestrationError
from fraudgraph.orchestration.flow_runner import run_flow_investigation
from fraudgraph.orchestration.schemas import (
    Evidence,
    EvidenceProvenance,
    Finding,
    InvestigationReport,
    InvestigationRequest,
)
from fraudgraph.orchestration.workflow import run_offline_investigation

__all__ = [
    "AnalysisPlan",
    "AnalysisStatus",
    "AgenticConfig",
    "AgenticInvestigationResult",
    "Evidence",
    "EvidenceProvenance",
    "EvidenceValidationError",
    "EvidenceCollectionResult",
    "Finding",
    "InvestigationConfig",
    "InvestigationReport",
    "InvestigationRequest",
    "OrchestrationError",
    "run_offline_investigation",
    "run_agentic_investigation",
    "run_flow_investigation",
    "collect_evidence",
]

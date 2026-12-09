"""Deterministic offline investigation workflow."""

from fraudgraph.ingestion import profile_dataset
from fraudgraph.orchestration.adapters import adapt_phase_result, adapt_profile
from fraudgraph.orchestration.config import InvestigationConfig
from fraudgraph.orchestration.errors import EvidenceValidationError, OrchestrationError
from fraudgraph.orchestration.report import assemble_report
from fraudgraph.orchestration.schemas import InvestigationReport, InvestigationRequest


def run_offline_investigation(
    request: InvestigationRequest,
    *,
    phase_results: tuple[object, ...] = (),
    config: InvestigationConfig | None = None,
) -> InvestigationReport:
    """Profile in-memory data and assemble a deterministic report without CrewAI."""
    if not isinstance(request, InvestigationRequest):
        raise OrchestrationError("request must be a validated InvestigationRequest.")
    if request.requested_mode != "offline":
        raise OrchestrationError(
            "Agentic mode is not available in Stage A; use requested_mode='offline'."
        )
    settings = config or InvestigationConfig()
    if not isinstance(settings, InvestigationConfig):
        raise OrchestrationError("config must be an InvestigationConfig.")
    if not isinstance(phase_results, tuple) or len(phase_results) > 20:
        raise EvidenceValidationError(
            "phase_results must be a tuple containing at most 20 results."
        )
    profile = profile_dataset(request.dataset, target_column=request.target_column)
    evidence = [
        adapt_profile(
            profile,
            request.dataset,
            request.investigation_id,
            settings,
            request.target_column,
            method="deterministic",
        )
    ]
    evidence.extend(
        adapt_phase_result(
            result,
            request.dataset,
            request.investigation_id,
            settings,
            request.target_column,
        )
        for result in phase_results
    )
    ids = [item.evidence_id for item in evidence]
    if len(set(ids)) != len(ids):
        raise OrchestrationError("Duplicate evidence was supplied more than once.")
    return assemble_report(request, tuple(evidence), settings.max_findings)

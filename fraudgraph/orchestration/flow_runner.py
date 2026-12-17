"""Dependency-light entry point for the explicit CrewAI Flow workflow."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace

from fraudgraph.orchestration.agent_validation import (
    ValidatedLeadSelection,
    ValidatedObservation,
)
from fraudgraph.orchestration.agentic import (
    AgenticInvestigationResult,
    AgentReview,
    ReviewStatus,
    _revalidate_review,
)
from fraudgraph.orchestration.agents import eligible_specialists
from fraudgraph.orchestration.analysis_plan import AnalysisPlan
from fraudgraph.orchestration.collection import EvidenceCollectionResult, collect_evidence
from fraudgraph.orchestration.config import AgenticConfig, InvestigationConfig
from fraudgraph.orchestration.errors import OrchestrationError
from fraudgraph.orchestration.report import assemble_report
from fraudgraph.orchestration.schemas import InvestigationReport, InvestigationRequest

LOGGER = logging.getLogger(__name__)
_MODEL_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.:-]+$")


@dataclass
class FlowRuntimeContext:
    """Per-run objects kept off CrewAI's serialized Pydantic Flow state."""

    request: InvestigationRequest
    plan: AnalysisPlan
    config: InvestigationConfig
    agentic_config: AgenticConfig
    collection: EvidenceCollectionResult
    baseline_report: InvestigationReport
    model: str
    eligible: tuple[str, ...]
    observations: list[ValidatedObservation] = field(default_factory=list)
    lead_selections: tuple[ValidatedLeadSelection, ...] = ()
    review_status: ReviewStatus = "fallback"


def run_flow_investigation(
    request: InvestigationRequest,
    plan: AnalysisPlan,
    *,
    agentic_config: AgenticConfig,
    config: InvestigationConfig | None = None,
) -> AgenticInvestigationResult:
    """Collect deterministic evidence once, then optionally run the CrewAI Flow.

    The Flow is imported only after a deterministic report exists and agentic
    review is enabled, configured, and has at least one eligible specialist.
    """
    settings = _validate_request(request, plan, agentic_config, config)
    try:
        collection = collect_evidence(request, plan, config=settings)
        report = _assemble_baseline(request, collection, settings)
    except Exception as exc:
        LOGGER.warning("Flow deterministic baseline failed (error_type=%s).", type(exc).__name__)
        raise OrchestrationError(
            "The deterministic investigation baseline could not be created."
        ) from exc

    if not agentic_config.enabled:
        return AgenticInvestigationResult(
            report,
            collection,
            "not_enabled",
            "Agentic review is disabled; deterministic results were retained.",
        )

    model = agentic_config.resolve_model()
    if not isinstance(model, str) or not _MODEL_ID.fullmatch(model):
        return _make_result(
            report,
            collection,
            "fallback",
            "Provider model is missing or invalid.",
        )

    try:
        eligible = eligible_specialists(collection.evidence)
        if not eligible:
            return _make_result(
                report,
                collection,
                "no_applicable_evidence",
                "No supported specialist observation was available for lead prioritization.",
            )
        runtime = FlowRuntimeContext(
            request=request,
            plan=plan,
            config=settings,
            agentic_config=agentic_config,
            collection=collection,
            baseline_report=report,
            model=model,
            eligible=eligible,
        )
        _execute_flow(runtime)
        review = AgentReview(tuple(runtime.observations), runtime.lead_selections)
        _revalidate_review(review, collection.evidence)
        status: ReviewStatus = "completed" if runtime.observations else "no_applicable_evidence"
        reason = (
            None
            if runtime.observations
            else "No supported specialist observation was available for lead prioritization."
        )
        return _make_result(
            report,
            collection,
            status,
            reason,
            tuple(runtime.observations),
            runtime.lead_selections,
        )
    except Exception as exc:
        LOGGER.warning(
            "CrewAI Flow failed; deterministic report retained (error_type=%s).",
            type(exc).__name__,
        )
        return _make_result(
            report,
            collection,
            "fallback",
            "Agent review failed; deterministic results were retained.",
        )


def _validate_request(
    request: InvestigationRequest,
    plan: AnalysisPlan,
    agentic_config: AgenticConfig,
    config: InvestigationConfig | None,
) -> InvestigationConfig:
    if not isinstance(request, InvestigationRequest):
        raise OrchestrationError("request must be a validated InvestigationRequest.")
    if request.requested_mode != "agentic":
        raise OrchestrationError("Flow investigation requires requested_mode='agentic'.")
    if not isinstance(plan, AnalysisPlan):
        raise OrchestrationError("plan must be a validated AnalysisPlan.")
    if not isinstance(agentic_config, AgenticConfig):
        raise OrchestrationError("agentic_config must be an AgenticConfig.")
    settings = config or InvestigationConfig()
    if not isinstance(settings, InvestigationConfig):
        raise OrchestrationError("config must be an InvestigationConfig.")
    return settings


def _assemble_baseline(
    request: InvestigationRequest,
    collection: EvidenceCollectionResult,
    settings: InvestigationConfig,
) -> InvestigationReport:
    """Assemble the sole deterministic baseline and preserve agentic report semantics."""
    report = assemble_report(request, collection.evidence, settings.max_findings)
    obsolete = "Offline mode generates the dataset profile. Other phase evidence must be supplied."
    limitations = tuple(item for item in report.limitations if item != obsolete)
    limitations += (
        "This report contains only the Phase 1–6 evidence produced or supplied "
        "for this investigation.",
    )
    return replace(report, limitations=limitations)


def _execute_flow(runtime: FlowRuntimeContext) -> None:
    """Import the optional Flow implementation only when a review can run."""
    from fraudgraph.orchestration.investigation_flow import execute_investigation_flow

    execute_investigation_flow(runtime)


def _make_result(
    report: InvestigationReport,
    collection: EvidenceCollectionResult,
    status: ReviewStatus,
    reason: str | None,
    observations: tuple[ValidatedObservation, ...] = (),
    lead_selections: tuple[ValidatedLeadSelection, ...] = (),
) -> AgenticInvestigationResult:
    return AgenticInvestigationResult(
        report,
        collection,
        status,
        reason,
        observations,
        lead_selections,
    )

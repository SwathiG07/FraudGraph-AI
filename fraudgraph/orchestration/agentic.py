"""Explicit agentic investigation with deterministic baseline and atomic fallback."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import Literal

from fraudgraph.orchestration.agent_validation import (
    ValidatedLeadSelection,
    ValidatedObservation,
    validate_agent_output,
    validate_lead_output,
)
from fraudgraph.orchestration.agents import AgentReview, run_crewai_review
from fraudgraph.orchestration.analysis_plan import AnalysisPlan
from fraudgraph.orchestration.collection import EvidenceCollectionResult, collect_evidence
from fraudgraph.orchestration.config import AgenticConfig, InvestigationConfig
from fraudgraph.orchestration.errors import OrchestrationError
from fraudgraph.orchestration.report import assemble_report
from fraudgraph.orchestration.schemas import InvestigationReport, InvestigationRequest

LOGGER = logging.getLogger(__name__)
ReviewStatus = Literal["not_enabled", "completed", "no_applicable_evidence", "fallback"]
_MODEL_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.:-]+$")


@dataclass(frozen=True)
class AgenticInvestigationResult:
    """Deterministic report plus bounded status for the optional agent review."""

    report: InvestigationReport
    collection: EvidenceCollectionResult
    review_status: ReviewStatus
    review_reason: str | None = None
    observations: tuple[ValidatedObservation, ...] = ()
    lead_selections: tuple[ValidatedLeadSelection, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.report, InvestigationReport):
            raise OrchestrationError("agentic result report must be an InvestigationReport.")
        if not isinstance(self.collection, EvidenceCollectionResult):
            raise OrchestrationError(
                "agentic result collection must be an EvidenceCollectionResult."
            )
        if self.review_status not in {
            "not_enabled",
            "completed",
            "no_applicable_evidence",
            "fallback",
        }:
            raise OrchestrationError("agentic review status is not supported.")
        if self.review_reason is not None and (
            not isinstance(self.review_reason, str) or len(self.review_reason) > 300
        ):
            raise OrchestrationError("agentic review reason must be a bounded string or None.")
        if not isinstance(self.observations, tuple) or any(
            not isinstance(item, ValidatedObservation) for item in self.observations
        ):
            raise OrchestrationError("agentic observations must be validated observations.")
        if not isinstance(self.lead_selections, tuple) or any(
            not isinstance(item, ValidatedLeadSelection) for item in self.lead_selections
        ):
            raise OrchestrationError("agentic selections must be validated lead selections.")
        if self.review_status != "completed" and (self.observations or self.lead_selections):
            raise OrchestrationError("incomplete agent review output must not be retained.")
        evidence_ids = {item.evidence_id for item in self.report.evidence}
        if any(not set(item.evidence_ids) <= evidence_ids for item in self.observations):
            raise OrchestrationError("agentic observation references evidence absent from report.")
        if any(item.observation not in self.observations for item in self.lead_selections):
            raise OrchestrationError("lead selections must refer to returned observations.")

    def to_dict(self) -> dict[str, object]:
        return {
            "report": self.report.to_dict(),
            "analysis_statuses": [
                {"analysis": item.analysis, "status": item.status, "reason": item.reason}
                for item in self.collection.statuses
            ],
            "agent_review": {
                "status": self.review_status,
                "reason": self.review_reason,
                "observations": [
                    {
                        "agent": item.agent,
                        "code": item.code,
                        "evidence_ids": list(item.evidence_ids),
                    }
                    for item in self.observations
                ],
                "priority_order": [
                    {
                        "priority": item.priority,
                        "agent": item.observation.agent,
                        "code": item.observation.code,
                        "evidence_ids": list(item.observation.evidence_ids),
                    }
                    for item in self.lead_selections
                ],
            },
            "final_state": self.report.final_state,
            "fraud_determination": self.report.fraud_determination,
        }


def run_agentic_investigation(
    request: InvestigationRequest,
    plan: AnalysisPlan,
    *,
    agentic_config: AgenticConfig,
    config: InvestigationConfig | None = None,
) -> AgenticInvestigationResult:
    """Collect deterministic evidence, then explicitly invoke CrewAI or return baseline."""
    if not isinstance(request, InvestigationRequest):
        raise OrchestrationError("request must be a validated InvestigationRequest.")
    if request.requested_mode != "agentic":
        raise OrchestrationError("Agentic investigation requires requested_mode='agentic'.")
    if not isinstance(plan, AnalysisPlan):
        raise OrchestrationError("plan must be a validated AnalysisPlan.")
    if not isinstance(agentic_config, AgenticConfig):
        raise OrchestrationError("agentic_config must be an AgenticConfig.")
    settings = config or InvestigationConfig()
    if not isinstance(settings, InvestigationConfig):
        raise OrchestrationError("config must be an InvestigationConfig.")

    collection = collect_evidence(request, plan, config=settings)
    report = _assemble_collected_report(request, collection, settings)
    if not agentic_config.enabled:
        return AgenticInvestigationResult(
            report,
            collection,
            "not_enabled",
            "Agentic review is disabled; deterministic results were retained.",
        )

    model = agentic_config.resolve_model()
    if not isinstance(model, str) or not _MODEL_ID.fullmatch(model):
        return _fallback(report, collection, "Provider model is missing or invalid.")
    try:
        review = run_crewai_review(
            collection.evidence,
            model=model,
            config=agentic_config,
        )
        if not isinstance(review, AgentReview):
            raise OrchestrationError("CrewAI review returned an invalid validated result.")
        _revalidate_review(review, collection.evidence)
        evidence_ids = {item.evidence_id for item in collection.evidence}
        if any(not set(item.evidence_ids) <= evidence_ids for item in review.observations):
            raise OrchestrationError("CrewAI review referenced unknown evidence.")
        if any(item.observation not in review.observations for item in review.lead_selections):
            raise OrchestrationError("CrewAI lead output referenced unknown observations.")
    except Exception as exc:
        LOGGER.warning(
            "Agentic review failed; deterministic report retained (error_type=%s).",
            type(exc).__name__,
        )
        return _fallback(
            report, collection, "Agent review failed; deterministic results were retained."
        )

    if not review.observations:
        return AgenticInvestigationResult(
            report,
            collection,
            "no_applicable_evidence",
            "No supported specialist observation was available for lead prioritization.",
        )
    return AgenticInvestigationResult(
        report,
        collection,
        "completed",
        None,
        review.observations,
        review.lead_selections,
    )


def _assemble_collected_report(request, collection, settings):
    report = assemble_report(request, collection.evidence, settings.max_findings)
    obsolete = "Offline mode generates the dataset profile. Other phase evidence must be supplied."
    limitations = tuple(item for item in report.limitations if item != obsolete)
    limitations += (
        "This report contains only the Phase 1–6 evidence produced or supplied "
        "for this investigation.",
    )
    return replace(report, limitations=limitations)


def _fallback(report, collection, reason):
    return AgenticInvestigationResult(report, collection, "fallback", reason)


def _revalidate_review(review: AgentReview, evidence) -> None:
    """Revalidate module-boundary results before exposing any agent review output."""
    specialist_order = ("data_quality", "model_evaluation", "network_temporal")
    validated: list[ValidatedObservation] = []
    for agent in specialist_order:
        items = tuple(item for item in review.observations if item.agent == agent)
        if items:
            payload = {
                "observations": [
                    {"code": item.code, "evidence_ids": list(item.evidence_ids)} for item in items
                ]
            }
            validated.extend(validate_agent_output(agent, payload, evidence))
    if tuple(validated) != review.observations:
        raise OrchestrationError("Validated agent observations are inconsistent or out of order.")
    lead_payload = {
        "selections": [
            {
                "agent": item.observation.agent,
                "code": item.observation.code,
                "evidence_ids": list(item.observation.evidence_ids),
            }
            for item in review.lead_selections
        ]
    }
    selections = validate_lead_output(lead_payload, review.observations)
    if selections != review.lead_selections:
        raise OrchestrationError("Validated lead selections are inconsistent.")

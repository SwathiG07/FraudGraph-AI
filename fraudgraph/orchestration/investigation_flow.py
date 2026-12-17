"""Optional CrewAI Flow implementation for explicit agentic investigations.

This module imports CrewAI and Pydantic at module load. It is loaded only by the
dependency-light public runner after deterministic collection and report assembly.
"""

from __future__ import annotations

from typing import Literal

from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel, PrivateAttr

from fraudgraph.orchestration.agents import run_lead_review, run_specialist_review
from fraudgraph.orchestration.flow_runner import FlowRuntimeContext

SpecialistName = Literal["data_quality", "model_evaluation", "network_temporal"]


class InvestigationFlowState(BaseModel):
    """Small serializable lifecycle state; source and evidence objects stay private."""

    lifecycle: Literal["created", "initialized", "specialists_complete", "completed"] = "created"
    route: Literal["pending", "run_review", "skip_review", "run_lead", "finish_without_lead"] = (
        "pending"
    )
    eligible_specialists: tuple[SpecialistName, ...] = ()
    completed_specialists: tuple[SpecialistName, ...] = ()
    observation_count: int = 0
    lead_selection_count: int = 0


class InvestigationFlow(Flow[InvestigationFlowState]):
    """Sequential reviewer coordinator with un-serialized, instance-private context."""

    _runtime_context: FlowRuntimeContext = PrivateAttr()

    def __init__(self, runtime_context: FlowRuntimeContext) -> None:
        super().__init__(tracing=False)
        self._runtime_context = runtime_context

    @start()
    def initialize(self) -> str:
        context = self._runtime_context
        self.state.lifecycle = "initialized"
        self.state.eligible_specialists = context.eligible
        return "initialized"

    @router(initialize)
    def route_eligibility(self) -> Literal["run_review", "skip_review"]:
        if self._runtime_context.eligible:
            self.state.route = "run_review"
            return "run_review"
        self.state.route = "skip_review"
        self._runtime_context.review_status = "no_applicable_evidence"
        return "skip_review"

    @listen("run_review")
    def run_specialists(self) -> str:
        context = self._runtime_context
        completed: list[str] = []
        observations = []
        for agent in context.eligible:
            validated = run_specialist_review(
                agent,
                context.collection.evidence,
                model=context.model,
                config=context.agentic_config,
            )
            observations.extend(validated)
            completed.append(agent)
            self.state.completed_specialists = tuple(completed)
            self.state.observation_count = len(observations)
        context.observations.extend(observations)
        self.state.lifecycle = "specialists_complete"
        return "specialists_complete"

    @router(run_specialists)
    def route_lead(self) -> Literal["run_lead", "finish_without_lead"]:
        if _has_observations(self._runtime_context):
            self.state.route = "run_lead"
            return "run_lead"
        self._runtime_context.review_status = "no_applicable_evidence"
        self.state.route = "finish_without_lead"
        return "finish_without_lead"

    @listen("run_lead")
    def execute_lead_review(self) -> str:
        context = self._runtime_context
        context.lead_selections = run_lead_review(
            tuple(context.observations),
            context.collection.evidence,
            model=context.model,
            config=context.agentic_config,
        )
        self.state.lead_selection_count = len(context.lead_selections)
        context.review_status = "completed"
        self.state.lifecycle = "completed"
        return "review_complete"

    @listen("skip_review")
    def finish_without_eligible_specialist(self) -> str:
        self.state.lifecycle = "completed"
        return "review_skipped"

    @listen("finish_without_lead")
    def finish_without_observations(self) -> str:
        self.state.lifecycle = "completed"
        return "review_complete"


def execute_investigation_flow(runtime_context: FlowRuntimeContext) -> None:
    """Construct and synchronously execute one Flow without returning data to Flow output."""
    InvestigationFlow(runtime_context).kickoff()


def _has_observations(runtime_context: FlowRuntimeContext) -> bool:
    """Isolated router predicate, kept deterministic and easy to fault-test."""
    return bool(runtime_context.observations)

"""Optional Pydantic transport models for CrewAI structured task output.

Import this module only from the explicitly enabled CrewAI path.
"""

from pydantic import BaseModel, ConfigDict, Field


class SpecialistObservationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: str = Field(min_length=1, max_length=128)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)


class SpecialistReviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    observations: list[SpecialistObservationPayload] = Field(max_length=32)


class LeadSelectionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    agent: str = Field(min_length=1, max_length=32)
    code: str = Field(min_length=1, max_length=128)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)


class LeadReviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    selections: list[LeadSelectionPayload] = Field(max_length=32)


class EvidenceLookupPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence_id: str = Field(pattern=r"^ev-[0-9a-f]{16}$")

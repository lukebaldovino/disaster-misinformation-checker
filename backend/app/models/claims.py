from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ClaimRequest(BaseModel):
    claim: str = Field(min_length=1)

    @field_validator("claim")
    @classmethod
    def claim_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("claim must not be blank")
        return value


Verdict = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]


class EvidenceItem(BaseModel):
    text: str
    score: float | None = None
    source: str | None = None
    title: str | None = None
    date: str | None = None
    url: str | None = None
    page: int | None = None
    source_type: Literal["indexed", "live_web"] = Field(
        default="indexed",
        serialization_alias="sourceType",
    )


class GeminiAssessment(BaseModel):
    verdict: Verdict
    explanation: str = Field(min_length=1)


class ClaimAssessment(BaseModel):
    claim: str
    verdict: Verdict
    explanation: str
    evidence: list[EvidenceItem]
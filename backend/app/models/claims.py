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
SourceCategory = Literal["official_agency", "lgu", "news", "social_media", "other"]
RetrievalOrigin = Literal["pinecone", "tavily", "both"]
RelevanceLevel = Literal["high", "medium", "low"]
SourceStance = Literal["supports", "contradicts", "neutral_or_context", "irrelevant"]
StrengthLevel = Literal["STRONG", "MODERATE", "WEAK", "NONE"]


class EvidenceItem(BaseModel):
    """Internal retrieval evidence item retaining full text for backend evaluation."""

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
    agency: str | None = None
    document_id: str | None = None
    document_type: str | None = None
    content_hash: str | None = None
    is_current: bool | None = None
    published_ts: int | None = None
    valid_until: str | None = None
    valid_until_ts: int | None = None
    temporal_scope: str | None = None
    freshness_status: str | None = None
    retrieved_at: str | None = None


class SourceCitation(BaseModel):
    """Public citation-only source metadata returned to the frontend."""

    id: str
    title: str
    source_name: str
    domain: str | None = None
    url: str | None = None
    source_type: SourceCategory
    source_type_label: str
    subtitle: str
    is_official: bool
    origin: RetrievalOrigin
    relevance: RelevanceLevel | None = None
    stance: SourceStance | None = None
    date: str | None = None


class ClaimComparison(BaseModel):
    """Structured side-by-side summary comparing the claim and official sources."""

    claim_points: list[str] = Field(default_factory=list)
    source_points: list[str] = Field(default_factory=list)


class EvidenceStrength(BaseModel):
    """Quality-based evidence strength indicator for a claim assessment."""

    level: StrengthLevel
    label: str
    bars: int = Field(ge=0, le=4)
    source_count: int = Field(ge=0)
    independent_source_count: int = Field(ge=0)
    summary: str


class SourceAssessment(BaseModel):
    """LLM-evaluated relevance, stance, and corroboration grouping per source."""

    id: str
    relevance: RelevanceLevel = "medium"
    stance: SourceStance = "neutral_or_context"
    corroboration_group: str | None = None


class GeminiAssessment(BaseModel):
    verdict: Verdict
    verdict_summary: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    claim_points: list[str] = Field(default_factory=list)
    source_points: list[str] = Field(default_factory=list)
    source_assessments: list[SourceAssessment] = Field(default_factory=list)


class ClaimAssessment(BaseModel):
    claim: str
    verdict: Verdict
    verdict_summary: str
    explanation: str
    comparison: ClaimComparison
    evidence_strength: EvidenceStrength
    sources: list[SourceCitation]

import re
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

_MANILA_TZ = ZoneInfo("Asia/Manila")

CLAIM_MIN_LENGTH = 5
CLAIM_MAX_LENGTH = 1000
CLAIM_RAW_MAX_LENGTH = 4000
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ClaimRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=CLAIM_RAW_MAX_LENGTH)

    @field_validator("claim")
    @classmethod
    def validate_and_normalize_claim(cls, value: str) -> str:
        cleaned = _CONTROL_CHAR_RE.sub("", value).strip()
        if not cleaned:
            raise ValueError("claim must not be blank")
        if len(cleaned) < CLAIM_MIN_LENGTH:
            raise ValueError(
                f"claim must be at least {CLAIM_MIN_LENGTH} characters long"
            )
        if len(cleaned) > CLAIM_MAX_LENGTH:
            raise ValueError(
                f"claim must not exceed {CLAIM_MAX_LENGTH} characters"
            )
        return cleaned


Verdict = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
ThumbnailCategory = Literal[
    "Earthquake",
    "Typhoon / Tropical Cyclone",
    "Flood / Heavy Rainfall",
    "Volcano",
    "Tsunami",
    "Landslide",
    "Other / General Disaster",
]
RejectionReason = Literal["UNRELATED", "UNSAFE_INPUT"]
SourceCategory = Literal["official_agency", "lgu", "news", "social_media", "other"]
RetrievalOrigin = Literal["pinecone", "tavily", "both"]
RelevanceLevel = Literal["high", "medium", "low"]
SourceStance = Literal["supports", "contradicts", "neutral_or_context", "irrelevant"]
SourceRelevanceClass = Literal[
    "RELEVANT",
    "SCIENTIFIC_CONTEXT",
    "CONTEXTUAL",
    "UNRELATED",
    "OUTDATED",
]
ClaimType = Literal[
    "past_event",
    "current_event",
    "future_forecast",
    "specific_prediction",
    "official_warning",
    "general_scientific",
]
StrengthLevel = Literal["STRONG", "MODERATE", "WEAK", "NONE"]


def _clean_bounded_text(value: str, *, field_name: str, max_chars: int) -> str:
    cleaned = " ".join(_CONTROL_CHAR_RE.sub("", value).split()).strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned[:max_chars]


def _default_manila_timestamp() -> str:
    return datetime.now(_MANILA_TZ).isoformat()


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
    classification: SourceRelevanceClass = "CONTEXTUAL"
    classification_label: str = "Contextual"
    date: str | None = None


class StructuredExplanation(BaseModel):
    """Structured user-facing verification explanation."""

    summary: str = Field(min_length=1)
    evidence_assessment: str = Field(min_length=1)
    limitation: str = Field(min_length=1)

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        return _clean_bounded_text(value, field_name="explanation.summary", max_chars=600)

    @field_validator("evidence_assessment")
    @classmethod
    def validate_evidence_assessment(cls, value: str) -> str:
        return _clean_bounded_text(
            value, field_name="explanation.evidence_assessment", max_chars=1200
        )

    @field_validator("limitation")
    @classmethod
    def validate_limitation(cls, value: str) -> str:
        return _clean_bounded_text(
            value, field_name="explanation.limitation", max_chars=800
        )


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
    classification: SourceRelevanceClass | None = None
    corroboration_group: str | None = None

    @field_validator("id")
    @classmethod
    def normalize_id(cls, value: str) -> str:
        cleaned = _CONTROL_CHAR_RE.sub("", value).strip()
        if not cleaned:
            raise ValueError("source assessment id must not be blank")
        return cleaned[:32]

    @field_validator("corroboration_group")
    @classmethod
    def normalize_corroboration_group(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(_CONTROL_CHAR_RE.sub("", value).split()).strip()
        if not cleaned:
            return None
        return cleaned[:64]


class GeminiAssessment(BaseModel):
    verdict: Verdict
    verdict_summary: str = Field(min_length=1)
    explanation: StructuredExplanation
    claim_points: list[str] = Field(default_factory=list)
    source_points: list[str] = Field(default_factory=list)
    source_assessments: list[SourceAssessment] = Field(default_factory=list)

    @field_validator("verdict_summary")
    @classmethod
    def validate_verdict_summary(cls, value: str) -> str:
        return _clean_bounded_text(value, field_name="verdict_summary", max_chars=600)


class ClaimAssessment(BaseModel):
    claim: str
    verdict: Verdict
    verdict_summary: str
    explanation: StructuredExplanation
    comparison: ClaimComparison
    evidence_strength: EvidenceStrength
    claim_type: ClaimType | None = None
    sources_retrieved: int = Field(default=0, ge=0)
    relevant_sources: int = Field(default=0, ge=0)
    scientific_context_sources: int = Field(default=0, ge=0)
    verification_timestamp: str = Field(default_factory=_default_manila_timestamp)
    sources: list[SourceCitation]
    public_id: str | None = None
    created_at: str | None = None


class PublicCheckItem(BaseModel):
    """Publicly shareable verification summary stored in Latest Checks."""

    public_id: str
    claim: str
    verdict: Verdict
    summary: str
    thumbnail_category: ThumbnailCategory
    created_at: str


class RecentChecksResponse(BaseModel):
    """Paginated response for GET /api/checks/recent."""

    items: list[PublicCheckItem]
    total: int
    limit: int
    offset: int
    has_more: bool


class ClaimRejection(BaseModel):
    """Structured early-rejection payload for unrelated or unsafe inputs."""

    status: Literal["REJECTED"] = "REJECTED"
    reason_code: RejectionReason
    claim: str
    title: str
    explanation: str

"""Quality-based evidence strength calculation for claim assessments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from models.claims import (
    EvidenceStrength,
    SourceAssessment,
    SourceCitation,
    SourceRelevanceClass,
    SourceStance,
    Verdict,
)
from services.source_classifier import MergedSource

_CLASSIFICATION_LABELS: dict[SourceRelevanceClass, str] = {
    "RELEVANT": "Claim-Specific",
    "SCIENTIFIC_CONTEXT": "Scientific Context",
    "CONTEXTUAL": "Contextual",
    "OUTDATED": "Outdated",
    "UNRELATED": "Unrelated",
}
_CLASSIFICATION_ORDER: dict[SourceRelevanceClass, int] = {
    "RELEVANT": 0,
    "SCIENTIFIC_CONTEXT": 1,
    "CONTEXTUAL": 2,
    "OUTDATED": 3,
    "UNRELATED": 4,
}


def effective_classification(assessment: SourceAssessment) -> SourceRelevanceClass:
    """Resolve an explicit or inferred source relevance classification."""
    if assessment.classification is not None:
        return assessment.classification
    if assessment.stance == "irrelevant":
        return "UNRELATED"
    if assessment.stance in {"supports", "contradicts"}:
        return "RELEVANT"
    if assessment.relevance == "high":
        return "RELEVANT"
    if assessment.relevance == "low":
        return "UNRELATED"
    return "CONTEXTUAL"


def _assessment_map(
    assessments: Sequence[SourceAssessment],
) -> dict[str, SourceAssessment]:
    return {item.id: item for item in assessments}


def _cluster_key(source: MergedSource, assessment: SourceAssessment) -> str:
    group = (assessment.corroboration_group or "").strip().casefold()
    if group:
        return f"group:{group}"
    if source.domain:
        return f"domain:{source.domain.casefold()}"
    return f"source:{source.id}"


def _format_summary(label: str, source_count: int) -> str:
    noun = "source" if source_count == 1 else "sources"
    return f"{label} · {source_count} {noun}"


def build_citations_and_strength(
    *,
    verdict: Verdict,
    merged_sources: Sequence[MergedSource],
    source_assessments: Sequence[SourceAssessment],
    is_time_sensitive: bool = False,
) -> tuple[list[SourceCitation], EvidenceStrength]:
    """Classify citations transparently and compute a quality-based EvidenceStrength."""
    assessments = _assessment_map(source_assessments)

    classified_pairs: list[tuple[MergedSource, SourceAssessment, SourceRelevanceClass]] = []
    for source in merged_sources:
        assessment = assessments.get(source.id) or SourceAssessment(id=source.id)
        classification = effective_classification(assessment)
        classified_pairs.append((source, assessment, classification))

    classified_pairs.sort(key=lambda entry: _CLASSIFICATION_ORDER[entry[2]])

    citations = [
        SourceCitation(
            id=source.id,
            title=source.title,
            source_name=source.source_name,
            domain=source.domain,
            url=source.url,
            source_type=source.source_type,
            source_type_label=source.source_type_label,
            subtitle=source.subtitle,
            is_official=source.is_official,
            origin=source.origin,
            relevance=assessment.relevance,
            stance=assessment.stance,
            classification=classification,
            classification_label=_CLASSIFICATION_LABELS[classification],
            date=source.date,
        )
        for source, assessment, classification in classified_pairs
    ]

    relevant_pairs = [
        (source, assessment)
        for source, assessment, classification in classified_pairs
        if classification == "RELEVANT"
    ]
    relevant_count = len(relevant_pairs)
    scientific_context_credible = [
        (source, assessment)
        for source, assessment, classification in classified_pairs
        if classification == "SCIENTIFIC_CONTEXT"
        and source.source_type in {"official_agency", "lgu", "news"}
    ]

    if relevant_count == 0:
        if scientific_context_credible:
            context_count = len(scientific_context_credible)
            noun = "source" if context_count == 1 else "sources"
            return citations, EvidenceStrength(
                level="WEAK",
                label="Weak",
                bars=1,
                source_count=context_count,
                independent_source_count=0,
                summary=f"Weak · {context_count} scientific context {noun}",
            )
        return citations, EvidenceStrength(
            level="NONE",
            label="None",
            bars=0,
            source_count=0,
            independent_source_count=0,
            summary="None · 0 claim-specific sources",
        )

    def _is_temporally_valid_for_stance(source: MergedSource, stance: SourceStance) -> bool:
        if not is_time_sensitive:
            return True
        if stance == "supports":
            return source.freshness_status in {"current", "recent"}
        if stance == "contradicts":
            return source.freshness_status in {"current", "recent", "evergreen"}
        return False

    credible_stances: set[SourceStance] = {
        assessment.stance
        for source, assessment in relevant_pairs
        if source.source_type in {"official_agency", "lgu", "news"}
        and assessment.stance in {"supports", "contradicts"}
        and _is_temporally_valid_for_stance(source, assessment.stance)
    }
    has_conflict = "supports" in credible_stances and "contradicts" in credible_stances

    expected_stance: SourceStance | None = (
        "supports"
        if verdict == "SUPPORTED"
        else "contradicts"
        if verdict == "CONTRADICTED"
        else None
    )

    aligned_pairs = [
        (source, assessment)
        for source, assessment in relevant_pairs
        if expected_stance is not None
        and assessment.stance == expected_stance
        and _is_temporally_valid_for_stance(source, assessment.stance)
    ]

    independent_clusters = {
        _cluster_key(source, assessment) for source, assessment in aligned_pairs
    }
    independent_count = len(independent_clusters)

    if verdict == "INSUFFICIENT_EVIDENCE" or not aligned_pairs:
        return citations, EvidenceStrength(
            level="WEAK",
            label="Weak",
            bars=1,
            source_count=relevant_count,
            independent_source_count=independent_count,
            summary=_format_summary("Weak", relevant_count),
        )

    if has_conflict:
        return citations, EvidenceStrength(
            level="WEAK",
            label="Weak",
            bars=2,
            source_count=relevant_count,
            independent_source_count=independent_count,
            summary=_format_summary("Weak", relevant_count),
        )

    has_official_aligned = any(source.is_official for source, _ in aligned_pairs)
    has_news_aligned = any(
        source.source_type == "news" for source, _ in aligned_pairs
    )

    if has_official_aligned and independent_count >= 2:
        level = "STRONG"
        label = "Strong"
        bars = 4
    elif has_official_aligned or (has_news_aligned and independent_count >= 2):
        level = "MODERATE"
        label = "Moderate"
        bars = 3
    else:
        level = "WEAK"
        label = "Weak"
        bars = 2 if has_news_aligned else 1

    return citations, EvidenceStrength(
        level=level,
        label=label,
        bars=bars,
        source_count=relevant_count,
        independent_source_count=independent_count,
        summary=_format_summary(label, relevant_count),
    )

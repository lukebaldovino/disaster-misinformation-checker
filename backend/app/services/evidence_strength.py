"""Quality-based evidence strength calculation for claim assessments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from models.claims import (
    EvidenceStrength,
    SourceAssessment,
    SourceCitation,
    SourceStance,
    Verdict,
)
from services.source_classifier import MergedSource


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
) -> tuple[list[SourceCitation], EvidenceStrength]:
    """Filter relevant citations and compute a quality-based EvidenceStrength."""
    assessments = _assessment_map(source_assessments)

    relevant_pairs: list[tuple[MergedSource, SourceAssessment]] = []
    for source in merged_sources:
        assessment = assessments.get(source.id) or SourceAssessment(id=source.id)
        # Drop completely irrelevant retrieval hits from user-facing citations.
        if assessment.stance == "irrelevant":
            continue
        if assessment.relevance == "low" and assessment.stance == "neutral_or_context":
            continue
        relevant_pairs.append((source, assessment))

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
            date=source.date,
        )
        for source, assessment in relevant_pairs
    ]

    source_count = len(citations)
    if source_count == 0:
        return [], EvidenceStrength(
            level="NONE",
            label="None",
            bars=0,
            source_count=0,
            independent_source_count=0,
            summary="None · 0 sources",
        )

    credible_stances: set[SourceStance] = {
        assessment.stance
        for source, assessment in relevant_pairs
        if source.source_type in {"official_agency", "lgu", "news"}
        and assessment.stance in {"supports", "contradicts"}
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
        if expected_stance is not None and assessment.stance == expected_stance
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
            source_count=source_count,
            independent_source_count=independent_count,
            summary=_format_summary("Weak", source_count),
        )

    if has_conflict:
        return citations, EvidenceStrength(
            level="WEAK",
            label="Weak",
            bars=2,
            source_count=source_count,
            independent_source_count=independent_count,
            summary=_format_summary("Weak", source_count),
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
        source_count=source_count,
        independent_source_count=independent_count,
        summary=_format_summary(label, source_count),
    )

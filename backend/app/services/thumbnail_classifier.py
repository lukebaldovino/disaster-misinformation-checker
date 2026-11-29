"""Deterministic disaster category classifier for Latest Checks thumbnails."""

from __future__ import annotations

import re

from models.claims import ThumbnailCategory

# Priority-ordered patterns (most specific hazard types first) covering English & Filipino/Tagalog terms.
_CATEGORY_RULES: tuple[tuple[ThumbnailCategory, re.Pattern[str]], ...] = (
    (
        "Tsunami",
        re.compile(
            r"\b(?:tsunami|tidal\s+wave|sea\s+level\s+change|daluyong\s+ng\s+dagat)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Volcano",
        re.compile(
            r"\b(?:volcan(?:o|oes|ic)|bulkan|eruption|erupt(?:ing|ed)?|ashfall|ash\s+fall|"
            r"lahar|pyroclastic|magma|lava|vog|taal|mayon|kanlaon|pinatubo|bulusan|hibok)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Landslide",
        re.compile(
            r"\b(?:landslides?|mudslides?|rockslides?|sinkholes?|guho|pagguho\s+ng\s+lupa|"
            r"slope\s+failure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Earthquake",
        re.compile(
            r"\b(?:earthquakes?|lindol|aftershocks?|seismic|tremors?|magnitude\s+\d|"
            r"intensity\s+[ivx1-9]+|epicenter|fault\s+line|trench|phivolcs\s+earthquake)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Typhoon / Tropical Cyclone",
        re.compile(
            r"\b(?:super\s+typhoons?|typhoons?|bagyo(?:ng)?|tropical\s+(?:cyclone|storm|depression)|"
            r"tcws|signal\s*(?:no\.?|number|#)?\s*[1-5]|wind\s+signal|storm\s+surge|daluyong|"
            r"lpa|low\s+pressure\s+area|tropical\s+cyclone\s+bulletin)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Flood / Heavy Rainfall",
        re.compile(
            r"\b(?:flash\s+floods?|flood(?:s|ed|ing|water)?|baha(?:in)?|heavy\s+rain(?:fall)?|"
            r"rainfall\s+(?:warning|advisory)|monsoon|habagat|amihan|thunderstorm|"
            r"dam\s+(?:release|gates?|spillway|water\s+level)|angat|magat|ipo\s+dam|"
            r"la\s+mesa|marikina\s+river|orange\s+rainfall|red\s+rainfall|yellow\s+rainfall)\b",
            re.IGNORECASE,
        ),
    ),
)


def classify_thumbnail_category(claim: str, summary: str = "") -> ThumbnailCategory:
    """Classify a disaster claim into one of the predefined thumbnail categories.

    Inspects the original ``claim`` first so incidental terms in the summary do not
    override the primary hazard, falling back to ``summary`` only when the claim text
    yields ``Other / General Disaster``.
    """
    for text in (claim, summary):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        for category, pattern in _CATEGORY_RULES:
            if pattern.search(cleaned):
                return category
    return "Other / General Disaster"

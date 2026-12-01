"""Philippine timezone (Asia/Manila) temporal analysis and freshness classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

MANILA_TZ = ZoneInfo("Asia/Manila")

TemporalIntent = Literal["current_event", "historical", "evergreen"]
ClaimType = Literal[
    "past_event",
    "current_event",
    "future_forecast",
    "specific_prediction",
    "official_warning",
    "general_scientific",
]
HazardCategory = Literal[
    "earthquake",
    "volcano",
    "typhoon",
    "flood",
    "tsunami",
    "landslide",
    "general",
]
FreshnessStatus = Literal[
    "current",
    "recent",
    "evergreen",
    "undated",
    "stale",
    "expired",
    "historical",
]

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)

_CURRENT_TIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("today", re.compile(r"\btoday\b", re.IGNORECASE)),
    ("currently", re.compile(r"\bcurrently\b", re.IGNORECASE)),
    ("right now", re.compile(r"\bright\s+now\b", re.IGNORECASE)),
    ("this morning", re.compile(r"\bthis\s+morning\b", re.IGNORECASE)),
    ("this afternoon", re.compile(r"\bthis\s+afternoon\b", re.IGNORECASE)),
    ("this evening", re.compile(r"\bthis\s+evening\b", re.IGNORECASE)),
    ("tonight", re.compile(r"\btonight\b", re.IGNORECASE)),
    ("now", re.compile(r"\bas\s+of\s+now\b|\bnow\b", re.IGNORECASE)),
    ("latest", re.compile(r"\blatest\b", re.IGNORECASE)),
    ("ongoing", re.compile(r"\bongoing\b|\bactive\b", re.IGNORECASE)),
    ("ngayon", re.compile(r"\bngayon(?:g\s+araw)?\b", re.IGNORECASE)),
    ("kanina", re.compile(r"\bkanina\b|\bmamaya\b|\bkasalukuyan\b", re.IGNORECASE)),
)

_STATUS_EVENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("suspended", re.compile(r"\b(?:classes?|work)\b.*\bsuspend(?:ed)?\b|\bwalang\s+pasok\b", re.IGNORECASE)),
    ("signal", re.compile(r"\bsignal\s*(?:no\.?|number|#)?\s*[1-5]\b|\btcws\b", re.IGNORECASE)),
    ("alert level", re.compile(r"\balert\s+level\s*[0-5]\b", re.IGNORECASE)),
    ("evacuation", re.compile(r"\bevacuat(?:e|ion|ing)\b", re.IGNORECASE)),
    ("landfall", re.compile(r"\b(?:made|making)\s+landfall\b", re.IGNORECASE)),
)

_EVERGREEN_PREFIX = re.compile(
    r"^\s*(?:what\s+(?:is|are|does|do)|how\s+(?:to|do|does|can|should)|why\s+(?:do|does|is|are)|"
    r"can\s+(?:earthquakes?|volcan(?:o|oes)|typhoons?|tsunamis?|landslides?)|is\s+it\s+possible\s+to|"
    r"explain|define|meaning\s+of|checklist\s+for|tips\s+for|difference\s+between)\b",
    re.IGNORECASE,
)

_GENERAL_QUESTION_PREFIX = re.compile(
    r"^\s*(?:does|do|is|are|can|could)\b",
    re.IGNORECASE,
)

_GENERAL_SCIENTIFIC_STATEMENT_RE = re.compile(
    r"\b(?:earthquakes?|lindol|volcan(?:o|oes)|typhoons?|bagyo|tsunamis?|landslides?|aftershocks?|fault\s+lines?|floodwater)\b"
    r"[^.!?\n]{0,80}\b(?:can\s+be|cannot\s+be|can't\s+be|could\s+be|always|never|usually|typically|"
    r"generally|predicted\s+accurately|prevented|caused\s+by|cause\s+(?:a|an|destructive)?\s*tsunamis?|"
    r"safe\s+to\s+drink|before\s+they\s+happen|days?\s+(?:in\s+advance|before))\b",
    re.IGNORECASE,
)

_PUBLICATION_DATE_CUE_RE = re.compile(
    r"\b(?:published|updated|posted|issued|as\s+of|dated|date)\s*[:\-]?\s*([^\n.;]{4,45})",
    re.IGNORECASE,
)

_FUTURE_TIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tomorrow", re.compile(r"\btomorrow\b|\bbukas\b", re.IGNORECASE)),
    ("next week", re.compile(r"\bnext\s+week\b|\bsusunod\s+na\s+linggo\b", re.IGNORECASE)),
    ("next month", re.compile(r"\bnext\s+month\b|\bsusunod\s+na\s+buwan\b", re.IGNORECASE)),
    ("this weekend", re.compile(r"\bthis\s+weekend\b", re.IGNORECASE)),
    ("upcoming days", re.compile(r"\bin\s+\d+\s+(?:hours?|days?|weeks?)\b|\bsoon\b", re.IGNORECASE)),
    (
        "future verb",
        re.compile(
            r"\b(?:will\s+(?:hit|strike|happen|occur|erupt|landfall|affect|flood|bring)|"
            r"is\s+going\s+to\s+(?:hit|strike|happen|occur|erupt)|"
            r"tatama|mangyayari|sasabog)\b",
            re.IGNORECASE,
        ),
    ),
)

_PREDICTION_CUE_RE = re.compile(
    r"\b(?:predict(?:ed|ing|ion|s)?|foretold|prophecy|hula|prediksyon|the\s+big\s+one|seismic\s+gap)\b",
    re.IGNORECASE,
)

_OFFICIAL_WARNING_CUE_RE = re.compile(
    r"\b(?:signal\s*(?:no\.?|number|#)?\s*[1-5]|tcws|alert\s+level\s*[0-5]|"
    r"(?:red|orange|yellow)\s+(?:rainfall\s+)?warning|"
    r"(?:flood|flash\s+flood|rainfall|thunderstorm|storm\s+surge|lahar|landslide|tsunami|gale)\s+(?:warning|advisory)|"
    r"evacuat(?:e|ion)\s+order|classes?\s+(?:are|have\s+been)?\s*(?:suspended|cancelled|canceled)|"
    r"walang\s+pasok|(?:pagasa|phivolcs|ndrrmc|lgu)\s+(?:issued|hoisted|raised|declared|ordered))\b",
    re.IGNORECASE,
)

_TOMORROW_PATTERN = re.compile(r"\btomorrow\b|\bbukas\b", re.IGNORECASE)
_NEXT_WEEK_PATTERN = re.compile(r"\bnext\s+week\b|\bsusunod\s+na\s+linggo\b", re.IGNORECASE)

_HAZARD_PATTERNS: tuple[tuple[HazardCategory, re.Pattern[str]], ...] = (
    (
        "earthquake",
        re.compile(
            r"\b(?:earthquakes?|lindol|seismic|tremor|magnitude|aftershocks?|epicenter|fault(?:\s+line)?|the\s+big\s+one)\b",
            re.IGNORECASE,
        ),
    ),
    ("tsunami", re.compile(r"\b(?:tsunamis?|tidal\s+wave)\b", re.IGNORECASE)),
    (
        "volcano",
        re.compile(
            r"\b(?:volcan(?:o|oes|ic)|bulkan|eruption|erupt(?:ing|ed)?|ashfall|lahar|pyroclastic|taal|mayon|kanlaon|pinatubo|bulusan)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "typhoon",
        re.compile(
            r"\b(?:typhoons?|bagyo(?:ng)?|tropical\s+(?:cyclone|storm|depression)|super\s+typhoon|tcws|signal\s*(?:no\.?|number|#)?\s*[1-5]|wind\s+signal|landfall|lpa)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "flood",
        re.compile(
            r"\b(?:flood(?:s|ed|ing)?|flash\s+flood|baha(?:in)?|rainfall|heavy\s+rain|monsoon|habagat|amihan|dam\s+(?:release|gates?|spillway)|marikina\s+river)\b",
            re.IGNORECASE,
        ),
    ),
    ("landslide", re.compile(r"\b(?:landslides?|mudslides?|rockslides?|guho|sinkholes?)\b", re.IGNORECASE)),
)

_HAZARD_AGENCY: dict[HazardCategory, str] = {
    "earthquake": "PHIVOLCS",
    "tsunami": "PHIVOLCS",
    "volcano": "PHIVOLCS",
    "typhoon": "PAGASA",
    "flood": "PAGASA",
    "landslide": "MGB PHIVOLCS",
    "general": "NDRRMC PAGASA PHIVOLCS",
}

_RELATIVE_STRIP = re.compile(
    r"\b(?:today|currently|right\s+now|this\s+morning|this\s+afternoon|this\s+evening|"
    r"tonight|as\s+of\s+now|tomorrow|bukas|next\s+week|susunod\s+na\s+linggo|"
    r"ngayong\s+araw|ngayon|kanina|mamaya|kasalukuyan)\b",
    re.IGNORECASE,
)

_DAY_MONTH_YEAR = re.compile(
    rf"\b(?P<day>[0-3]?\d)\s+(?P<month>{_MONTHS})\.?\s+(?P<year>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_MONTH_DAY_YEAR = re.compile(
    rf"\b(?P<month>{_MONTHS})\.?\s+(?P<day>[0-3]?\d),?\s+(?P<year>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"\b(?P<year>(?:19|20)\d{2})[-/](?P<month>0?[1-9]|1[0-2])[-/](?P<day>[0-3]?\d)\b")
_SHORT_MDY_DASH = re.compile(r"\b(?P<month>0?[1-9]|1[0-2])-(?P<day>[0-3]?\d)-(?P<year>\d{2})\b")
_MONTH_YEAR_ONLY = re.compile(
    rf"\b(?:in|during|of|last)\s+(?P<month>{_MONTHS})\s+(?P<year>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_YEAR_ONLY = re.compile(r"\b(?:in|during|from|year)\s+(?P<year>(?:19|20)\d{2})\b", re.IGNORECASE)
_YESTERDAY_PATTERN = re.compile(r"\byesterday\b|\bkahapon\b", re.IGNORECASE)

_MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%B %d %Y",
    "%b %d, %Y",
    "%b %d %Y",
    "%m-%d-%y",
    "%m-%d-%Y",
    "%a, %d %b %Y %H:%M:%S %Z",
)


@dataclass(frozen=True)
class ClaimTemporalProfile:
    """Temporal classification and date anchors for a submitted claim."""

    claim: str
    intent: TemporalIntent
    is_time_sensitive: bool
    manila_now: datetime
    manila_date_str: str
    manila_display_datetime: str
    matched_triggers: tuple[str, ...]
    target_date: date | None
    tavily_query: str
    tavily_time_range: Literal["day", "week", "month", "year"] | None
    tavily_start_date: str | None = None
    tavily_end_date: str | None = None
    claim_type: ClaimType = "current_event"
    hazard_category: HazardCategory = "general"
    pinecone_query: str = ""
    has_explicit_day_anchor: bool = False


def now_manila() -> datetime:
    """Return the current timezone-aware datetime in Asia/Manila."""
    return datetime.now(MANILA_TZ)


def format_manila_iso(dt: datetime | None = None) -> str:
    """Return an ISO-8601 timestamp string anchored in Asia/Manila."""
    return ensure_manila(dt).isoformat()


def ensure_manila(dt: datetime | None) -> datetime:
    """Normalize a datetime to Asia/Manila, assuming UTC if naive."""
    if dt is None:
        return now_manila()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC).astimezone(MANILA_TZ)
    return dt.astimezone(MANILA_TZ)


def parse_date_to_manila(value: str | None) -> datetime | None:
    """Parse common ISO, bulletin, and news date strings into Asia/Manila datetimes."""
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split()).strip()
    if not cleaned:
        return None

    iso_candidate = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        parsed = datetime.fromisoformat(iso_candidate)
        return ensure_manila(parsed)
    except ValueError:
        pass

    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(cleaned, fmt)
            return parsed.replace(tzinfo=MANILA_TZ)
        except ValueError:
            continue

    extracted = extract_date_from_text(cleaned, None)
    if extracted is not None:
        return datetime(extracted.year, extracted.month, extracted.day, tzinfo=MANILA_TZ)
    return None


def to_epoch_seconds(value: str | datetime | None) -> int | None:
    """Convert a datetime or parseable date string to integer UTC epoch seconds."""
    dt = parse_date_to_manila(value) if isinstance(value, str) else (
        ensure_manila(value) if isinstance(value, datetime) else None
    )
    return int(dt.timestamp()) if dt is not None else None


def extract_date_from_text(text: str | None, url: str | None = None) -> date | None:
    """Conservatively extract a calendar date from URL paths or structured text."""
    for candidate in (url or "", text or ""):
        if not candidate:
            continue
        iso_match = _ISO_DATE.search(candidate)
        if iso_match:
            try:
                return date(
                    int(iso_match.group("year")),
                    int(iso_match.group("month")),
                    int(iso_match.group("day")),
                )
            except ValueError:
                pass

        dmy_match = _DAY_MONTH_YEAR.search(candidate)
        if dmy_match:
            month = _MONTH_MAP.get(dmy_match.group("month").lower())
            if month:
                try:
                    return date(int(dmy_match.group("year")), month, int(dmy_match.group("day")))
                except ValueError:
                    pass

        mdy_match = _MONTH_DAY_YEAR.search(candidate)
        if mdy_match:
            month = _MONTH_MAP.get(mdy_match.group("month").lower())
            if month:
                try:
                    return date(int(mdy_match.group("year")), month, int(mdy_match.group("day")))
                except ValueError:
                    pass

        short_match = _SHORT_MDY_DASH.search(candidate)
        if short_match:
            try:
                return date(
                    2000 + int(short_match.group("year")),
                    int(short_match.group("month")),
                    int(short_match.group("day")),
                )
            except ValueError:
                pass
    return None


def compute_valid_until(
    *,
    temporal_scope: str | None,
    issued_at: datetime | str | None,
    fallback_now: datetime | None = None,
) -> datetime | None:
    """Compute expiration datetime in Asia/Manila for expiring bulletins and forecasts."""
    anchor = (
        parse_date_to_manila(issued_at)
        if isinstance(issued_at, str)
        else ensure_manila(issued_at)
        if isinstance(issued_at, datetime)
        else ensure_manila(fallback_now)
    )
    if anchor is None:
        return None
    if temporal_scope == "daily_forecast":
        return anchor + timedelta(hours=24)
    if temporal_scope == "cyclone_bulletin":
        return anchor + timedelta(hours=12)
    if temporal_scope == "volcano_bulletin":
        return anchor + timedelta(hours=36)
    return None


def _detect_hazard_category(claim: str) -> HazardCategory:
    for category, pattern in _HAZARD_PATTERNS:
        if pattern.search(claim):
            return category
    return "general"


def _build_search_queries(
    *,
    normalized_claim: str,
    claim_type: ClaimType,
    hazard_category: HazardCategory,
    target_date: date | None,
    manila_today: date,
    has_explicit_day_anchor: bool,
) -> tuple[str, str, Literal["day", "week", "month", "year"] | None]:
    """Construct claim-type-aware queries for Pinecone and Tavily."""
    agency = _HAZARD_AGENCY[hazard_category]
    lowered = normalized_claim.casefold()
    stripped_claim = " ".join(_RELATIVE_STRIP.sub(" ", normalized_claim).split()).strip(" .?!")
    if not stripped_claim:
        stripped_claim = normalized_claim.strip(" .?!")

    if claim_type == "specific_prediction":
        if hazard_category in {"earthquake", "tsunami"}:
            fault_terms = (
                "West Valley Fault The Big One "
                if ("big one" in lowered or "valley fault" in lowered)
                else ""
            )
            pinecone_query = (
                f"{stripped_claim} {fault_terms}PHIVOLCS earthquake prediction "
                "cannot be predicted fault preparedness"
            ).strip()
            tavily_query = (
                f"PHIVOLCS {fault_terms}earthquake prediction cannot predict earthquakes "
                "official advisory"
            ).strip()
        elif hazard_category == "volcano":
            pinecone_query = f"{stripped_claim} PHIVOLCS volcano eruption prediction alert level advisory"
            tavily_query = f"PHIVOLCS {stripped_claim} volcano alert level eruption prediction"
        else:
            pinecone_query = f"{stripped_claim} {agency} official advisory prediction"
            tavily_query = f"{agency} {stripped_claim} official advisory"
        return pinecone_query, tavily_query, None

    if claim_type == "general_scientific":
        if hazard_category == "earthquake":
            pinecone_query = (
                f"{stripped_claim} PHIVOLCS earthquake prediction science cannot be predicted"
            )
            tavily_query = f"PHIVOLCS {stripped_claim} scientific consensus"
        else:
            pinecone_query = f"{stripped_claim} {agency} disaster science guide"
            tavily_query = f"{agency} {stripped_claim}"
        return pinecone_query, tavily_query, None

    if claim_type == "past_event":
        pinecone_query = f"{normalized_claim} {agency}".strip()
        tavily_query = normalized_claim
        return pinecone_query, tavily_query, None

    # current_event, future_forecast, official_warning
    is_suspension_claim = bool(
        "class" in lowered and ("suspend" in lowered or "cancel" in lowered)
        or "walang pasok" in lowered
    )
    anchor_date = target_date or manila_today
    date_phrase = anchor_date.strftime("%B %d %Y")
    if is_suspension_claim:
        pinecone_query = f"{stripped_claim} LGU DepEd suspension advisory"
    elif hazard_category == "earthquake":
        pinecone_query = f"{stripped_claim} PHIVOLCS earthquake bulletin seismic information"
    elif hazard_category == "volcano":
        pinecone_query = f"{stripped_claim} PHIVOLCS volcano bulletin alert level"
    elif hazard_category in {"typhoon", "flood"}:
        pinecone_query = f"{stripped_claim} PAGASA weather advisory bulletin"
    else:
        pinecone_query = f"{stripped_claim} {agency}".strip()

    if is_suspension_claim:
        agency_suffix = "" if any(term in lowered for term in ("lgu", "deped", "mayor", "city")) else " LGU"
    else:
        agency_suffix = "" if agency.split()[0].lower() in lowered else f" {agency.split()[0]}"

    if has_explicit_day_anchor or claim_type == "future_forecast":
        tavily_query = f"{stripped_claim} {date_phrase}{agency_suffix}".strip()
    else:
        tavily_query = f"{stripped_claim}{agency_suffix}".strip()
    return pinecone_query, tavily_query, "week"


def analyze_claim_temporality(
    claim: str,
    *,
    now: datetime | None = None,
) -> ClaimTemporalProfile:
    """Classify claim type, temporal intent, and construct Asia/Manila search queries."""
    manila_now = ensure_manila(now)
    manila_today = manila_now.date()
    normalized_claim = " ".join(claim.split()).strip()
    hazard_category = _detect_hazard_category(normalized_claim)

    triggers = [
        label for label, pattern in _CURRENT_TIME_PATTERNS if pattern.search(normalized_claim)
    ]
    future_triggers = [
        label for label, pattern in _FUTURE_TIME_PATTERNS if pattern.search(normalized_claim)
    ]
    status_triggers = [
        label for label, pattern in _STATUS_EVENT_PATTERNS if pattern.search(normalized_claim)
    ]

    explicit_date = extract_date_from_text(normalized_claim)
    has_yesterday = bool(_YESTERDAY_PATTERN.search(normalized_claim))
    has_tomorrow = bool(_TOMORROW_PATTERN.search(normalized_claim))
    has_next_week = bool(_NEXT_WEEK_PATTERN.search(normalized_claim))

    if has_yesterday and explicit_date is None:
        explicit_date = manila_today - timedelta(days=1)
        triggers.append("yesterday")
    elif has_tomorrow and explicit_date is None:
        explicit_date = manila_today + timedelta(days=1)
    elif has_next_week and explicit_date is None:
        explicit_date = manila_today + timedelta(days=7)

    month_year_match = _MONTH_YEAR_ONLY.search(normalized_claim)
    year_only_match = _YEAR_ONLY.search(normalized_claim)

    explicit_is_historical = False
    explicit_is_future = False
    if explicit_date is not None:
        day_delta = (explicit_date - manila_today).days
        if day_delta < -14:
            explicit_is_historical = True
        elif day_delta > 0:
            explicit_is_future = True
    elif month_year_match is not None:
        month = _MONTH_MAP.get(month_year_match.group("month").lower(), 1)
        year = int(month_year_match.group("year"))
        if (year, month) < (manila_today.year, manila_today.month):
            explicit_is_historical = True
        elif (year, month) > (manila_today.year, manila_today.month):
            explicit_is_future = True
    elif year_only_match is not None:
        year = int(year_only_match.group("year"))
        if year < manila_today.year:
            explicit_is_historical = True
        elif year > manila_today.year:
            explicit_is_future = True

    has_prediction_cue = bool(_PREDICTION_CUE_RE.search(normalized_claim))
    has_official_warning_cue = bool(_OFFICIAL_WARNING_CUE_RE.search(normalized_claim))
    is_evergreen_question = (
        bool(_EVERGREEN_PREFIX.search(normalized_claim))
        and not triggers
        and not future_triggers
    )
    is_general_hazard_question = (
        bool(_GENERAL_QUESTION_PREFIX.search(normalized_claim))
        and hazard_category != "general"
        and not triggers
        and not future_triggers
        and not status_triggers
        and not has_official_warning_cue
        and explicit_date is None
        and not explicit_is_historical
        and not explicit_is_future
        and not re.search(r"\b(?:occurred|happened|struck|erupted|in\s+[A-Z][a-z]+)\b", normalized_claim)
    )
    is_general_science_stmt = (
        bool(_GENERAL_SCIENTIFIC_STATEMENT_RE.search(normalized_claim))
        and not triggers
        and not future_triggers
        and not explicit_is_historical
        and not explicit_is_future
        and not has_official_warning_cue
    )

    if explicit_is_historical and not triggers and not future_triggers:
        claim_type: ClaimType = "past_event"
        intent: TemporalIntent = "historical"
        is_time_sensitive = False
    elif (
        is_evergreen_question
        or is_general_hazard_question
        or is_general_science_stmt
        or "preparedness" in normalized_claim.lower()
    ):
        claim_type = "general_scientific"
        intent = "evergreen"
        is_time_sensitive = False
    elif has_prediction_cue or (
        (future_triggers or explicit_is_future)
        and hazard_category in {"earthquake", "tsunami", "volcano"}
    ):
        claim_type = "specific_prediction"
        intent = "current_event"
        is_time_sensitive = True
    elif future_triggers or explicit_is_future:
        claim_type = "future_forecast"
        intent = "current_event"
        is_time_sensitive = True
    elif has_official_warning_cue or status_triggers:
        claim_type = "official_warning"
        intent = "current_event"
        is_time_sensitive = True
    elif triggers or (explicit_date is not None and not explicit_is_historical):
        claim_type = "current_event"
        intent = "current_event"
        is_time_sensitive = True
    else:
        claim_type = "current_event"
        intent = "current_event"
        is_time_sensitive = True

    day_anchor_triggers = {
        "today",
        "yesterday",
        "tonight",
        "this morning",
        "this afternoon",
        "this evening",
        "now",
        "ngayon",
        "kanina",
    }
    has_explicit_day_anchor = bool(
        any(t in day_anchor_triggers for t in triggers)
        or (explicit_date is not None and explicit_date <= manila_today)
    )

    target_date = explicit_date or (manila_today if intent == "current_event" else None)
    pinecone_query, tavily_query, default_time_range = _build_search_queries(
        normalized_claim=normalized_claim,
        claim_type=claim_type,
        hazard_category=hazard_category,
        target_date=target_date,
        manila_today=manila_today,
        has_explicit_day_anchor=has_explicit_day_anchor,
    )

    tavily_start_date: str | None = None
    tavily_end_date: str | None = None
    if claim_type in {"specific_prediction", "general_scientific", "past_event"}:
        tavily_time_range = None
    elif claim_type == "future_forecast":
        tavily_time_range = "week"
    elif explicit_date is not None and explicit_date <= manila_today:
        tavily_time_range = None
        tavily_start_date = (explicit_date - timedelta(days=1)).isoformat()
        tavily_end_date = (min(manila_today, explicit_date + timedelta(days=2))).isoformat()
    else:
        tavily_time_range = default_time_range

    all_triggers = tuple(dict.fromkeys([*triggers, *future_triggers, *status_triggers]))
    return ClaimTemporalProfile(
        claim=normalized_claim,
        intent=intent,
        is_time_sensitive=is_time_sensitive,
        manila_now=manila_now,
        manila_date_str=manila_today.isoformat(),
        manila_display_datetime=manila_now.strftime("%Y-%m-%d %H:%M PHT (Asia/Manila)"),
        matched_triggers=all_triggers,
        target_date=target_date,
        tavily_query=tavily_query,
        tavily_time_range=tavily_time_range,
        tavily_start_date=tavily_start_date,
        tavily_end_date=tavily_end_date,
        claim_type=claim_type,
        hazard_category=hazard_category,
        pinecone_query=pinecone_query,
        has_explicit_day_anchor=has_explicit_day_anchor,
    )


def classify_evidence_freshness(
    *,
    date_str: str | None = None,
    published_ts: int | None = None,
    valid_until: str | None = None,
    valid_until_ts: int | None = None,
    temporal_scope: str | None = None,
    is_current: bool | None = None,
    url: str | None = None,
    text: str | None = None,
    title: str | None = None,
    now: datetime | None = None,
) -> tuple[FreshnessStatus, int | None, str | None]:
    """Classify an evidence item's temporal freshness in Asia/Manila.

    Returns ``(freshness_status, age_days, resolved_iso_date)``.
    """
    manila_now = ensure_manila(now)
    now_ts = int(manila_now.timestamp())

    if temporal_scope == "evergreen_guide":
        return "evergreen", None, date_str

    if temporal_scope == "historical" or is_current is False:
        resolved = parse_date_to_manila(date_str)
        age = (manila_now.date() - resolved.date()).days if resolved else None
        return "historical", age, resolved.date().isoformat() if resolved else date_str

    resolved_valid_ts = valid_until_ts or to_epoch_seconds(valid_until)
    if resolved_valid_ts is not None and resolved_valid_ts < now_ts:
        resolved = parse_date_to_manila(date_str)
        age = (manila_now.date() - resolved.date()).days if resolved else None
        return "expired", age, resolved.date().isoformat() if resolved else date_str

    resolved_dt: datetime | None = None
    if published_ts is not None:
        resolved_dt = datetime.fromtimestamp(published_ts, tz=UTC).astimezone(MANILA_TZ)
    elif date_str:
        resolved_dt = parse_date_to_manila(date_str)

    if resolved_dt is None:
        extracted = extract_date_from_text(title, url)
        if extracted is None and text:
            cue_match = _PUBLICATION_DATE_CUE_RE.search(text)
            candidate_text = cue_match.group(1) if cue_match else text[:220]
            body_extracted = extract_date_from_text(candidate_text, None)
            if (
                body_extracted is not None
                and (manila_now.date() - body_extracted).days <= 365
            ):
                extracted = body_extracted
        if extracted is not None:
            resolved_dt = datetime(extracted.year, extracted.month, extracted.day, tzinfo=MANILA_TZ)

    if resolved_dt is None:
        return "undated", None, None

    age_days = (manila_now.date() - resolved_dt.date()).days
    iso_date = resolved_dt.date().isoformat()

    # Expiring bulletin types without explicit valid_until still age out by type.
    if temporal_scope == "daily_forecast" and age_days > 1:
        return "expired", age_days, iso_date
    if temporal_scope == "cyclone_bulletin" and age_days > 2:
        return "expired", age_days, iso_date
    if temporal_scope == "volcano_bulletin" and age_days > 3:
        return "expired", age_days, iso_date

    if age_days <= 2:
        return "current", age_days, iso_date
    if age_days <= 7:
        return "recent", age_days, iso_date
    return "stale", age_days, iso_date


def is_source_outdated_for_claim(
    *,
    freshness_status: FreshnessStatus,
    source_date: str | None,
    valid_until: str | None,
    temporal_scope: str | None,
    profile: ClaimTemporalProfile,
) -> bool:
    """Return True when a source is too old or expired to establish a time-sensitive claim."""
    if not profile.is_time_sensitive:
        return False
    if temporal_scope == "evergreen_guide" or freshness_status == "evergreen":
        return False
    if freshness_status in {"stale", "expired", "historical"}:
        return True
    if freshness_status == "undated" or profile.target_date is None:
        return False

    if not profile.has_explicit_day_anchor:
        return False

    parsed_source = parse_date_to_manila(source_date)
    if parsed_source is None:
        return False
    source_day = parsed_source.date()
    effective_anchor = min(profile.target_date, profile.manila_now.date())
    if source_day >= effective_anchor:
        return False

    parsed_valid = parse_date_to_manila(valid_until)
    if parsed_valid is not None and parsed_valid.date() >= effective_anchor:
        return False

    days_before_target = (effective_anchor - source_day).days
    if days_before_target > 1:
        return True

    day_specific_triggers = {
        "today",
        "ngayon",
        "this morning",
        "this afternoon",
        "this evening",
        "tonight",
    }
    if (
        temporal_scope not in {"cyclone_bulletin", "volcano_bulletin"}
        and any(trigger in day_specific_triggers for trigger in profile.matched_triggers)
    ):
        return True
    return False


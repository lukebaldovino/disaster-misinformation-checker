"""Philippine timezone (Asia/Manila) temporal analysis and freshness classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

MANILA_TZ = ZoneInfo("Asia/Manila")

TemporalIntent = Literal["current_event", "historical", "evergreen"]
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
    r"explain|define|meaning\s+of|checklist\s+for|tips\s+for|difference\s+between)\b",
    re.IGNORECASE,
)

_RELATIVE_STRIP = re.compile(
    r"\b(?:today|currently|right\s+now|this\s+morning|this\s+afternoon|this\s+evening|"
    r"tonight|as\s+of\s+now|ngayong\s+araw|ngayon|kanina|mamaya|kasalukuyan)\b",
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


def analyze_claim_temporality(
    claim: str,
    *,
    now: datetime | None = None,
) -> ClaimTemporalProfile:
    """Classify claim temporal intent and construct Asia/Manila search anchors."""
    manila_now = ensure_manila(now)
    manila_today = manila_now.date()
    normalized_claim = " ".join(claim.split()).strip()

    triggers = [
        label for label, pattern in _CURRENT_TIME_PATTERNS if pattern.search(normalized_claim)
    ]
    status_triggers = [
        label for label, pattern in _STATUS_EVENT_PATTERNS if pattern.search(normalized_claim)
    ]

    explicit_date = extract_date_from_text(normalized_claim)
    has_yesterday = bool(_YESTERDAY_PATTERN.search(normalized_claim))
    if has_yesterday and explicit_date is None:
        explicit_date = manila_today - timedelta(days=1)
        triggers.append("yesterday")

    month_year_match = _MONTH_YEAR_ONLY.search(normalized_claim)
    year_only_match = _YEAR_ONLY.search(normalized_claim)

    explicit_is_historical = False
    if explicit_date is not None:
        age_days = (manila_today - explicit_date).days
        if age_days > 14:
            explicit_is_historical = True
    elif month_year_match is not None:
        month = _MONTH_MAP.get(month_year_match.group("month").lower(), 1)
        year = int(month_year_match.group("year"))
        if (year, month) < (manila_today.year, manila_today.month):
            explicit_is_historical = True
    elif year_only_match is not None:
        if int(year_only_match.group("year")) < manila_today.year:
            explicit_is_historical = True

    is_evergreen_question = bool(_EVERGREEN_PREFIX.search(normalized_claim)) and not triggers

    if explicit_is_historical and not triggers:
        intent: TemporalIntent = "historical"
        is_time_sensitive = False
    elif triggers or status_triggers or (explicit_date is not None and not explicit_is_historical):
        intent = "current_event"
        is_time_sensitive = True
    elif is_evergreen_question:
        intent = "evergreen"
        is_time_sensitive = False
    else:
        intent = "evergreen" if "preparedness" in normalized_claim.lower() else "current_event"
        is_time_sensitive = intent == "current_event"

    target_date = explicit_date or (manila_today if intent == "current_event" else None)

    if intent == "current_event":
        anchor_date = target_date or manila_today
        date_phrase = anchor_date.strftime("%B %d %Y")
        base_query = _RELATIVE_STRIP.sub(" ", normalized_claim)
        base_query = " ".join(base_query.split()).strip(" .?!")
        tavily_query = f"{base_query} {date_phrase}".strip() if base_query else normalized_claim
        if explicit_date is not None:
            tavily_time_range = None
            tavily_start_date = (explicit_date - timedelta(days=1)).isoformat()
            tavily_end_date = (min(manila_today, explicit_date + timedelta(days=2))).isoformat()
        else:
            tavily_time_range = "week"
            tavily_start_date = None
            tavily_end_date = None
    else:
        tavily_query = normalized_claim
        tavily_time_range = None
        tavily_start_date = None
        tavily_end_date = None

    all_triggers = tuple(dict.fromkeys([*triggers, *status_triggers]))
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
        extracted = extract_date_from_text(f"{title or ''} {text or ''}", url)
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

    parsed_source = parse_date_to_manila(source_date)
    if parsed_source is None:
        return False
    source_day = parsed_source.date()
    if source_day >= profile.target_date:
        return False

    parsed_valid = parse_date_to_manila(valid_until)
    if parsed_valid is not None and parsed_valid.date() >= profile.target_date:
        return False

    days_before_target = (profile.target_date - source_day).days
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


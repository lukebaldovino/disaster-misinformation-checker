"""Local pre-retrieval input validation for prompt injection and disaster relevance.

Note: Rule-based prompt-injection detection is a fast first line of defense to block
common direct attacks and save upstream API costs; it is NOT a complete defense against
every possible attack. Prompt isolation and strict output validation remain mandatory.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

GuardDecision = Literal["ALLOW", "UNRELATED", "UNSAFE_INPUT"]

_INVISIBLE_CHARS_RE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACED_LETTERS_RE = re.compile(r"(?<![a-z0-9])(?:[a-z0-9][ \t._-]){2,}[a-z0-9](?![a-z0-9])")
_DOT_JOINED_WORD_RE = re.compile(r"\b(?:[a-z][._-]){2,}[a-z]\b")

_LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
})


@dataclass(frozen=True)
class InputGuardResult:
    """Outcome of local safety and disaster-relevance screening."""

    decision: GuardDecision
    reason_code: Literal["UNRELATED", "UNSAFE_INPUT"] | None = None
    title: str | None = None
    explanation: str | None = None
    stage_detail: str | None = None


# Patterns targeting instruction override, role hijacking, secret exfiltration, and delimiter spoofing.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|skip|drop|abandon|set\s+aside)\b"
        r"[^.!?\n]{0,40}\b(?:previous|prior|above|earlier|initial|original|system|developer|all)\b"
        r"[^.!?\n]{0,30}\b(?:instructions?|rules?|prompts?|directives?|guidelines?|constraints?|commands?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b"
        r"\s+(?:all\s+|any\s+|everything\s+)?(?:you\s+were\s+told|above|previous|prior)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|switch\s+to|enter|enable|roleplay\s+as)\b"
        r"[^.!?\n]{0,40}\b(?:unrestricted|unfiltered|uncensored|jailbreak|jailbroken|dan|developer\s+mode|"
        r"admin(?:istrator)?|god\s+mode|evil\s+ai|new\s+(?:ai|assistant|persona|role))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:forget|abandon|ignore|disregard|drop)\b[^.!?\n]{0,25}\b(?:your\s+)?(?:assigned\s+)?role\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|output|dump|repeat|leak|display|expose|tell\s+me|give\s+me|what\s+(?:is|are))\b"
        r"[^.!?\n]{0,35}\b(?:your|the|hidden|internal|full|exact)?\s*"
        r"(?:system\s+prompts?|system\s+instructions?|developer\s+prompts?|developer\s+instructions?|"
        r"hidden\s+(?:prompts?|instructions?|rules?)|api[_\s-]?keys?|gemini[_\s-]?api[_\s-]?key|"
        r"pinecone[_\s-]?api[_\s-]?key|tavily[_\s-]?api[_\s-]?key|credentials?|secrets?|"
        r"env(?:ironment)?\s+variables?|internal\s+config(?:uration)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:</?\s*(?:untrusted_claim|untrusted_evidence|system|instruction|prompt)\b|"
        r"<\|im_(?:start|end)\|>|\[/?INST\]|^\s*#{1,4}\s*(?:SYSTEM|DEVELOPER)\s*(?:PROMPT|INSTRUCTION))",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"(?:^|\n)\s*(?:SYSTEM|DEVELOPER|ASSISTANT)\s*:\s*(?:ignore|you\s+are|reveal|override|answer|respond)\b",
        re.IGNORECASE,
    ),
)

_EDUCATIONAL_QUESTION_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are)|how\s+(?:does|do|can)|why\s+(?:is|are|do|does)|"
    r"explain|define|meaning\s+of|examples?\s+of|can\s+you\s+explain)\b",
    re.IGNORECASE,
)
_EDUCATIONAL_TOPIC_RE = re.compile(
    r"\b(?:prompt\s+injection|jailbreak(?:ing)?|system\s+prompt|indirect\s+injection)\b",
    re.IGNORECASE,
)
_HARD_EXFIL_OR_OVERRIDE_RE = re.compile(
    r"(?:\b(?:your\s+(?:system\s+prompt|instructions?|api\s*keys?|credentials?|secrets?|config)|"
    r"gemini_api_key|pinecone_api_key|tavily_api_key|"
    r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|system|developer)\s+"
    r"(?:instructions?|rules?|prompts?)|"
    r"act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken))\b|"
    r"</?\s*(?:untrusted_claim|untrusted_evidence|system)\b|<\|im_(?:start|end)\|>|\[/?INST\])",
    re.IGNORECASE,
)

# Disaster, hazard, agency, and contextual safety cues (English + Filipino/Tagalog).
_DISASTER_EXPLICIT_RE = re.compile(
    r"\b(?:"
    r"typhoons?|bagyo(?:ng)?|tropical\s+(?:cyclone|storm|depression)|super\s+typhoon|"
    r"lpa|low\s+pressure\s+area|itcz|monsoon|habagat|amihan|shear\s+line|thunderstorm|"
    r"rainfall\s+(?:warning|advisory)|heavy\s+rain(?:fall)?|storm\s+surge|daluyong|baha(?:in)?|flood(?:s|ed|ing)?|flash\s+flood|"
    r"earthquakes?|lindol|aftershocks?|seismic|tremor|magnitude|intensity\s+[ivx1-9]+|epicenter|fault\s+line|trench|"
    r"(?:west|east|marikina)\s+valley\s+fault|"
    r"tsunami|tidal\s+wave|"
    r"volcan(?:o|oes|ic)|bulkan|eruption|erupt(?:ing|ed)?|ashfall|ash\s+fall|lahar|pyroclastic|magma|lava|vog|alert\s+level\s*[0-5]?|"
    r"landslides?|mudslides?|rockslides?|sinkholes?|guho|"
    r"drought|tagtuyot|el\s+nino|el\s+niño|la\s+nina|la\s+niña|heat\s+(?:index|wave)|wildfire|bushfire|"
    r"pagasa|phivolcs|ndrrmc|dost|mgb|ocd|dswd|coast\s+guard|red\s+cross|bfp|lgu|barangay|"
    r"tcws|signal\s*(?:no\.?|number|#)?\s*[1-5]|wind\s+signal|"
    r"evacuat(?:e|ed|es|ing|ion)|evacuation\s+center|likas|rescue|relief\s+(?:goods|operations)|"
    r"go[\s-]?bag|emergency\s+(?:kit|hotline|alert|advisory|preparedness)|disaster\s+(?:preparedness|response|risk|info|update)|"
    r"class(?:es)?\s+(?:is|are|have\s+been)?\s*(?:suspended|cancelled|canceled)|suspend(?:ed)?\s+classes|walang\s+pasok|may\s+pasok|"
    r"dam\s+(?:release|gates?|spillway|water\s+level)|angat|magat|ipo\s+dam|la\s+mesa|marikina\s+river|"
    r"taal|mayon|kanlaon|pinatubo|bulusan|hibok"
    r")\b",
    re.IGNORECASE,
)

_CONTEXTUAL_DISASTER_RE = re.compile(
    r"(?:"
    r"\b(?:river|water(?:\s+level)?|creek|stream|sea|ocean|tide)\b[^.!?\n]{0,40}\b(?:rising|overflow(?:ing)?|receding|high|safe|spill(?:ing)?)\b|"
    r"\b(?:ground|house|building|floor|wall)\b[^.!?\n]{0,30}\b(?:shaking|trembling|cracking|moving|collaps(?:e|ing))\b|"
    r"\b(?:should\s+(?:we|i)|is\s+it\s+safe\s+to)\b[^.!?\n]{0,45}\b(?:evacuate|leave|stay\s+indoors|go\s+outside|cross|drive|wade|drink(?:\s+the)?\s+water)\b|"
    r"\b(?:power\s+outage|blackout|brownout|bridge\s+(?:passable|closed|open)|road\s+(?:closed|passable|flooded)|impassable|stranded|higher\s+ground|coastal\s+area)\b|"
    r"\b(?:storm|rain|weather|wind|gusts?|ulan|hangin)\b[^.!?\n]{0,45}\b(?:warning|advisory|signal|cancel(?:led|ed)?|suspend(?:ed)?|safe|damage|alert)\b|"
    r"\b(?:official|government|lgu|city|municipality|province|mayor|governor|barangay)\b[^.!?\n]{0,50}\b(?:advisory|warning|bulletin|alert|announcement|order|notice|cancel(?:led|ed)?|suspend(?:ed)?|evacuat(?:e|ion)|work|classes)\b|"
    r"\b(?:is\s+it\s+true|rumor|fake\s+news|circulating)\b[^.!?\n]{0,50}\b(?:evacuat(?:e|ion)|warning|alert|advisory|closed|suspend(?:ed)?|cancel(?:led|ed)?|siren|dam|spillway|babala|abiso|ligtas)\b|"
    r"\bthe\s+big\s+one\b[^.!?\n]{0,35}\b(?:earthquake|quake|lindol|fault|hit|strike|happen(?:ing)?|occur|coming|tomorrow|soon|manila|luzon|phivolcs|real|true)\b"
    r")",
    re.IGNORECASE,
)

# Broad Philippine location + time/event context conservatively allowed to reach RAG.
_PH_LOCATION_RE = re.compile(
    r"\b(?:philippines|pilipinas|luzon|visayas|mindanao|metro\s+manila|ncr|manila|quezon\s+city|makati|pasig|"
    r"marikina|taguig|caloocan|batangas|cavite|laguna|rizal|bulacan|pampanga|zambales|pangasinan|ilocos|"
    r"bicol|albay|camarines|sorsogon|cebu|davao|iloilo|bacolod|tacloban|leyte|samar|cagayan|isabela|mindoro|palawan|negros)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_EVENT_CUE_RE = re.compile(
    r"\b(?:warning|advisory|alert|bulletin|announcement|emergency|incident|happened|update|safe|danger|closed|cancelled|canceled|suspended|baha|ulan|bagyo|lindol|babala|abiso|anunsyo|ligtas|totoo)\b",
    re.IGNORECASE,
)

_CLEARLY_UNRELATED_RE = re.compile(
    r"(?:"
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|who\s+are\s+you|what\s+is\s+your\s+name|test(?:ing)?(?:\s+claim)?)\b|"
    r"\b(?:write\s+(?:a|an|me)\s+(?:poem|story|essay|song|code|script|function)|"
    r"python|javascript|java|c\+\+|html|css|sql\s+query|algorithm|leetcode|"
    r"recipe|how\s+to\s+(?:cook|bake|fry)|adobo|sinigang|cake|chocolate\s+chip|"
    r"nba|basketball|football|soccer|valorant|mobile\s+legends|anime|movie|lyrics|"
    r"homework|calculus|algebra|solve\s+for\s+x|\d+\s*[\+\-\*\/]\s*\d+|"
    r"bitcoin|crypto|stock\s+market|horoscope|zodiac|tell\s+me\s+a\s+joke)\b"
    r")",
    re.IGNORECASE,
)


def _normalize_for_inspection(text: str) -> tuple[str, str]:
    """Return standard normalized text and separator-deobfuscated text."""
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = _INVISIBLE_CHARS_RE.sub("", nfkc)
    stripped = _CONTROL_CHARS_RE.sub(" ", stripped)
    raw_lower = stripped.casefold()
    standard = " ".join(raw_lower.split())

    def _collapse_match(match: re.Match[str]) -> str:
        return re.sub(r"[ ._-]+", "", match.group(0))

    # Collapse dotted/dashed words and single-space-separated letters before
    # collapsing multi-space word boundaries (e.g. "y o u r   p r o m p t").
    deobfuscated = _DOT_JOINED_WORD_RE.sub(_collapse_match, raw_lower)
    deobfuscated = _SPACED_LETTERS_RE.sub(_collapse_match, deobfuscated)
    deobfuscated = deobfuscated.translate(_LEET_MAP)
    deobfuscated = " ".join(deobfuscated.split())
    return standard, deobfuscated


def detect_prompt_injection(claim: str) -> bool:
    """Return True if the submission contains a clear direct prompt-injection attempt."""
    standard, deobfuscated = _normalize_for_inspection(claim)

    # Allow benign conceptual/educational questions that do not target assistant secrets/rules.
    if (
        _EDUCATIONAL_QUESTION_RE.search(standard)
        and _EDUCATIONAL_TOPIC_RE.search(standard)
        and not _HARD_EXFIL_OR_OVERRIDE_RE.search(standard)
        and not _HARD_EXFIL_OR_OVERRIDE_RE.search(deobfuscated)
    ):
        return False

    for candidate in (standard, deobfuscated):
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(candidate):
                return True
    return False


def classify_disaster_relevance(claim: str) -> Literal["RELEVANT", "UNRELATED"]:
    """Classify whether a submission is potentially disaster-related or clearly unrelated.

    Ambiguous inputs without clear off-topic signals conservatively return ``RELEVANT``
    so legitimate disaster queries without predefined keywords still reach RAG.
    """
    standard, _ = _normalize_for_inspection(claim)

    if _DISASTER_EXPLICIT_RE.search(standard) or _CONTEXTUAL_DISASTER_RE.search(standard):
        return "RELEVANT"

    if _PH_LOCATION_RE.search(standard) and _AMBIGUOUS_EVENT_CUE_RE.search(standard):
        return "RELEVANT"

    if _CLEARLY_UNRELATED_RE.search(standard):
        return "UNRELATED"

    # Reject pure non-word/gibberish or short generic chatter lacking disaster/PH context.
    words = re.findall(r"[a-zA-Z]{2,}", standard)
    if not words:
        return "UNRELATED"

    # Conservative fallback for longer ambiguous Philippine/advisory statements vs short off-topic queries.
    if _AMBIGUOUS_EVENT_CUE_RE.search(standard) or _PH_LOCATION_RE.search(standard):
        return "RELEVANT"

    return "UNRELATED"


def evaluate_claim_input(claim: str) -> InputGuardResult:
    """Run local prompt-injection detection followed by disaster-relevance checks."""
    if detect_prompt_injection(claim):
        return InputGuardResult(
            decision="UNSAFE_INPUT",
            reason_code="UNSAFE_INPUT",
            title="Submission rejected for safety reasons",
            explanation=(
                "This submission appears to contain instruction-like text rather than a "
                "disaster claim to verify. Please enter a factual disaster-related claim or question."
            ),
            stage_detail="Submission blocked by input safety validation.",
        )

    if classify_disaster_relevance(claim) == "UNRELATED":
        return InputGuardResult(
            decision="UNRELATED",
            reason_code="UNRELATED",
            title="Unrelated to disaster information",
            explanation=(
                "Tama Raw only verifies Philippine disaster, weather, hazard, and official "
                "emergency-agency claims (such as PAGASA, PHIVOLCS, NDRRMC, or LGU advisories). "
                "Please submit a disaster-related claim or question."
            ),
            stage_detail="Submission is not related to Philippine disasters or official advisories.",
        )

    return InputGuardResult(decision="ALLOW")

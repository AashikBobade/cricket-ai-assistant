"""Dependency-free cricket format classification and scope helpers."""

from __future__ import annotations

import re

VALID_FORMAT_SCOPES = {"ALL_FORMATS", "TEST", "ODI", "T20"}
_FORMAT_PATTERNS = (
    (r"\bodis?\b|one[- ]day(?: international)?|50[- ]over(?:s)?", "ODI"),
    (r"\bt20i?s?s?\b|twenty[- ]20|20[- ]over(?:s)?", "T20"),
    (r"\btest(?: cricket| matches?| format)?\b", "TEST"),
)

_STANDARD_OVERS_RE = re.compile(
    r"(?:"
    r"\b(?:how many|number of|standard|scheduled|maximum|full)\s+overs?\b.{0,80}"
    r"\b(?:t20i?s?|twenty[- ]20|odi|odis?|one[- ]day|test(?: cricket)?)\b"
    r"|"
    r"\b(?:overs?\s+per side|over limit|innings allocation)\b.{0,80}"
    r"\b(?:t20i?s?|twenty[- ]20|odi|odis?|one[- ]day|test(?: cricket)?)\b"
    r"|"
    r"\b(?:t20i?s?|twenty[- ]20|odi|odis?|one[- ]day|test(?: cricket)?)\b.{0,80}"
    r"\b(?:overs?\s+per side|over limit|innings allocation|how many overs|number of overs)\b"
    r"|"
    r"\bovers?\s+in\s+(?:a\s+)?(?:t20i?s?|twenty[- ]20|odi|odis?|one[- ]day|test(?: cricket)?)\b"
    r")",
    re.IGNORECASE,
)


def detect_requested_formats(question: str) -> list[str]:
    """Detect explicit formats in the order they occur in a question."""
    text = question.lower()
    found: list[tuple[int, str]] = []
    for pattern, label in _FORMAT_PATTERNS:
        match = re.search(pattern, text)
        if match:
            found.append((match.start(), label))
    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(label for _, label in found))


def is_standard_overs_question(question: str) -> bool:
    """Identify standard format allocation questions, not player bowling stats."""
    text = question.lower()
    # A query about how many overs a particular bowler delivered is a dataset
    # statistic and must remain on the SQL path.
    if re.search(r"\b(?:bowler|bowled|bowling|bowl|batter|batsman|player)\b", text):
        return False
    if _STANDARD_OVERS_RE.search(question):
        return True
    # Natural paraphrases such as "innings overs limit in a one-day international".
    has_format = bool(re.search(
        r"\b(?:t20i?s?|twenty[- ]20|odi|odis?|one[- ]day(?: international)?|test(?: cricket)?)\b",
        text,
    ))
    has_allocation = bool(re.search(
        r"\b(?:overs?|over)\b.*\b(?:limit|allocation|maximum|per side|innings|scheduled|standard)\b"
        r"|\b(?:limit|allocation|maximum|scheduled|standard)\b.*\b(?:overs?|over)\b",
        text,
    ))
    return has_format and has_allocation


def standard_overs_answer(question: str) -> str | None:
    """Return a deterministic answer for standard innings overs allocations.

    This is a format rule, not a statistic to infer from the imported delivery
    data or delegate to the local LLM.
    """
    if not is_standard_overs_question(question):
        return None

    formats = detect_requested_formats(question)
    if not formats:
        return None

    answers: list[str] = []
    if "T20" in formats:
        answers.append("T20/T20I: 20 overs per side (up to 120 legal deliveries).")
    if "ODI" in formats:
        answers.append("ODI: 50 overs per side (up to 300 legal deliveries).")
    if "TEST" in formats:
        answers.append("Test cricket: there is no fixed overs-per-side allocation; the match is time-limited.")

    if answers:
        answers.append(
            "Actual overs may be reduced because of interruptions (for example, rain), "
            "subject to the applicable competition playing conditions."
        )
    return " ".join(answers) if answers else None


def infer_document_format(filename: str) -> str:
    """Infer a format from explicit filename tokens; ambiguous docs stay global."""
    name = re.sub(r"[^a-z0-9]+", " ", (filename or "").lower()).strip()
    if re.search(r"\b(?:odi|one day|one day international|50 over|50 overs)\b", name):
        return "ODI"
    if re.search(r"\b(?:t20i?s?|twenty 20|20 over|20 overs)\b", name):
        return "T20"
    if re.search(r"\btest(?: cricket| match| matches)?\b", name):
        return "TEST"
    return "ALL_FORMATS"


def normalize_format_scope(value: str | None, filename: str = "") -> str:
    """Normalize UI/API values, including AUTO filename detection."""
    normalized = (value or "AUTO").strip().upper().replace(" ", "_")
    if normalized in {"AUTO", "AUTO_DETECT", "AUTO_DETECT_FROM_FILENAME"}:
        return infer_document_format(filename)
    if normalized not in VALID_FORMAT_SCOPES:
        raise ValueError("Format scope must be AUTO, ALL_FORMATS, TEST, ODI or T20.")
    return normalized

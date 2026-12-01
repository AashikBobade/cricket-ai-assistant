"""Evidence-derived deterministic answers and conservative RAG validation."""

from __future__ import annotations

import re
from typing import Any

from backend.cricket_formats import detect_requested_formats

FORMAT_COMPARISON_PATTERNS = (
    r"\bdifferent\b", r"\bdifferenc(?:e|es)\b", r"\bcompare\b",
    r"\bchanges?\b", r"\bversus\b", r"\bvs\.?\b",
    r"\bwhat differs\b", r"\bwhich rules differ\b", r"\bdiffer\b",
)


def _matches(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _source_citation(source: dict[str, Any]) -> str:
    filename = str(source.get("filename") or "unknown document")
    page = source.get("page_number")
    section = str(source.get("section") or "section unavailable")
    page_label = f"page {page}" if page not in (None, "") else "page unavailable"
    return f"[{filename}, {page_label}, {section}]"


def _source_for_clause(
    sources: list[dict[str, Any]],
    format_name: str | None,
    clause_pattern: str,
) -> dict[str, Any] | None:
    for source in sources:
        source_format = str(source.get("requested_format") or source.get("format_scope") or "")
        if format_name and source_format != format_name:
            continue
        section = str(source.get("section") or "")
        if re.search(clause_pattern, section, re.I):
            return source
    return None


def _render_wide_dismissal_from_evidence(question: str, sources: list[dict[str, Any]]) -> str | None:
    """Render the Wide-dismissal exception list from the retrieved clause itself."""
    lowered = question.lower()
    if not ("wide" in lowered and re.search(r"\b(dismiss|dismissed|dismissal|out)\b", lowered)):
        return None
    clause_sources = [
        source for source in sources
        if re.search(r"22\.9\s+out from a wide", str(source.get("section") or ""), re.I)
    ]
    if not clause_sources:
        return None
    text = " ".join(str(source.get("content") or "") for source in clause_sources)
    match = re.search(
        r"except\s+clause\s+35\s*\(([^)]+)\),\s*clause\s+37\s*\(([^)]+)\),\s*"
        r"clause\s+38\s*\(([^)]+)\)\s+or\s+clause\s+39\s*\(([^)]+)\)",
        text,
        re.I,
    )
    if not match:
        return None
    exceptions = [re.sub(r"\s+", " ", item.strip()) for item in match.groups()]
    exception_text = ", ".join(exceptions[:-1]) + f", or {exceptions[-1]}"
    citations = list(dict.fromkeys(_source_citation(source) for source in clause_sources))
    cite_text = " ".join(citations)
    return (
        "Yes, but only in the four exceptions listed by clause 22.9: "
        f"**{exception_text}**. When a Wide has been called, neither batter may be out "
        "in any other way under this clause. " + cite_text
    )


def _extract_format_fact(
    sources: list[dict[str, Any]],
    format_name: str,
    section_pattern: str,
    content_pattern: str,
) -> tuple[str, str] | None:
    source = _source_for_clause(sources, format_name, section_pattern)
    if not source:
        return None
    match = re.search(content_pattern, str(source.get("content") or ""), re.I | re.S)
    if not match:
        return None
    return match.group(1), _source_citation(source)


def _render_bowler_limit_from_evidence(question: str, sources: list[dict[str, Any]]) -> str | None:
    """Answer a single-format bowler quota from the exact clause 13.9 passage."""
    formats = detect_requested_formats(question)
    if len(formats) != 1:
        return None
    if not (
        re.search(r"\b(bowler|per bowler)\b", question, re.I)
        and re.search(r"\bovers?\b", question, re.I)
    ):
        return None
    value = _extract_format_fact(
        sources, formats[0], r"^13\.9\s+Number of overs per bowler",
        r"no bowler shall bowl more than\s+(\d+)\s+overs in an innings",
    )
    if not value:
        return None
    overs, citation = value
    return (
        f"Under the **{formats[0]} playing conditions**, a bowler may bowl no more than "
        f"**{overs} overs in an innings**. {citation}"
    )


def _render_format_comparison_from_evidence(question: str, sources: list[dict[str, Any]]) -> str | None:
    """Build a compact ODI/T20 comparison from matching clauses in each format."""
    formats = detect_requested_formats(question)
    if len(formats) < 2 or not _matches(FORMAT_COMPARISON_PATTERNS, question.lower()):
        return None
    # This renderer currently supports a comparison only when both independently
    # scoped source groups provide the exact clause. Missing evidence is not filled
    # from the other format or from model memory.
    facts: list[str] = []
    for section_pattern, content_pattern, label, unit in (
        (r"^13\.6\s+Duration of match", r"each innings being limited to a maximum of\s+(\d+)\s+overs", "Scheduled innings limit", "overs per side"),
        (r"^13\.9\s+Number of overs per bowler", r"no bowler shall bowl more than\s+(\d+)\s+overs in an innings", "Maximum per bowler", "overs"),
        (r"^13\.7\.2\s+Delayed or interrupted matches", r"rate of\s+([\d.]+)\s+overs per hour", "Interruption reduction rate", "overs per hour"),
    ):
        extracted: dict[str, tuple[str, str]] = {}
        for fmt in formats:
            value = _extract_format_fact(sources, fmt, section_pattern, content_pattern)
            if value:
                extracted[fmt] = value
        if len(extracted) == len(formats):
            left, right = formats[0], formats[1]
            left_value, left_cite = extracted[left]
            right_value, right_cite = extracted[right]
            facts.append(
                f"- **{label}:** {left} — **{left_value} {unit}** {left_cite}; "
                f"{right} — **{right_value} {unit}** {right_cite}."
            )
    if not facts:
        return None
    return (
        "The retrieved playing conditions establish these differences:\n\n"
        + "\n".join(facts)
        + "\n\nThis is a comparison of the provisions retrieved above, not an exhaustive list of every difference."
    )


def render_deterministic_rag_answer(question: str, sources: list[dict[str, Any]]) -> str | None:
    """Return a generic, cited extract when a generated answer cannot be verified.

    This intentionally does not map question phrases to clauses or pre-written
    answers.  It is a conservative last resort: every displayed sentence comes
    from one retrieved chunk and carries that chunk's citation.
    """
    if not sources:
        return None

    requested_formats = detect_requested_formats(question)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    # A comparison must retain an independently cited excerpt for every requested
    # format.  For other questions, rank order from retrieval remains authoritative.
    for format_name in requested_formats:
        source = next(
            (item for item in sources if str(item.get("requested_format") or "") == format_name),
            None,
        )
        if source is not None:
            source_id = str(source.get("chunk_id") or id(source))
            selected.append(source)
            selected_ids.add(source_id)
    for source in sources:
        source_id = str(source.get("chunk_id") or id(source))
        if source_id not in selected_ids:
            selected.append(source)
            selected_ids.add(source_id)
        if len(selected) >= 2:
            break

    excerpts: list[str] = []
    for source in selected[:2]:
        content = str(source.get("content") or "")
        content = re.sub(r"(?im)^\s*(section|page):[^\n]*\n?", "", content).strip()
        content = re.sub(r"\s+", " ", content)
        if not content:
            continue
        sentence = re.split(r"(?<=[.!?])\s+", content, maxsplit=1)[0].strip()
        if not sentence:
            continue
        if sentence[-1] not in ".!?":
            sentence += "."
        excerpts.append(f"- {sentence} {_source_citation(source)}")

    if not excerpts:
        return None
    return "Retrieved evidence (shown verbatim so it can be checked):\n\n" + "\n".join(excerpts)


def validate_rag_answer(question: str, answer: str, sources: list[dict[str, Any]]) -> tuple[bool, str]:
    """Apply conservative citation/provenance checks to synthesized rule answers.

    Numeric facts are checked against the source(s) cited in the same sentence,
    rather than against the union of every retrieved chunk. This prevents an
    unrelated passage containing (for example) the number 5 from legitimizing a
    false five-over claim about a different clause.
    """
    if not sources:
        return False, "no_sources"

    source_lookup = {
        (str(source.get("filename") or ""), str(source.get("page_number") or ""),
         str(source.get("section") or "")): source
        for source in sources
    }
    citation_pattern = r"\[([^\]]+?),\s*page\s+([^,\]]+),\s*([^\]]+)\]"
    all_citations = re.findall(citation_pattern, answer)
    for filename, page, section in all_citations:
        key = (filename.strip(), page.strip(), section.strip())
        if key not in source_lookup:
            return False, "citation_not_in_retrieved_sources"

    # For format comparisons, require the answer to identify and cite each format.
    formats = detect_requested_formats(question)
    if len(formats) >= 2:
        for fmt in formats:
            if not any(
                str(source.get("requested_format") or "") == fmt
                and _source_citation(source) in answer
                for source in sources
            ):
                return False, f"missing_cited_evidence_for_{fmt}"

    # Validate numeric values sentence by sentence against the sources cited in
    # that sentence. Clause numbers and page references are allowed when those
    # identifiers appear in the cited source metadata.
    sentences = [
        part.strip() for part in re.split(r"(?<=[.!?])\s+(?!\[)|\n+", answer)
        if part.strip()
    ]
    for sentence in sentences:
        narrative_text = re.sub(citation_pattern, "", sentence)
        numeric_claims = re.findall(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])", narrative_text)
        if not numeric_claims:
            continue
        citations = re.findall(citation_pattern, sentence)
        cited_sources = [
            source_lookup[(filename.strip(), page.strip(), section.strip())]
            for filename, page, section in citations
            if (filename.strip(), page.strip(), section.strip()) in source_lookup
        ]
        if not cited_sources:
            return False, "numeric_claim_without_sentence_citation"
        evidence_numbers: set[str] = set()
        for source in cited_sources:
            evidence_numbers.update(re.findall(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])", str(source.get("content") or "")))
            evidence_numbers.update(re.findall(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])", str(source.get("section") or "")))
            page = source.get("page_number")
            if page not in (None, ""):
                evidence_numbers.add(str(page))
        for value in numeric_claims:
            if value not in evidence_numbers:
                return False, f"unsupported_numeric_claim_{value}"

    if not all_citations and re.search(
        r"\b(clause|overs?|runs?|wickets?|penalty|dismissed|wide|no.ball)\b", answer, re.I
    ):
        return False, "factual_rule_answer_without_citation"
    return True, "passed"


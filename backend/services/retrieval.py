"""Format-aware hybrid retrieval with source eligibility and provenance filtering."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from backend import db
from backend.cricket_formats import detect_requested_formats
from backend.entities.resolver import expand_terminology
from backend.config import settings
from backend.services.llm import embed
from backend.services.vector_store import search as vector_search

logger = logging.getLogger("cricket.rag")

STOPWORDS = {
    "what", "are", "the", "a", "an", "of", "is", "to", "and", "between",
    "explain", "rules", "rule", "regarding", "when", "does", "do", "how",
    "happens", "happen", "with", "from", "for", "on", "in", "under", "can",
    "any", "that", "this", "than", "different", "difference",
}



def _query_variants(question: str) -> list[str]:
    """Expand cricket-law queries toward the clauses that define the requested topic."""
    lowered = question.lower().replace("-", " ")
    variants = [question]

    if "no ball" in lowered:
        variants.extend([
            "Clause 21.5 Fair delivery the feet: front foot no ball and overstepping the crease",
            "Clause 21.6 fair delivery: ball bouncing more than once or rolling along the ground; format-specific no-ball criteria",
            "Clauses 21.7 21.8 21.9: ball pitching off the pitch, dangerous short-pitched delivery and dangerous non-pitching delivery; no-ball calls",
            "Clause 21.10 (ODI) or clause 21.11 (T20): call of No ball for infringement of other Playing Conditions; wicket-keeper position, on-side fielders, fielders encroaching on pitch, dangerous deliveries and deliberate front-foot No ball",
            "Penalty for a No ball: one-run penalty awarded instantly, even if a batter is dismissed. T20 excerpt uses clause 21.15; find the corresponding ODI provision by its heading, not by assuming the same number",
            "Runs resulting from a No ball and how scored: No ball extra, bowler debit, completed runs, boundaries, byes and leg-byes. ODI excerpt uses clause 21.15; T20 excerpt uses clause 21.16",
            "No ball not to count as one of the over: T20 excerpt uses clause 21.17; retrieve and cite the matching ODI validity provision separately",
            "Clause 17.3 Validity of balls: identify whether No balls and Wides are excluded from valid balls in the exact format source; only valid balls count among the six",
        ])

    if "wide" in lowered:
        variants.extend([
            "Clause 22.1 Judging a Wide: delivery passes wide of the striker in normal batting position, outside reach of a normal cricket stroke, or above head height after pitching",
            "Clause 22.2 Call and signal of Wide ball: umpire calls Wide when the ball passes the striker's wicket; deemed Wide from the start of the bowler's delivery stride",
            "Clause 22.3 Revoking a call of Wide ball: contact with striker's bat or person before a fielder; a No ball revokes a Wide call",
            "Wide ball runs and penalty; runs resulting from a Wide and validity of balls; clause 17.3 states which deliveries count among the six valid balls",
        ])
        if any(term in lowered for term in ("dismiss", "dismissal", "out from", "be out")):
            variants.append(
                "Clause 22.9 Out from a Wide: which dismissal methods are permitted when a delivery is called Wide; can a batter be dismissed from a Wide ball"
            )
        if any(term in lowered for term in ("valid", "count", "legal delivery", "legal ball")):
            variants.append(
                "Clause 17.3 Validity of balls: a Wide and a No ball are not valid balls and do not count towards the six valid balls in an over"
            )
        if "penalty" in lowered:
            variants.append(
                "Clause 22.6 Penalty for a Wide: one-run penalty for a Wide and how additional runs are scored"
            )

    if "super over" in lowered:
        variants.extend([
            "Appendix F: Super Over procedure; procedure for a tied match, innings length, scheduled overs and number of overs per side in the Super Over",
            "Super Over playing conditions: start and duration of the one-over-per-side eliminator, batting innings, bowling restrictions and result",
        ])

    if "retired hurt" in lowered or "retiring hurt" in lowered:
        # The ICC clause is headed "25.4 Batter retiring" (not "retiring a batter").
        # This first focused variant deliberately uses words that occur together in
        # the clause body so SQLite FTS can find it with its AND-first search.
        variants.extend([
            "batter retire illness injury unavoidable cause resume innings",
            "25.4 Batter retiring: batter retire illness injury unavoidable cause resume innings retired not out",
            "Retired not out: a batter may retire because of illness or injury or any other unavoidable cause and resume the innings",
            "Playing Conditions clause on retiring a batter: retirement because of illness or injury, retired hurt, whether the batter may resume the innings",
            "Retired hurt in cricket: batter retires because of illness or injury or other unavoidable cause; resuming the innings and retired not out status",
            "Retiring a batter under the playing conditions: illness, injury, unavoidable cause, return to resume batting and how the innings is recorded",
        ])

    if "run out" in lowered or "run-out" in lowered:
        variants.append(
            "Run out: batter out of ground, wicket put down by fielder, when a batter is run out, clause 38 dismissal procedure"
        )
    if "free hit" in lowered:
        variants.append(
            "Free hit following a no ball, next delivery, dismissal restrictions, field changes"
        )
    if "appeal" in lowered or "how s that" in lowered:
        variants.extend([
            "Clause 31 Appeals: what constitutes an appeal, timing of appeals, answering appeals",
            "How's that: a fielding-side appeal asking the umpire to decide whether a batter is out",
        ])
    if "lbw" in lowered or "leg before wicket" in lowered:
        variants.extend([
            "Clause 36.1 Out LBW: conditions for a batter to be dismissed leg before wicket",
            "LBW decision sequence: fair delivery, pitching, impact, interception and whether the ball would hit the wicket",
        ])
    if len(detect_requested_formats(question)) >= 2:
        if "no ball" in lowered or "wide" in lowered or "free hit" in lowered:
            variants.append(
                "Compare ODI and T20 provisions for judging a No ball and Wide, penalty and scoring, "
                "overriding a Wide call, valid-ball counting, dismissal restrictions and free-hit consequences. "
                "Keep the source clauses separate by format."
            )
        else:
            variants.extend([
                "Scheduled innings allocation and maximum overs per side; 20 overs per innings in T20 and 50 overs per innings in ODI where stated in the playing conditions.",
                "Compare format-specific playing-condition clauses: maximum overs per bowler, powerplay overs, fielding restrictions, DRS reviews, drinks intervals, ball requirements, innings interval and super over provisions.",
            ])
    if "overs" in lowered or "over limit" in lowered:
        variants.append(
            "Scheduled number of overs per innings, maximum overs per side, innings allocation, reduced overs and revised target conditions"
        )
    if "powerplay" in lowered:
        variants.append("Powerplay overs and fielding restrictions by match format")
    if "bowler" in lowered and "over" in lowered:
        variants.append("Maximum overs that may be bowled by one bowler in an innings")

    # Expand cricket terms using the external JSON alias resource. This is entity/term
    # expansion only; the mapping contains no pre-written factual answers.
    variants.extend(expand_terminology(question)[1:])

    seen: set[str] = set()
    unique: list[str] = []
    for item in variants:
        key = re.sub(r"\s+", " ", item.lower()).strip()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:12]




def _normalize_section_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _section_target_score(section: str, targets: tuple[str, ...]) -> float:
    """Boost exact clause headings after normalizing punctuation in clause numbers.

    Previously the targets retained dots (e.g. ``22.1``) while the section text
    normalized them to spaces (``22 1``), so an apparently configured boost never
    matched. This helper keeps both sides on the same normalization.
    """
    normalized_section = _normalize_section_text(section)
    if not normalized_section:
        return 0.0
    target_matches = [
        _normalize_section_text(target)
        for target in targets
        if _normalize_section_text(target) and _normalize_section_text(target) in normalized_section
    ]
    return 0.11 if target_matches else 0.0


def _section_target_matches(section: str, targets: tuple[str, ...]) -> bool:
    return _section_target_score(section, targets) > 0.0

def _terms(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 1 and token not in STOPWORDS
    }


def hybrid_search(
    workspace_id: str,
    question: str,
    top_k: int | None = None,
    request_id: str | None = None,
    dataset_scope: str = "all",
    format_scope: str | None = None,
) -> list[dict[str, Any]]:
    """Search only documents eligible for the requested dataset and format.

    SQLite is the source of truth for document eligibility. The eligible document
    IDs are passed to Qdrant, so old vector points without new format payloads are
    still filtered correctly after the SQLite schema migration.
    """
    limit = top_k or settings.retrieval_top_k
    normalized_format = (format_scope or "ALL_FORMATS").upper()
    filter_format = None if normalized_format in {"ALL", "ALL_FORMATS"} else normalized_format
    eligible_docs = db.list_retrieval_documents(
        workspace_id=workspace_id,
        dataset_scope=dataset_scope,
        format_scope=filter_format,
    )
    document_ids = [str(item["document_id"]) for item in eligible_docs]
    document_format_by_id = {
        str(item["document_id"]): str(item.get("format_scope") or "ALL_FORMATS")
        for item in eligible_docs
    }
    if not document_ids:
        logger.info(
            "RAG_NO_ELIGIBLE_DOCUMENTS request_id=%s dataset_scope=%s format_scope=%s",
            request_id or "-", dataset_scope, normalized_format,
        )
        return []

    variants = _query_variants(question)
    vectors = embed(variants, query=True)
    scores: dict[str, float] = defaultdict(float)
    documents: dict[str, dict[str, Any]] = {}
    dense_count = 0
    lexical_count = 0

    for variant_index, (variant, vector) in enumerate(zip(variants, vectors)):
        dense = vector_search(
            workspace_id,
            vector,
            limit=settings.retrieval_dense_candidates,
            document_ids=document_ids,
        )
        lexical = db.keyword_search(
            workspace_id,
            variant,
            limit=settings.retrieval_keyword_candidates,
            dataset_scope=dataset_scope,
            format_scope=filter_format,
        )
        dense_count += len(dense)
        lexical_count += len(lexical)

        # Reciprocal-rank fusion avoids adding incomparable vector and BM25 scores.
        for ranking in (dense, lexical):
            for rank, hit in enumerate(ranking, start=1):
                chunk_id = str(hit.get("chunk_id") or "")
                if not chunk_id:
                    continue
                weight = 1.0 if variant_index == 0 else 0.75
                scores[chunk_id] += weight / (60 + rank)
                if chunk_id not in documents:
                    documents[chunk_id] = dict(hit)
                else:
                    for key, value in hit.items():
                        if value is not None and documents[chunk_id].get(key) is None:
                            documents[chunk_id][key] = value

    question_terms = _terms(question)
    expanded_terms = set().union(*(_terms(variant) for variant in variants))
    normalized_question = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    topic_phrases = [
        phrase for phrase in (
            "no ball", "wide ball", "run out", "free hit", "leg before wicket", "appeal",
            "retired hurt", "retiring a batter", "batter retiring", "retired not out", "super over",
        )
        if phrase in normalized_question
    ]
    if "retired hurt" in normalized_question or "retiring hurt" in normalized_question:
        # Treat the source's wording as evidence for the user's terminology.
        topic_phrases.extend(("batter retiring", "retired not out", "illness or injury", "unavoidable cause"))
    section_targets: tuple[str, ...] = ()
    if "wide" in normalized_question:
        if any(term in normalized_question for term in ("dismiss", "dismissal", "out from", "be out")):
            section_targets = ("22.9 out from a wide",)
        elif any(term in normalized_question for term in ("valid", "count", "legal delivery", "legal ball")):
            section_targets = ("17.3 validity of balls",)
        elif "penalty" in normalized_question:
            section_targets = ("22.6 penalty for a wide",)
        else:
            section_targets = ("22.1 judging a wide", "22.2 call and signal of wide ball", "22.3 revoking a call of wide ball")
    elif "no ball" in normalized_question:
        if "penalty" in normalized_question:
            section_targets = ("penalty for a no ball",)
        else:
            section_targets = ("21.5 fair delivery", "21.6 fair delivery", "21.10 call of no ball", "21.11 call of no ball", "runs resulting from a no ball", "no ball not to count", "17.3 validity of balls")
    elif "retired hurt" in normalized_question or "retiring hurt" in normalized_question:
        # Match the actual ICC heading and the source's recorded status wording.
        section_targets = (
            "25.4 batter retiring", "batter retiring", "retired not out",
            "retiring a batter", "retired hurt",
        )
    elif "super over" in normalized_question:
        section_targets = ("appendix f super over procedure", "super over procedure")
    elif "appeal" in normalized_question or "how s that" in normalized_question:
        section_targets = ("31.3 timing of appeals", "31.5 answering appeals", "31 appeals")
    elif "lbw" in normalized_question or "leg before wicket" in normalized_question:
        section_targets = ("36.1 out lbw", "3.4 review of lbw decisions")

    def relevance(item: dict[str, Any]) -> tuple[float, bool]:
        content = str(item.get("content", ""))
        section = str(item.get("section", ""))
        searchable = re.sub(r"[^a-z0-9]+", " ", f"{section} {content}".lower())
        section_normalized = _normalize_section_text(section)
        content_terms = _terms(searchable)
        original_overlap = len(question_terms & content_terms) / max(1, len(question_terms))
        expansion_overlap = len(expanded_terms & content_terms) / max(1, len(expanded_terms))
        phrase_match = any(phrase in searchable for phrase in topic_phrases)
        section_terms = _terms(section)
        section_bonus = 0.035 if section_terms & question_terms else 0.0
        # Exact/near-exact heading relevance helps a relevant clause outrank a generic
        # cross-reference chunk without replacing semantic or lexical retrieval.
        target_bonus = _section_target_score(section, section_targets)
        score = (
            scores[str(item.get("chunk_id"))]
            + 0.075 * original_overlap
            + 0.025 * expansion_overlap
            + (0.05 if phrase_match else 0.0)
            + section_bonus
            + target_bonus
        )
        if topic_phrases:
            relevant = phrase_match or original_overlap >= 0.22 or _section_target_matches(section, section_targets)
        else:
            relevant = original_overlap >= 0.12 or expansion_overlap >= 0.10
        relevant = relevant and score >= settings.rag_min_score
        return score, relevant

    ranked = [
        dict(documents[chunk_id], fusion_score=scores[chunk_id])
        for chunk_id in scores
    ]
    ranked = [item for item in ranked if relevance(item)[1]]
    ranked.sort(key=lambda item: relevance(item)[0], reverse=True)

    # One section/page should not crowd out all distinct evidence.
    selected: list[dict[str, Any]] = []
    seen_sections: set[tuple[str, Any, str]] = set()
    for item in ranked:
        identity = (
            str(item.get("document_id") or ""),
            item.get("page_number"),
            str(item.get("section") or ""),
        )
        if identity in seen_sections:
            continue
        seen_sections.add(identity)
        item["format_scope"] = document_format_by_id.get(
            str(item.get("document_id")), item.get("format_scope") or "ALL_FORMATS"
        )
        selected.append(item)
        if len(selected) >= limit:
            break

    logger.info(
        "RAG_SEARCH request_id=%s query=%r dataset_scope=%s format_scope=%s eligible_docs=%s "
        "variants=%s dense_hits=%s lexical_hits=%s fused=%s top=%s",
        request_id or "-", question[:180], dataset_scope, normalized_format,
        len(document_ids), len(variants), dense_count, lexical_count, len(selected),
        [
            {
                "filename": item.get("filename"),
                "format": item.get("format_scope"),
                "page": item.get("page_number"),
                "section": item.get("section"),
                "score": round(relevance(item)[0], 5),
            }
            for item in selected[:8]
        ],
    )
    return selected

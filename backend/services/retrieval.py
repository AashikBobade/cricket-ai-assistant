"""Format-aware hybrid retrieval with source eligibility and provenance filtering."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from backend import db
from backend.cricket_formats import detect_requested_formats  # compatibility re-export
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
    """Return the original wording plus terminology-registry expansions.

    Retrieval does not manufacture clause numbers, rule sentences, or topic-specific
    search strings. The only expansion is a user-maintained terminology registry,
    which bridges alternate labels to the language used in uploaded documents.
    """
    variants = expand_terminology(question)

    seen: set[str] = set()
    unique: list[str] = []
    for item in variants:
        key = re.sub(r"\s+", " ", item.lower()).strip()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:4]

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
    # Terms added by the terminology registry express source-language synonyms
    # (for example a scorecard label versus a rulebook heading). Give their exact
    # overlap a meaningful, but still query-agnostic, reranking signal so cover
    # pages with generic words cannot outrank the defining passage.
    registry_terms = set().union(*(_terms(variant) for variant in variants[1:])) - question_terms
    phrase_candidates = {
        " ".join(tokens[index:index + 2])
        for variant in variants
        for tokens in [re.findall(r"[a-z0-9]+", variant.lower())]
        for index in range(max(0, len(tokens) - 1))
        if tokens[index] not in STOPWORDS and tokens[index + 1] not in STOPWORDS
    }

    def relevance(item: dict[str, Any]) -> tuple[float, bool]:
        content = str(item.get("content", ""))
        section = str(item.get("section", ""))
        searchable = re.sub(r"[^a-z0-9]+", " ", f"{section} {content}".lower())
        content_terms = _terms(searchable)
        original_overlap = len(question_terms & content_terms) / max(1, len(question_terms))
        expansion_overlap = len(expanded_terms & content_terms) / max(1, len(expanded_terms))
        registry_overlap = len(registry_terms & content_terms) / max(1, len(registry_terms))
        phrase_match = any(phrase in searchable for phrase in phrase_candidates)
        section_terms = _terms(section)
        section_bonus = 0.035 if section_terms & question_terms else 0.0
        score = (
            scores[str(item.get("chunk_id"))]
            + 0.075 * original_overlap
            + 0.025 * expansion_overlap
            + 0.16 * registry_overlap
            + (0.05 if phrase_match else 0.0)
            + section_bonus
        )
        relevant = (
            phrase_match
            or original_overlap >= 0.12
            or expansion_overlap >= 0.10
            or registry_overlap >= 0.12
        )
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

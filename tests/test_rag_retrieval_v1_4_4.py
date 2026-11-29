"""Regression tests for the ICC 'retired hurt' retrieval terminology gap."""

from backend.services.retrieval import _query_variants, _section_target_score
from evaluation.run_rag_eval import _target_hit, _targets


def test_retired_hurt_query_includes_exact_clause_body_lexical_variant():
    variants = _query_variants("What does retired hurt mean in the playing conditions?")
    assert "batter retire illness injury unavoidable cause resume innings" in variants
    assert any("25.4 Batter retiring" in variant for variant in variants)


def test_retired_hurt_retrieval_targets_the_actual_icc_heading():
    targets = ("25.4 batter retiring", "retired not out")
    assert _section_target_score("25.4 Batter retiring", targets) > 0


def test_retired_hurt_evaluation_accepts_canonical_clause_heading():
    question = "What does retired hurt mean in the playing conditions?"
    targets = _targets(question)
    assert targets == ["25.4 batter retiring", "retired not out"]
    hit = {
        "section": "25.4 Batter retiring",
        "content": (
            "A batter may retire at any time during his innings when the ball is dead. "
            "If a batter retires because of illness, injury or any other unavoidable cause, "
            "that batter is entitled to resume his innings. If this does not happen, the "
            "batter is recorded as 'Retired - not out'."
        ),
    }
    assert _target_hit(hit, targets)


def test_retired_hurt_retrieval_keeps_user_wording_and_source_wording():
    variants = _query_variants("What does retired hurt mean in the playing conditions?")
    normalized = " ".join(variants).lower()
    assert "retired hurt" in normalized
    assert "batter retiring" in normalized
    assert "retired not out" in normalized


def test_hybrid_search_can_retrieve_the_retiring_clause_by_its_body_terms(monkeypatch):
    import backend.services.retrieval as retrieval

    query = "What does retired hurt mean in the playing conditions?"
    clause = {
        "chunk_id": "retiring-clause-chunk",
        "document_id": "icc-t20-doc",
        "filename": "ICC MENS T20 WORLD CUP 2026 PLAYING CONDITIONS.pdf",
        "page_number": 44,
        "section": "25.4 Batter retiring",
        "content": (
            "A batter may retire at any time during his innings when the ball is dead. "
            "If a batter retires because of illness, injury or any other unavoidable cause, "
            "that batter is entitled to resume his innings. If for any reason this does not "
            "happen, that batter is to be recorded as 'Retired - not out'."
        ),
        "format_scope": "T20",
    }
    monkeypatch.setattr(
        retrieval.db,
        "list_retrieval_documents",
        lambda **kwargs: [{"document_id": "icc-t20-doc", "format_scope": "T20"}],
    )
    monkeypatch.setattr(retrieval, "embed", lambda variants, query=True: [[0.0] for _ in variants])
    monkeypatch.setattr(retrieval, "vector_search", lambda *args, **kwargs: [])

    searched = []

    def fake_keyword_search(workspace_id, variant, **kwargs):
        searched.append(variant)
        if variant == "batter retire illness injury unavoidable cause resume innings":
            return [clause]
        return []

    monkeypatch.setattr(retrieval.db, "keyword_search", fake_keyword_search)
    hits = retrieval.hybrid_search("cricket", query, top_k=8)

    assert "batter retire illness injury unavoidable cause resume innings" in searched
    assert hits
    assert hits[0]["section"] == "25.4 Batter retiring"

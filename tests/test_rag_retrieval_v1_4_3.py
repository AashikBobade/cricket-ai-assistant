"""Targeted regression tests for cricket-law RAG retrieval misses."""

from backend.services.retrieval import _query_variants
from evaluation.run_rag_eval import _target_hit, _targets


def test_wide_dismissal_query_preserves_the_user_question_without_clause_injection():
    variants = _query_variants("Can a batter be dismissed from a wide ball?")
    assert variants == ["Can a batter be dismissed from a wide ball?"]


def test_wide_valid_delivery_query_does_not_inject_a_clause_number():
    variants = _query_variants("Does a wide ball count as a valid delivery?")
    assert all("clause" not in variant.casefold() for variant in variants)


def test_no_ball_penalty_query_does_not_inject_a_clause_heading():
    variants = _query_variants("What is the penalty for a no-ball?")
    assert all("clause" not in variant.casefold() for variant in variants)


def test_retired_hurt_query_uses_registry_terminology_without_a_clause_template():
    variants = _query_variants("What does retired hurt mean in the playing conditions?")
    assert any("batter retiring" in variant.lower() for variant in variants)
    assert all("25.4" not in variant for variant in variants)
    targets = _targets("What does retired hurt mean in the playing conditions?")
    hit = {
        "section": "25.4 Batter retiring",
        "content": "A batter may retire because of illness or injury and may resume the innings.",
    }
    assert _target_hit(hit, targets)


def test_super_over_is_not_misclassified_as_generic_innings_over():
    targets = _targets("What is the Super Over procedure?")
    assert targets == ["appendix f super over procedure", "super over procedure"]
    hit = {"section": "APPENDIX F: SUPER OVER PROCEDURE", "content": ""}
    assert _target_hit(hit, targets)

"""Targeted regression tests for cricket-law RAG retrieval misses."""

from backend.services.retrieval import _query_variants, _section_target_score
from evaluation.run_rag_eval import _target_hit, _targets


def test_wide_dismissal_query_expands_to_out_from_a_wide_clause():
    variants = _query_variants("Can a batter be dismissed from a wide ball?")
    assert any("22.9 Out from a Wide" in variant for variant in variants)
    assert _section_target_score("22.9 Out from a Wide", ("22.9 out from a wide",)) > 0


def test_wide_valid_delivery_query_targets_validity_of_balls():
    variants = _query_variants("Does a wide ball count as a valid delivery?")
    assert any("17.3 Validity of balls" in variant for variant in variants)
    assert _section_target_score("17.3 Validity of balls", ("17.3 validity of balls",)) > 0


def test_no_ball_penalty_query_targets_penalty_heading():
    variants = _query_variants("What is the penalty for a no-ball?")
    assert any("Penalty for a No ball" in variant for variant in variants)
    assert _section_target_score(
        "21.15 Penalty for a No ball", ("penalty for a no ball",)
    ) > 0


def test_retired_hurt_query_expands_to_retiring_a_batter_provision():
    variants = _query_variants("What does retired hurt mean in the playing conditions?")
    assert any("retiring a batter" in variant.lower() for variant in variants)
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

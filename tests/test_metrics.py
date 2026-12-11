from ragcheck.metrics import (
    forbidden_hits,
    grounding_score,
    percentile,
    source_scores,
    term_coverage,
)


def test_source_scores_perfect_partial_and_skipped():
    assert source_scores(["a"], ("a",)) == (1.0, 1.0)
    assert source_scores(["a", "b"], ("a",)) == (0.5, 1.0)
    assert source_scores(["b"], ("a", "c")) == (0.0, 0.0)
    assert source_scores(["a"], ()) == (None, None)
    assert source_scores([], ("a",)) == (0.0, 0.0)


def test_term_coverage_is_case_insensitive():
    coverage, missing = term_coverage("Refunds take 5 Business Days", ("5 business days", "14 days"))
    assert coverage == 0.5
    assert missing == ["14 days"]
    assert term_coverage("anything", ()) == (None, [])


def test_forbidden_hits():
    assert forbidden_hits("This IS covered", ("is covered", "free")) == ["is covered"]


def test_grounding_full_partial_and_empty():
    evidence = ["Refunds are issued to the original payment method within five days"]
    assert grounding_score("Refunds are issued within five days", evidence) == 1.0
    partial = grounding_score("Refunds arrive instantly via cryptocurrency", evidence)
    assert 0.0 < partial < 0.5
    assert grounding_score("it is so", evidence) is None  # no content words
    assert grounding_score("Refunds are issued", []) == 0.0


def test_percentile_nearest_rank():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert percentile(values, 50) == 5.0
    assert percentile(values, 95) == 10.0
    assert percentile([], 95) == 0.0
    assert percentile([3.0], 50) == 3.0


def test_answer_f1_exact_partial_and_none():
    from ragcheck.metrics import answer_f1

    assert answer_f1("Refunds take 5 business days", "Refunds take 5 business days") == 1.0
    partial = answer_f1("Refunds take 5 business days to reach the card", "Refunds take 5 business days")
    assert 0.5 < partial < 1.0
    assert answer_f1("Completely unrelated sentence", "Refunds take 5 business days") == 0.0
    assert answer_f1("", "x y z") == 0.0

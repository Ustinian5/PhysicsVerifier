"""The comparison is between valid root sets, before the per-paper scoring pass."""
import pytest

from scripts.summarize_position33_judges import alignment, outcome


def verdict(*ids, disposition=None, status="located"):
    tag = disposition or ("same_root" if ids else "other_claim")
    return dict(location_status=status, effective_decision=dict(disposition=tag, root_ids=list(ids)))


def test_exact_set_includes_all_roots_and_ignores_order():
    ref = verdict("E1", "E2")
    assert outcome(ref, verdict("E2", "E1")) == "exact_positive"
    assert outcome(ref, verdict("E2")) == "different_positive_sets"
    assert outcome(ref, verdict("E3")) == "different_positive_sets"
    assert outcome(ref, verdict()) == "missed_credit"


def test_opposite_names_are_not_credited_roots():
    ref = verdict("E1", disposition="opposite_claim")
    assert outcome(ref, verdict("E1")) == "extra_credit"
    assert outcome(ref, verdict(status="no_passage")) == "exact_negative"


@pytest.mark.parametrize("entry", [verdict(status="content_failure"), verdict(status="invalid_range"),
                                    verdict(status="missing_match_evidence"), verdict(disposition="unclear")])
def test_failure_cannot_match_an_empty_set(entry):
    assert outcome(verdict(), entry) == "unusable"
    with pytest.raises(ValueError):
        outcome(entry, verdict())


def test_coverage_counts_paper_and_root_together_and_keeps_unusable():
    papers = {"a": "p1", "b": "p1", "c": "p2", "d": "p2"}
    refs = dict(a=verdict("E1", "E2"), b=verdict("E1"), c=verdict("E1"), d=verdict())
    candidates = dict(refs, d=verdict(status="invalid_range"))
    result = alignment(papers, refs, candidates)
    assert result["positive_roots"] == 3 and result["multiple_roots"] == 1
    assert result["papers"] == 2 and result["exact_rate"] == .75
    with pytest.raises(ValueError):
        alignment(papers, refs, {"a": refs["a"]})

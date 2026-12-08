"""Check that archived materials and missing author returns cannot enter the pilot."""
from scripts import author_fixed33_skills as writer
from scripts.match_fixed33_rules import MATCHES
from scripts.run_solver_transfer import jobs


def test_original_scope():
    assert writer.EXPECTED == {"01", "02", "13", "17"}
    assert list(MATCHES) == list(range(1, 34))
    assert {i for i, (refs, _, _) in MATCHES.items() if not refs} == {1, 10, 13, 17}


def test_material_arms_are_isolated():
    row = dict(index=1, messages=[dict(role="system", content="solve"),
                                  dict(role="user", content="question")],
               ruleexpert="RULE", skillexpert="ORIGINAL", compact="ARCHIVED", reference="HIDDEN")
    batch = jobs(dict(rows=[row], seeds=[1]), ("pure", "ruleexpert", "skillexpert"))
    for key, body in batch.items():
        text = body["messages"][1]["content"]
        assert "HIDDEN" not in text and "ARCHIVED" not in text
        assert ("RULE" in text) == key.endswith("ruleexpert")
        assert ("ORIGINAL" in text) == key.endswith("skillexpert")

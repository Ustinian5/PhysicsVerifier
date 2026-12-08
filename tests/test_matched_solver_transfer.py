"""Small, offline protocol checks. No model or private archive required."""

import json

from scripts import matched_solver_transfer as matched
from scripts.run_solver_transfer import jobs
from scripts.score_solver_transfer import paired


def test_same_request_except_material():
    row = {
        "index": 5,
        "messages": [
            {"role": "system", "content": "solve"},
            {"role": "user", "content": "problem"},
        ],
        "reference": ["SECRET"],
        "relation": "HIDDEN",
        "experience": "tree",
        "skill": "new",
        "expert": "old",
    }
    plan = {"rows": [row], "seeds": [120701]}
    original = jobs(plan)
    fresh = jobs(plan, matched.ARMS)
    for arm in ("pure", "expert"):
        assert original["5-120701-" + arm] == fresh["5-120701-" + arm]
    request = fresh["5-120701-skill"]
    assert request["messages"][1]["content"].endswith("\nnew")
    assert "SECRET" not in str(fresh) and "HIDDEN" not in str(fresh)
    assert "tree" not in str(fresh)
    assert row["messages"][1]["content"] == "problem"


def test_source_error_match_is_unique(tmp_path):
    d = tmp_path / matched.OUT.name
    (d / "writer_raw").mkdir(parents=True)
    original = tmp_path / matched.OLD.name
    original.mkdir()
    row = {
        "index": 1,
        "id": "id",
        "family": "f",
        "messages": [],
        "reference": [],
        "expert": "e",
        "card": "a",
    }
    (original / "plan.json").write_text(
        json.dumps({"rows": [row], "seeds": [1], "scoring": "final"})
    )
    (d / "writers.json").write_text(
        json.dumps({"jobs": {"a": {"packet": "pk", "error": 2}}, "packets": {"pk": {}}})
    )
    for numbers in ([1, 2], [1], [2, 2]):
        items = [{"title": "title", "text": str(i), "source_error": i} for i in numbers]
        message = {"content": json.dumps({"skills": items})}
        resp = {"choices": [{"finish_reason": "stop", "message": message}]}
        (d / "writer_raw/pk.json").write_text(
            json.dumps({"request": {}, "response": resp})
        )
        plan = matched.assemble(d)
        if numbers == [1, 2]:
            assert plan["rows"][0]["skill"] == "title\n2"
        else:
            assert not plan["rows"] and plan["unpaired"] == [1]


def test_seed_triples_are_paired_by_question():
    a = [[False] * 3, [True] * 3]
    out = paired(a, [[True] * 3, [True] * 3])
    assert out["gains"] == 3 and out["delta_pp"] == 50
    assert out["exact_two_sided_p"] == 1

import copy
import json

import pytest

from scripts import auto_position33 as study


def example():
    row = dict(question="Find the velocity.", context="SI <|end|>",
               prediction="  v = 3\r\n\r\n  a = 7  \r\nv = 3\nv = 4\nv = 5\nv = 6\nv = 7",
               target="HIDDEN", answer="HIDDEN", roots=["HIDDEN"], anchor="HIDDEN")
    row[study.FIELD] = [dict(id=f"ref{i}", title=f"Title {i}", text=f"Rule {i}", why="HIDDEN")
                        for i in range(4)]
    row[study.STEPS] = [dict(quote="HIDDEN", occurrence=1)]
    return row


def payload(messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "HIDDEN" not in str(messages) and "<|" not in messages[1]["content"]
    return json.loads(messages[1]["content"])


def test_separate_public_inputs():
    row = example()
    before = copy.deepcopy(row)
    prompts = study.locators(row)
    expert, generic = map(payload, (prompts["expert"], prompts["generic"]))
    assert expert.pop("rules") == [dict(title=f"Title {i}", text=f"Rule {i}") for i in range(4)]
    assert expert == generic and set(generic) == {"question", "context", "student_lines"}
    assert generic["student_lines"][:3] == [[1, "v = 3"], [2, "a = 7"], [3, "v = 3"]]
    row[study.FIELD].pop()
    assert study.locators(row)["generic"] == prompts["generic"]
    assert study.project(before)[study.FIELD][0] == dict(id="ref0", title="Title 0", text="Rule 0")


def test_same_position_removal_and_blind_rank_truncation():
    row = example()
    before = copy.deepcopy(row)
    ranked = [[6, 6], [4, 4], [3, 3], [2, 2], [1, 1], [5, 5]]
    prompts = study.checks(row, [[3, 3], None, [1, 2], [3, 3]], ranked)
    assert row == before and tuple(prompts) == study.ARMS
    log = study.assignment("x", prompts)
    assert log["locations"] == log["generic"] == 2 and set(log["inputs"]) == set(study.ARMS)
    assert prompts["plain"] == study.direct.messages(row, [])
    assert all(msg[0]["content"] == study.multi.PROMPT for k, msg in prompts.items() if k != "plain")
    data = {k: payload(v) for k, v in prompts.items()}
    linked = data["linked"]
    assert linked[study.STEPS] == [
        dict(rules=["ref2"], quote="v = 3\r\n\r\n  a = 7", occurrence=1),
        dict(rules=["ref0", "ref3"], quote="v = 3", occurrence=2),
    ]
    assert data["rules"] == {**linked, study.STEPS: []}
    assert data["empty"] == {**data["plain"], study.STEPS: []}
    assert linked.pop(study.FIELD) == study.project(row)[study.FIELD]
    for pos in linked[study.STEPS]:
        pos.pop("rules")
    assert linked == data["locations"]
    assert data["generic"] == {**data["plain"], study.STEPS: [
        dict(quote="v = 4", occurrence=1), dict(quote="v = 6", occurrence=1)]}


@pytest.mark.parametrize("span", [[True, 2], [0, 1], [3, 1], [4, 8], [1, 6], [2.0, 3],
                                  "v = 3", [3], {"start": 1, "end": 2}])
def test_reject_invalid_positions(span):
    with pytest.raises(ValueError):
        study.validate(example(), "expert", {"locations": [None, span, None, None]})


def test_no_repair_no_hidden_verdict():
    row = example()
    ranked = [[i, i] for i in range(1, 7)]
    for kind, value in [("generic", {"locations": ranked[:5]}),
                        ("generic", {"locations": [[2, 2]]*6}),
                        ("generic", {"locations": [None]*6}),
                        ("expert", {"locations": [None]*4, "verdict": "error"}),
                        ("expert", {"locations": [None]})]:
        with pytest.raises(ValueError):
            study.validate(row, kind, value)
    failed = study.checks(row, None, None)
    assert failed == study.checks(row, [None]*4, ranked)
    assert failed["linked"] == failed["rules"]
    assert failed["locations"] == failed["generic"] == failed["empty"]
    no_generic = study.checks(row, [None, None, None, [1, 1]], None)
    assert no_generic["generic"] == failed["empty"] and no_generic["linked"] != failed["rules"]
    assert study.assignment("x", no_generic)["generic"] == 0


def test_primary_includes_unlocatable_and_all_papers():
    ids = [str(i) for i in range(33)]
    panel = {a: [dict(id=k, gt=3+int(i < 10), hits=0, published=0, locatable=0, failed=0,
                      unclear=0, unresolved_overlap=[], matches=[]) for i, k in enumerate(ids)]
             for a in study.ARMS}
    panel["linked"][0].update(hits=1, published=2, locatable=1, matches=[{"root_id": "one"}])
    assignments = [dict(id=k, locations=int(i != 2), generic=int(i not in (1, 2)))
                   for i, k in enumerate(ids)]
    result = study.comparisons(panel, assignments)
    assert result["scores"]["linked"]["f1"] == pytest.approx(2/111)
    assert result["contrasts"][study.PRIMARY]["gained"] == ["one"]
    assert result["contrasts"][study.PRIMARY]["all_published"]["delta_f1_pp"] == pytest.approx(200/111)
    assert result["equal_positive_count"]["ids"] == ids[:1]+ids[3:]
    panel["generic"].pop()
    with pytest.raises(ValueError):
        study.comparisons(panel, assignments)

import copy
import json

import pytest

from scripts import complete_multi_position33 as fix, multi_position33 as m


def example():
    refs = [dict(id=f"rule{i}", title=f"Title {i}", text=f"Text {i}") for i in range(3)]
    obj = dict(question="What is the velocity?", prediction="v = 3. a = 7. v = 3.", context="SI units")
    obj[m.direct.FIELD] = refs
    pos = dict(quote="v = 3.", occurrence=2)
    obj["Designated step"] = dict(rule="rule0", **pos)
    req = dict(messages=m.app.prior._messages(m.app.PROMPT, obj))
    paper = dict(student=obj["prediction"], rules={str(i):v for i,v in enumerate(refs)},
                 anchor="0", location=pos)
    links = {"0": dict(location=pos, root="E1", neutral=True),
             "1": dict(location=dict(quote="a = 7.",occurrence=1), root="E2", neutral=True),
             "2": dict(location=pos, root="E1", neutral=True)}
    checks = {k: dict(grounded=True, neutral=True, result="conflict") for k in links}
    return req, paper, links, checks


def test_matching_messages_and_consolidation():
    req, paper, links, checks = example()
    groups = m.group_links(paper, links, checks, "E1")
    assert [g["ids"] for g in groups] == [["rule1"], ["rule0", "rule2"]]
    backup = copy.deepcopy(req)
    arms = m.prompts(req, groups)
    assert req == backup
    u, v = arms["U"], arms["V"]
    assert u[0] == v[0] and "At each designated step" in u[0]["content"]
    obj = json.loads(v[1]["content"])
    assert obj.pop(m.direct.FIELD) == list(paper["rules"].values())
    steps = obj["Designated steps"]
    assert [s.pop("rules") for s in steps] == [["rule1"], ["rule0", "rule2"]]
    assert steps == [links["1"]["location"], links["0"]["location"]]
    assert m.app.prior._messages(m.PROMPT, obj) == u
    assert set(obj) == {"question","context","prediction","Designated steps"}
    assert not any(k in v[1]["content"] for k in ("E1", "E2", "conflict", "procedure"))


@pytest.mark.parametrize("failed", [dict(grounded=False), dict(result="consistent"), dict(result="inconclusive")])
def test_unconfirmed_link_excluded(failed):
    req, paper, links, checks = example()
    checks["1"].update(failed)
    groups = m.group_links(paper, links, checks, "E1")
    assert len(groups) == 1 and groups[0]["ids"] == ["rule0","rule2"]
    guided = json.loads(m.prompts(req, groups)["V"][1]["content"])
    assert len(guided[m.direct.FIELD]) == 3
    assert len(guided["Designated steps"]) == 1


def test_reject_unregistered_leak_or_changed_position():
    req, paper, links, checks = example()
    groups = m.group_links(paper, links, checks, "E1")
    checks["2"]["neutral"] = False
    with pytest.raises(ValueError):
        m.group_links(paper, links, checks, "E1")
    with pytest.raises(ValueError):
        m.prompts(req, groups[::-1])
    groups[-1]["location"]["occurrence"] = 1
    with pytest.raises(ValueError):
        m.prompts(req, groups)


def test_replacement_removes_reference_and_pointer_only():
    req, paper, _, _ = example()
    payload = json.loads(req["messages"][1]["content"])
    original = payload[m.direct.FIELD]
    for item, key in zip(original, ("exp_4b9a4e3a587cff05", fix.OMIT, fix.RESTORE), strict=True):
        item["id"] = key
    payload["Designated step"]["rule"] = fix.OMIT
    req["messages"] = m.app.prior._messages(m.app.PROMPT, payload)
    links = [dict(ids=[fix.RESTORE], roots=["E1"], location=paper["location"])]
    paired = fix.corrected(req, links)
    assert fix.OMIT not in str(paired) and "Text 1" not in str(paired)
    assert paired["L"][0] == req["messages"][0] and paired["U"][0] == paired["V"][0]
    for arm in ("L","V"):
        assert json.loads(paired[arm][1]["content"])[m.direct.FIELD] == [original[0],original[2]]
    v = json.loads(paired["V"][1]["content"])
    del v[m.direct.FIELD]
    assert v["Designated steps"][0].pop("rules") == [fix.RESTORE]
    assert v == json.loads(paired["U"][1]["content"])
    assert v["Designated steps"] == [paper["location"]]
    with pytest.raises(ValueError):
        fix.corrected(req, [dict(links[0], ids=[fix.OMIT])])

import json

import pytest

from rule_framework.verified_resume import atomic, read
from scripts import application33 as app, audit_application33 as audit


def sample():
    row = dict(id="paper", question="Find the speed.", context="", prediction="v=3. v=3.",
               roots=[dict(root_id="E1", correct_relation="PRIVATE")], gt=["HIDDEN"])
    items = [dict(id=str(i), title="Test " + str(i), text="Rule " + str(i)) for i in range(3)]
    v = dict(rule="1", quote="v=3.", occurrence=2,
             action="At the instant when the sled first crosses the line, reconstruct its speed from "
                    "the measured travel time and distance using the stated uniform acceleration. "
                    "Compare it with the value substituted into the second expression for its energy.")
    return row, items, v


def test_matched_arms_and_private_fields():
    row, items, v = sample()
    arms = app.prompts(row, items, v)
    assert arms["P"] == app.direct.messages(row, [])
    assert arms["R"] == app.direct.messages(row, items)
    assert all(len(msg) == 2 for msg in arms.values())
    assert "PRIVATE" not in str(arms) and "HIDDEN" not in str(arms)
    assert arms["L"][0] == arms["G"][0]
    payload = json.loads(arms["G"][1]["content"])
    assert payload["Designated step"].pop("procedure") == v["action"]
    assert app.prior._messages(app.PROMPT, payload) == arms["L"]
    assert payload.pop("Designated step") == dict(rule="1", quote="v=3.", occurrence=2)
    assert payload == json.loads(arms["R"][1]["content"])


@pytest.mark.parametrize("change", [dict(rule="4"), dict(quote="v=4"), dict(occurrence=3),
                                    dict(why="correction"), dict(root="E1"), dict(action="Check it.")])
def test_invalid_spec(change):
    row, items, v = sample()
    with pytest.raises(ValueError):
        app.prompts(row, items, {**v, **change})


def test_blind_review_and_revision(tmp_path):
    row, items, v = sample()
    data = dict(rows=[row], deliveries=[items])
    app.reviewed(tmp_path, data, 1, 1, "author")
    atomic(tmp_path/"author/1/decisions.json", {"1": dict(v, why="internal")})
    for n in [1, 2]:
        folder = tmp_path/f"v{n}/1"
        if n == 2:
            atomic(folder/"amendments.json", {"1": dict(v, occurrence=1, why="internal")})
        app.reviewed(tmp_path, data, 1, n, "review")
        for role in ("probe", "match"):
            packet = read(folder/role/"packet.json")
            assert "internal" not in str(packet)
            assert ("PRIVATE" in str(packet)) == (role == "match")
            result = dict(result="conflict", grounded=True) if role == "probe" else dict(root="E1", specific=True)
            atomic(folder/role/"decisions.json", {"1": dict(result, neutral=n == 2, why="evidence")})
    with pytest.raises(ValueError, match="Not verified"):
        app.reviewed(tmp_path, data, 1, 1)
    specs, targets, receipts = app.reviewed(tmp_path, data, 1, 2)
    assert specs["1"]["occurrence"] == 1 and targets == {"1": "E1"} and len(receipts) == 4


def test_target_hit_is_per_paper_and_distinct_from_whole_paper_score():
    guides = [dict(id="a", root="E1"), dict(id="b", root="E2")]
    rows = [dict(id=sid, matches=[dict(root_id=sid+"/E1")], failed=False, published=1, locatable=1)
            for sid in ("a", "b")]
    failed = dict(id="b", matches=[], failed=True, published=0, locatable=0)
    result = audit.target_hits(dict(P=rows, G=[rows[0], failed]), guides)
    assert result == {"P": [1], "G": [1]}
    with pytest.raises(ValueError, match="Target order"):
        audit.target_hits({"L": rows[::-1]}, guides)

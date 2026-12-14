"""Synthetic cases only. No access to test questions, checkpoints, or model outputs."""
import json

import pytest

from scripts import expert_direct33 as raw
from scripts import expert_guidance33 as guide


def example():
    row = dict(id="paper", question="Find the acceleration.", context="Public",
               prediction='Body A: α = 0.\nBody B: β = 0.\nBody A: α = 0.',
               roots=["hidden"], answer="hidden", previous="hidden", gt=["hidden"])
    items = [dict(text=f"Condition {i}", id=f"rule-{i}", title=f"Title {i}") for i in range(3)]
    records = {guide.pair_id(row, item):
               dict(test=None, approved=None, focus=None, confirmed=None) for item in items}
    return row, items, records


def candidate(quote="α = 0.", n=1):
    return dict(test=dict(trigger="A component is stated.", action="Project all forces."),
                approved=True, focus=dict(occurrence=n, quote=quote), confirmed=True)


def test_writing_and_matching_are_separate():
    row, items, _ = example()
    item, proposal = items[0], candidate()
    test = proposal["test"]
    for pair in (guide.author_messages(row, item),
                 guide.author_messages(row, item, review=test)):
        payload = json.loads(pair[1]["content"])
        assert "prediction" not in payload and "hidden" not in str(pair)
        assert payload["rule"] == dict(title=item["title"], text=item["text"])
    for pair in (guide.locator_messages(row, test),
                 guide.locator_messages(row, test, confirm=proposal["focus"])):
        payload = json.loads(pair[1]["content"])
        assert payload["trigger"] == test["trigger"] and payload["prediction"] == row["prediction"]
        assert not {"rule", "action", "test"} & payload.keys()
        assert test["action"] not in str(pair) and "hidden" not in str(pair)


def test_earliest_exact_quote_then_original_rule_order_and_byte_identity():
    row, items, records = example()
    for key, value in zip(records, [candidate(n=2), candidate("β = 0."), candidate("β = 0.")]):
        records[key] = value
    arms = guide.messages(row, items, records)
    assert arms["P"] == raw.messages(row, [])
    assert arms["R"] == raw.messages(row, items)
    assert all(len(p) == 2 and p[0] == arms["P"][0] for p in arms.values())
    assert "hidden" not in str(arms) and "A component is stated." not in str(arms)
    data = json.loads(arms["G"][1]["content"])
    chosen = data[raw.FIELD][1]
    assert chosen.pop("action") == "Project all forces."
    assert json.dumps(data, ensure_ascii=False) == arms["L"][1]["content"]
    assert chosen.pop("focus") == dict(quote="β = 0.", occurrence=1)
    assert json.dumps(data, ensure_ascii=False) == arms["R"][1]["content"]
    assert "action" not in items[1]


def test_fallback_and_explicit_decisions():
    row, items, records = example()
    a, b, _ = records
    records[a] = dict(candidate(), approved=False, focus=None, confirmed=None)
    records[b] = dict(candidate(), confirmed=False)
    arms = guide.messages(row, items, records)
    assert arms["L"] == arms["G"] == arms["R"]
    with pytest.raises(ValueError):
        guide.messages(dict(row, prediction="another answer"), items, records)
    del records[b]
    with pytest.raises(ValueError):
        guide.messages(row, items, records)


@pytest.mark.parametrize("record", [
    candidate("α=0."), candidate(n=0), candidate(n=3), candidate(n=True),
    dict(candidate(), approved=False), dict(candidate(), confirmed=None),
    dict(candidate(), test=dict(trigger="x", action="word " * 61)),
    dict(candidate(), test=dict(trigger="x", action="Check.", roots=["hidden"])),
    dict(candidate(), focus=dict(quote="α", occurrence=1, reason="hidden")),
])
def test_block_invalid_location_test_or_review(record):
    row, items, records = example()
    records[next(iter(records))] = record
    with pytest.raises(ValueError):
        guide.messages(row, items, records)


def test_comparisons_track_losses_and_use_all_published():
    row = dict(id="p", gt=2, locatable=1, published=2, hits=1, failed=0, unclear=0,
               matches=[dict(root_id="p/E1")], unresolved_overlap=[])
    detail = {k: [row] for k in "PRL"}
    detail["G"] = [dict(row, published=1, matches=[dict(root_id="p/E2")])]
    panels = guide.comparisons(detail, [True])
    assert list(panels) == ["G-P", "G-R", "G-L", "L-R", "R-P"]
    assert set(panels["G-L"]["with_direct"]["scores"]) == {"L", "G"}
    assert panels["G-R"]["partial_only"] is None
    result = panels["G-P"]["all"]
    assert result["gained"] == ["p/E2"] and result["lost"] == ["p/E1"]
    assert result["all_published"]["delta_f1_pp"] == pytest.approx(200/3 - 50)
    assert result["locatable"]["delta_f1_pp"] == 0
    with pytest.raises(ValueError):
        guide.comparisons(dict(detail, P=[]), [True])
    with pytest.raises(ValueError):
        guide.comparisons({k: rows * 2 for k, rows in detail.items()}, [True, True])

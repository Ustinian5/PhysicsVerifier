"""Offline tests of the single-turn input and the paired readout."""
import json

import pytest

from rule_framework import verifier_english as english
from rule_framework.verified_resume import atomic, read
from scripts import audit_expert_direct33 as audit
from scripts import expert_direct33 as direct
from scripts import queue_expert_direct33 as queue
from scripts import replay_direct_judges as replay


def packet(n):
    return [direct.material(dict(id=f"source_{i}", text=f"Title {i}\nTrigger\nCheck {i}"))
            for i in range(n)]


def paper(sid):
    return dict(id=sid, question="q", prediction="answer", context="context", gt=["secret"],
                answer="secret", roots=["secret"], first="secret")


def test_only_add_reference_field_and_round_trip(tmp_path):
    row = paper("p")
    pure = english.direct_messages(row, english.STEP_DIRECT)
    assert direct.messages(row, []) == pure
    items = packet(6)
    path = tmp_path / "frozen.json"
    atomic(path, items)
    actual = direct.messages(row, read(path))
    assert actual == direct.messages(row, items)
    assert actual[0] == pure[0] and len(actual) == 2
    assert actual[1]["content"].startswith(pure[1]["content"][:-1] + ', "Reference material": ')
    data = json.loads(actual[1]["content"])
    assert data.pop(direct.FIELD) == items
    assert data == json.loads(pure[1]["content"])
    assert "secret" not in actual[1]["content"]


def test_alternation_and_no_repeat():
    schedule = list(direct.tasks([paper("a"), paper("b")], [packet(3), packet(6)]))
    assert [(s, arm) for s, arm, _ in schedule] == [
        ("a", "pure"), ("a", "treeexpert"), ("b", "treeexpert"), ("b", "pure")]
    for _, arm, messages in schedule:
        assert [x["role"] for x in messages] == ["system", "user"]
        assert (direct.FIELD in json.loads(messages[1]["content"])) == (arm == "treeexpert")


@pytest.mark.parametrize("bad", [[], packet(1), packet(2), packet(7), packet(2) + packet(1),
                                  packet(2) + [dict(packet(3)[2], reason="leak")]])
def test_block_bad_material(bad):
    with pytest.raises(ValueError):
        list(direct.tasks([paper("a")], [bad]))


def test_denominators_and_pairing():
    a = dict(id="a", gt=2, locatable=1, published=1, hits=1, failed=0, unclear=0,
             matches=[dict(root_id="a/E1")], unresolved_overlap=[])
    b = dict(a, published=2, matches=[dict(root_id="a/E2")])
    result = direct.score_panel(dict(pure=[a], treeexpert=[b]), [0])
    assert result["all_published"]["delta_f1_pp"] == pytest.approx(50 - 200 / 3)
    assert result["locatable"]["delta_f1_pp"] == 0
    assert result["gained"] == ["a/E2"] and result["lost"] == ["a/E1"]
    with pytest.raises(ValueError):
        direct.score_panel(dict(pure=[a], treeexpert=[dict(b, id="b")]), [0])


def test_blind_audit_requires_exact_coverage():
    x, y = "a" * 64, "b" * 64
    a, b = {x[:10]: 1}, {y[:10]: 2}
    assert audit.combine([b, a], {x, y}) == {x: 1, y: 2}
    for bad in ([a], [a, b, a], [a, b, {"unregistered": 3}]):
        with pytest.raises(ValueError):
            audit.combine(bad, {x, y})
    with pytest.raises(ValueError):
        audit.combine([a], {x, x[:10] + "c" * 54})


def test_judge_gap_fixes_publication_denominator_and_counts_distinct_roots():
    left = dict(id="a", gt=2, published=3, locatable=2, hits=2,
                matches=[dict(root_id="a/E1"), dict(root_id="a/E2")])
    right = dict(left, locatable=3, hits=1, matches=[dict(root_id="a/E2")])
    result = replay.compare([left], [right])
    assert result["common"] == 1 and result["left_only"] == ["a/E1"] and not result["right_only"]
    assert result["paired_all_published"]["delta_f1_pp"] == pytest.approx(-40)
    with pytest.raises(ValueError):
        replay.compare([left], [dict(right, gt=3)])


def test_queue_skips_busy_card_and_occupied_port(tmp_path, monkeypatch):
    host = queue.server.host
    gpus = [[str(i), f"u{i}", "NVIDIA A800", "81920", "3", "0"] for i in (0, 4, 5)]
    monkeypatch.setattr(host, "resources", lambda: dict(gpus=gpus, disk_free_bytes=10**11,
                                                      compute_processes=[("u4", "1")]))
    ports = iter(["busy", ""])
    monkeypatch.setattr(host, "sockets", lambda args: next(ports))
    monkeypatch.setattr(queue.time, "sleep", lambda _: None)
    assert queue.wait_for_card(tmp_path, tmp_path) == 5
    assert read(tmp_path / "queue.json")["state"] == "waiting_for_free_card"
    (tmp_path / "withdraw").touch()
    assert queue.wait_for_card(tmp_path, tmp_path) is None
    assert read(tmp_path / "withdrawn.json")["before_deployment"]

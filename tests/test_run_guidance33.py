"""Verify the four-arm blind join without using real model data."""
import json
import pytest

from rule_framework.verified_resume import atomic, digest, read
from scripts import audit_guidance33 as audit, prepare_guidance33 as prep, report_guidance33 as report
from scripts import run_guidance33 as run


def sample():
    row = dict(id="sample", question="Find a speed.", context="Public data",
               prediction="The speed is negative.", roots=[dict(root_id="E1")],
               gt=[dict(error_id="sample/E1", answer_quote="The speed is negative.",
                        start_char=0, end_char=22, span_valid=True)], unresolved=[])
    items = [dict(id=str(i), title=f"Rule {i}", text="Check speed.") for i in range(3)]
    return row, items


def test_isolated_packet_chain(tmp_path):
    row, items = sample()
    data = dict(rows=[row], deliveries=[items])
    for role in prep.ROLES:
        prep.stage(tmp_path, data, 1, role)
        folder = tmp_path/"roles"/role/"1"
        entries = read(folder/"packet.json")
        payload = json.loads(entries[0]["messages"][1]["content"])
        assert not {"gt", "roots", "unresolved"} & payload.keys()
        assert ("prediction" in payload) == (role in ("locate", "confirm"))
        assert len(entries) == (3 if role in ("author", "review") else 2)
        outputs = dict(author=[dict(trigger="Speed", action="Check the magnitude.")] * 3,
                       review=[True, False, True],
                       locate=[dict(quote=row["prediction"], occurrence=1)] * 2,
                       confirm=[False, True])
        atomic(folder/"responses.json", {e["key"]: v for e, v in zip(entries, outputs[role], strict=True)})
    records, receipts = prep.stage(tmp_path, data, 1)
    assert receipts["confirm"]["accepted"] == 1
    assert run.study._select(row, items, records)[0] == 2
    atomic(tmp_path/"roles"/"review"/"1"/"responses.json", {})
    with pytest.raises(ValueError, match="Partial response"):
        prep.stage(tmp_path, data, 1)


def test_duplicate_review_keys_rejected():
    with pytest.raises(ValueError):
        json.loads('{"key":true,"key":false}', object_pairs_hook=prep.unique)


def test_judge_blinding_and_reuse(tmp_path):
    row, _ = sample()
    diagnostic = dict(message="A speed must be nonnegative.",
                      evidence=dict(quote=row["prediction"]), reference_ids=[])
    second = dict(diagnostic, message="The stated magnitude has a negative sign.")
    old_key = digest([row["id"], run.lines.messages(row, diagnostic)])
    original = dict(data=dict(rows=[row]), old_codex={old_key: True})
    published = {}
    for a, entries in zip(run.ARMS, [[diagnostic], [], [second], [diagnostic, second]], strict=True):
        published[row["id"], a] = dict(sha256=digest(entries), diagnostics=entries, failed=False, status="complete")
    source = dict(arms=list(run.ARMS))
    _, release, jobs = run.base.judge.bind(tmp_path/"scoring", ([row], published, {}, source),
                                           tmp_path/"blind")
    packets = audit.packets(original, {k: (r["id"], msg) for k, (r, msg) in jobs.items()})
    assert len(jobs) == 2
    assert len([group for p in packets for group in p["papers"]]) == 1
    packet = packets[0]["papers"][0]
    assert len(packet["diagnoses"]) == 1 and old_key[:10] not in packet["diagnoses"]
    assert set(packet["paper"]) == {"problem", "context", "numbered_student_solution", "active_reference_roots"}
    verdict = dict(disposition="same_root", root_ids=["E1"], start_line=1, end_line=1,
                   rationale="Same contradiction.")
    values = {k: run.lines.validate(row, verdict) for k in jobs}
    details, counts = run.score(original, published, release, values)
    assert [counts[a]["total"] for a in run.ARMS] == [1, 0, 1, 2]
    assert [details[a][0]["hits"] for a in run.ARMS] == [1, 0, 1, 1]
    with pytest.raises(ValueError, match="Missing decisions"):
        run.score(original, published, release, {})
    published[row["id"], "L"]["diagnostics"] = [diagnostic]
    with pytest.raises(ValueError, match="Publication changed"):
        run.score(original, published, release, values)


def test_complete_case_sensitivity_keeps_failures_in_primary():
    row = dict(id="a", gt=2, locatable=1, published=1, hits=1, failed=False, unclear=0,
               matches=[dict(root_id="a/E1")], unresolved_overlap=[])
    details = {a: [row, dict(row, id="b", matches=[dict(root_id="b/E1")])] for a in run.ARMS}
    details["L"][1] = dict(details["L"][1], locatable=0, published=0, hits=0, failed=True, matches=[])
    support = [True, False]
    panels = run.study.comparisons(details, support)
    scores = report.comparison(details, support, panels)
    assert scores["all"]["scores"]["L"]["failed"] == 1
    assert scores["all"]["deltas"]["G-L"]["all_published"]["delta_f1_pp"] > 0
    complete = scores["sensitivity_all_checks_succeeded"]
    assert complete["G-L"]["all_published"]["delta_f1_pp"] == 0
    assert complete["G-P"]["scores"]["P"]["questions"] == 1

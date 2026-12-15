"""Offline controls. Only temporary synthetic publications are scored."""
import json

import pytest

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import audit_auto_position33 as audit


@pytest.fixture
def publication(tmp_path, monkeypatch):
    rows, panel, assignments, checks = [], [], [], []
    for i in range(33):
        sid = f"HIDDEN_{i}"
        roots = [dict(root_id=f"E{k+1}", claim="wrong speed") for k in range(3+int(i < 10))]
        gt = [dict(error_id=sid+"/"+r["root_id"], start_char=0, end_char=5) for r in roots]
        row = dict(id=sid, question=f"Question {i}", prediction="v = 3\r\n\r\na = 4",
                   context="SI", gt=gt, roots=roots, unresolved=[])
        rows.append(row)
        panel.append(dict(id=sid, public=dict(audit.study.core(row), private="HIDDEN")))
        inputs = {a: digest([sid, a]) for a in audit.ARMS}
        inputs["generic"] = inputs["locations"]
        assignments.append(dict(id=sid, inputs=inputs, locations=1, generic=1))
        for arm in audit.ARMS:
            diag = dict(message="Speed is wrong", evidence=dict(quote="v = 3"), reference_ids=["HIDDEN"])
            diagnostics = [diag]
            if arm == "linked" and i == 0:
                diagnostics += [diag, dict(message="An imaginary line", evidence=dict(quote="absent"))]
            checks.append(dict(id=sid, arm=arm, sha256=inputs[arm], status="complete",
                               failed=False, diagnostics=diagnostics))
    monkeypatch.setattr(audit.run, "LABELS", digest(rows))
    monkeypatch.setattr(audit.run, "verify", lambda out: panel)
    for name, payload in (("labels", rows), ("public", panel), ("assignments", assignments),
                          ("published_checks", checks), ("freeze", {"synthetic": True})):
        atomic(tmp_path/(name+".json"), payload)
    records = {(c["id"], c["arm"]): c for c in checks}
    coverage = dict(evaluated_questions=33, evaluated_active_roots=109)
    audit.study.direct.base.judge.bind(tmp_path/"scoring", (rows, records, coverage, audit.run.source(tmp_path)),
                                       tmp_path/"blind_judge")
    return tmp_path


def review_all(out):
    audit.packets(out, export=True)
    groups = []
    for i in (1, 2, 3):
        folder = out/"codex"/str(i)
        packet = read(folder/"packet.json")
        assert "HIDDEN" not in str(packet) and packet["rubric"] == audit.lines.INSTRUCTION
        answers = {}
        for group in packet["papers"]:
            assert set(group) == {"paper", "diagnoses"}
            assert set(group["paper"]) == {"problem", "context", "numbered_student_solution", "active_reference_roots"}
            groups.append(group["paper"]["problem"])
            for k, diag in group["diagnoses"].items():
                assert set(diag) == {"message", "quote"}
                hit = diag["quote"] != "absent"
                answers[k] = dict(disposition="same_root" if hit else "other_claim", root_ids=["E1"] if hit else [],
                                  start_line=1 if hit else None, end_line=1 if hit else None,
                                  rationale="Speed differs." if hit else "No evidence.")
        atomic(folder/"decisions.json", answers)
        assert audit.validate_part(folder) == len(answers)
    assert len(groups) == len(set(groups)) == 33


def test_new_blind_reviews_before_machine_completion(publication):
    out = publication
    review_all(out)
    sig, _, _, _, release, checked, _ = audit.packets(out)
    assert not (out/"readout.json").exists()
    assert len(checked) == 34 and checked.keys() == {k for b in release["bindings"] for k in b["keys"]}
    assert all(v["span"] is None or v["span"]["quote"].startswith("v = 3") for v in checked.values())
    ids = {k for n in "123" for k in read(out/"codex"/n/"decisions.json")}
    assert len(ids) == 34 and ids.isdisjoint(k[:10] for k in checked)
    audit.packets(out, export=True)
    assert audit.packets(out)[0] == sig


def test_reject_ambiguous_missing_or_changed_review(publication):
    out = publication
    review_all(out)
    folder = out/"codex/1"
    path = folder/"decisions.json"
    answers = read(path)
    key = next(iter(answers))
    for edited in ({}, dict(answers, **{key: dict(answers[key], start_line=2, end_line=2)}),
                   dict(answers, **{key: dict(answers[key], root_ids=["E99"])})):
        atomic(path, edited)
        with pytest.raises(ValueError):
            audit.validate_part(folder)
        with pytest.raises(ValueError):
            audit.packets(out)
    path.write_text(json.dumps(answers)[:-1] + f',"{key}":null}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        audit.packets(out)
    atomic(path, answers)
    atomic(folder/"packet.json", {})
    with pytest.raises(ValueError, match="Changed blind packet"):
        audit.packets(out)


def test_reject_unbound_diagnosis(publication):
    path = publication/"scoring/publication.json"
    release = read(path)
    release["bindings"][0]["keys"] = []
    atomic(path, release)
    with pytest.raises(ValueError, match="Unbound"):
        audit.packets(publication, export=True)
    assert not (publication/"codex").exists()


def test_two_judges_same_denominator_one_hit_per_root(publication, monkeypatch):
    out = publication
    review_all(out)
    _, rows, assignments, records, _, checked, _ = audit.packets(out)
    opposite = dict(disposition="opposite_claim", root_ids=["E1"], start_line=1, end_line=1,
                    rationale="Reversed direction.")
    decisions = {key: audit.lines.validate(rows[0], opposite) for key in checked}
    details, report = audit.run.grade(rows, records, decisions, assignments)
    atomic(out/"locations.json", [dict(kind=k, status="complete") for _ in rows for k in audit.run.KINDS])
    atomic(out/"scoring/details.json", details)
    atomic(out/"scoring/decisions.json", decisions)
    atomic(out/"readout.json", report)
    monkeypatch.setattr(audit.run, "verified_report", lambda path: report)
    launch = out/"attempts/1"
    cfg = audit.study.direct.base.judge.contract()
    freeze = sha(out/"freeze.json")
    atomic(launch/"deployment.json", dict(configuration_sha256=freeze, model=cfg["model"],
                                           fixed_date=cfg["fixed_harmony_date"]))
    atomic(launch/"disconnect_acceptance.json", dict(configuration_sha256=freeze, passed=True))
    atomic(launch/"exit.json", dict(code=0))
    atomic(launch/"release.json", dict(owned_gpu_pids=[]))
    atomic(launch/"replay.json", dict(freeze=freeze, result=sha(out/"readout.json")))
    _, _, result = audit.score(out, 1)
    primary = result["primary"]["scores"]["linked"]
    secondary = result["supplemental"]["scores"]["linked"]
    assert primary["hits"] == 33 and secondary["hits"] == 0
    assert primary["published"] == secondary["published"] == 35
    assert primary["f1"] == pytest.approx(66/(35+109))
    assert result["new_judgments"] == 34 and result["reused_judgments"] == 0
    assert result["shared_checks"] == 33
    assert audit.released({"formal_metrics_released": False}, details) is None

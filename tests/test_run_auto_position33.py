import json

import pytest

from scripts import run_auto_position33 as run


def test_two_stage_barrier_and_same_paper_reuse(tmp_path, monkeypatch):
    panel = []
    for n in range(1, 34):
        obj = dict(question="question", context="SI", prediction="one\ntwo\nthree\nfour\nfive\nsix")
        obj[run.study.FIELD] = [dict(id=k, title="title", text="rule") for k in ("r1", "r2")]
        panel.append(dict(i=n, id=str(n), public=obj))
    counts = {"locators": 0, "checks": 0}

    def fake(out, folder, msg, validate, runtime):
        stage, kind, sid = folder.relative_to(out).parts
        counts[stage] += 1
        assert not (out/"labels.json").exists()
        if stage == "locators":
            if runtime[2] is not None:
                assert not (out/"assignments.json").exists()
            if kind == "expert" and sid == "1":
                result = dict(status="content_failure", value=None)
            else:
                ranges = [[1, 1], [1, 1]] if kind == "expert" else [[j, j] for j in range(6, 0, -1)]
                result = dict(status="complete", value=validate(dict(locations=ranges)))
        else:
            assert counts["locators"] == len(run.read(out/"locations.json")) == 66
            log = run.read(out/"assignments.json")
            assert len(log) == 33 and run.digest(msg) == log[int(sid)-1]["inputs"][kind]
            assert "student_lines" not in json.loads(msg[1]["content"])
            result = dict(status="complete", value=validate(dict(diagnostics=[])))
        run.write(folder/"result.json", result)
        return result

    monkeypatch.setattr(run, "call", fake)
    records = run.staged(tmp_path, panel, (None, None, True))
    assert len(records) == 198 and counts == {"locators": 66, "checks": 195}
    assert records["1","linked"]["sha256"] == records["1","rules"]["sha256"]
    assigned = run.read(tmp_path/"assignments.json")
    assert assigned[0]["locations"] == assigned[0]["generic"] == 0
    assert all(a["locations"] == a["generic"] == 1 for a in assigned[1:])
    assert all(len(set(a["owners"].values())) == 6 for a in assigned[1:])
    assigned[0]["locations"] = 1
    run.atomic(tmp_path/"assignments.json", assigned)
    counts.update(locators=0, checks=0)
    with pytest.raises(ValueError, match="Sealed file"):
        run.staged(tmp_path, panel, (None, None, None))
    assert not counts["checks"]

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from rule_framework.verified_resume import digest, read
from scripts import trace_auto_position33 as trace

study = trace.study


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def batch(monkeypatch):
    """A synthetic 33-paper panel. One file per distinct prompt, with reused owners."""
    with TemporaryDirectory() as temp:
        out = Path(temp)
        public, labels, checks, assignments = [], [], [], []
        for i in range(1, 34):
            sid = f"test{i}"
            obj = dict(question=str(i), context="", prediction="x\ny\nx\nz\nu\nv")
            obj[study.FIELD] = [dict(id=f"hidden{i}_{n}", title=str(n), text="rule") for n in range(4)]
            public.append(dict(id=sid, i=i, public=obj))
            roots = [dict(root_id=f"E{n+1}") for n in range(3+int(i <= 10))]
            gt = [dict(error_id=sid+"/"+r["root_id"]) for r in roots]
            labels.append(dict(id=sid, roots=roots, gt=gt, answer="hidden", **study.core(obj)))
            positions = [[1, 1], [3, 3], [4, 4], [5, 5]]
            ranked = [[n, n] for n in (1, 2, 3, 6, 5, 4)]
            if i == 2:
                ranked = positions + [[2, 2], [6, 6]]
            prompts = study.checks(obj, positions if i < 4 else None, None if i == 3 else ranked)
            assigned = study.assignment(sid, prompts)
            unique, owners = {}, {}
            for arm in reversed(study.ARMS):
                key = assigned["inputs"][arm]
                owners[arm] = unique.setdefault(key, arm)
                if owners[arm] == arm:
                    save(out/"checks"/arm/sid/"request.json", dict(request=dict(messages=prompts[arm])))
                checks.append(dict(id=sid, arm=arm, diagnostics=["hidden"]))
            assignments.append(dict(assigned, owners=owners))
        for name, data in dict(public=public, labels=labels, published_checks=checks, assignments=assignments).items():
            save(out/(name+".json"), data)
        monkeypatch.setattr(study, "PUBLIC_SHA", digest(public))
        monkeypatch.setattr(trace.runner, "LABELS", digest(labels))
        yield out


def responses(out, stage):
    for path in sorted((out/"trace"/stage).glob("*/packet.json")):
        packet = read(path)
        assert "hidden" not in str(packet)
        answer = {}
        for paper in packet["papers"]:
            assert not {"id", "bound", "routes", "diagnostics", "hits"} & paper.keys()
            for key, point in paper["points"].items():
                pos = point["quote"], point["occurrence"]
                if stage == "map":
                    assert "rules" not in paper and set(point) == {"quote", "occurrence"}
                    roots = {("x", 2): ["E1", "E2"], ("z", 1): ["E1"], ("y", 1): ["E3"]}.get(pos, [])
                    kind = "error" if roots else {"x": "correct", "u": "withdrawn", "v": "other"}[pos[0]]
                    answer[key] = dict(kind=kind, roots=roots, why="reason")
                else:
                    assert point["roots"] and "rules" in paper
                    direct = {k: [] for k in paper["rules"]}
                    direct["1"] = point["roots"]
                    if pos == ("z", 1):
                        direct["3"] = ["E1"]
                    answer[key] = dict(direct=direct, why="operation")
        save(path.parent/"decisions.json", answer)


def grades(out, judge, released=True):
    data = {}
    for arm in study.ARMS:
        data[arm] = []
        for row in read(out/"labels.json"):
            ids = []
            if row["id"] == "test1":
                ids = {"linked": ["E1", "E3"], "rules": ["E2", "E4"], "generic": ["E2"]}.get(arm, [])
                if judge == "machine" and arm == "linked":
                    ids = ["E4"]
            matches = [dict(root_id=row["id"]+"/"+r) for r in ids]
            data[arm].append(dict(id=row["id"], gt=len(row["roots"]), matches=matches,
                                  hits=len(ids), published=2))
    save(out/trace.JUDGES[judge]/"details.json", data)
    save(out/("readout.json" if judge == "machine" else "codex/readout.json"),
         dict(formal_metrics_released=released, details=digest(data)))


def test_blinded_trace_and_replay(batch):
    trace.run(batch, "export")
    responses(batch, "map")
    trace.run(batch, "rules")
    responses(batch, "rules")
    # No scores on disk until both sets of blind decisions exist.
    grades(batch, "codex")
    grades(batch, "machine")
    result = trace.run(batch, "score")
    assert result == trace.run(batch, "replay")
    assert len(trace.corpus(batch)[0]["points"]) == 6
    assert result["equal_positive_count"]["papers"] == 2
    assert result["rows"][1]["generic"]["points"] == result["rows"][1]["locations"]["points"]
    total = result["all"]
    assert (total["papers"], total["roots"], total["both"]) == (33, 109, 4)
    assert total["generic"]["covered"]["count"] == 5
    assert total["generic"]["kinds"] == dict(error=4, correct=2, withdrawn=1, other=1)
    loc = total["locations"]
    assert loc["covered"]["count"] == loc["direct"]["count"] == 6
    assert loc["bound_direct"]["count"] == 3
    assert loc["covered"]["codex"]["hits"]["linked"] == 1
    assert loc["covered"]["codex"]["missed"]["linked"] == 5
    assert loc["covered"]["machine"]["hits"]["linked"] == 0
    assert loc["uncovered"]["codex"]["contrasts"]["linked-rules"] == dict(gained=1, lost=1)
    assert loc["uncovered"]["machine"]["contrasts"]["linked-rules"] == dict(gained=0, lost=0)
    assert total["generic"]["uncovered"]["codex"]["contrasts"]["linked-rules"] == dict(gained=0, lost=1)


def test_incomplete_or_changed_evidence(batch):
    p = batch/"checks/linked/test1/request.json"
    save(p, dict(request=dict(messages=[])))
    with pytest.raises(ValueError, match="Changed request"):
        trace.run(batch, "export")
    save(batch/"published_checks.json", read(batch/"published_checks.json")[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        trace.run(batch, "export")


def test_no_covered_positions_and_mismatched_counts(batch):
    papers = trace.corpus(batch)
    mapped = {k: dict(kind="other", roots=[], why="unsupported") for p in papers for k in p["points"]}
    assert trace.packets(papers, mapped) == []
    grades(batch, "codex")
    grades(batch, "machine")
    details = {judge: read(batch/path/"details.json") for judge, path in trace.JUDGES.items()}
    report = trace.summarize(trace.join(papers, mapped, {}, details))
    assert report["locations"]["uncovered"]["count"] == 109
    details["machine"]["rules"][0]["published"] += 1
    with pytest.raises(ValueError, match="Invalid root"):
        trace.join(papers, mapped, {}, details)


def test_review_guards(batch):
    trace.run(batch, "export")
    responses(batch, "map")
    trace.run(batch, "rules")
    responses(batch, "rules")
    for stage in ("map", "rules"):
        folder = batch/"trace"/stage/"1"
        packet, values = read(folder/"packet.json"), read(folder/"decisions.json")
        with pytest.raises(ValueError):
            trace.validate(packet, {})
        value = next(iter(values.values()))
        if stage == "map":
            value.update(kind="correct", roots=["E1"])
        else:
            value["direct"]["1"] = ["E4"]
        with pytest.raises(ValueError):
            trace.validate(packet, values)
    grades(batch, "codex")
    grades(batch, "machine", released=False)
    assert "machine" not in trace.run(batch, "score")["all"]["locations"]["covered"]
    path = batch/"trace/map/1/decisions.json"
    values = read(path)
    next(iter(values.values()))["why"] = "changed"
    save(path, values)
    with pytest.raises(ValueError, match="Changed position review"):
        trace.run(batch, "replay")

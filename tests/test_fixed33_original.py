"""Check that archived materials and missing author returns cannot enter the pilot."""
from scripts import author_fixed33_skills as writer
from scripts.match_fixed33_rules import MATCHES
from scripts.run_solver_transfer import jobs


def test_original_scope():
    assert writer.EXPECTED == {"01", "02", "13", "17"}
    assert list(MATCHES) == list(range(1, 34))
    assert {i for i, (refs, _, _) in MATCHES.items() if not refs} == {1, 10, 13, 17}


def test_material_arms_are_isolated():
    row = dict(index=1, messages=[dict(role="system", content="solve"),
                                  dict(role="user", content="question")],
               ruleexpert="RULE", skillexpert="ORIGINAL", compact="ARCHIVED", reference="HIDDEN")
    batch = jobs(dict(rows=[row], seeds=[1]), ("pure", "ruleexpert", "skillexpert"))
    for key, body in batch.items():
        text = body["messages"][1]["content"]
        assert "HIDDEN" not in text and "ARCHIVED" not in text
        assert ("RULE" in text) == key.endswith("ruleexpert")
        assert ("ORIGINAL" in text) == key.endswith("skillexpert")


def test_missing_rule_skips_only_that_arm():
    from scripts import run_fixed33_solver as run
    rows = [dict(index=n, messages=[dict(role="system", content="solve"),
                                    dict(role="user", content="question")],
                 skillexpert="original", grade="hidden") for n in (1, 2)]
    rows[1]["ruleexpert"] = "rule"
    results = run.jobs(dict(rows=rows, seeds=[41, 42]))
    assert len(results) == 10
    assert "1-41-ruleexpert" not in results
    assert "1-41-skillexpert" in results
    assert "hidden" not in str(results)
    assert rows[0]["messages"] == rows[1]["messages"]


def test_blind_replay_on_incomplete_rule_panel(tmp_path, monkeypatch):
    from scripts import run_fixed33_solver as run
    from scripts.match_fixed33_rules import MATCHES
    monkeypatch.setattr(run, "OUT", tmp_path)
    rows = [dict(index=n, messages=[dict(role="system", content="solve"),
                                   dict(role="user", content=str(n))],
                 skillexpert="original", grade=v[1], ruleexpert="rule" if v[0] else "")
            for n, v in MATCHES.items()]
    plan = dict(rows=rows, seeds=[3, 4, 5], rubric="r", judge="j",
                shards={str(i): list(range(i+1, 34, 4)) for i in range(4)})
    run.save(tmp_path / "plan.json", plan)
    marks = {}
    for i in range(4):
        root = tmp_path / f"shard{i}"
        sub = run.t.shard_plan(plan, i)
        ids, blind = {}, []
        for key, req in run.jobs(sub).items():
            n = int(key.split("-")[0])
            tag = str(len(marks))
            ids[tag] = key
            marks[tag] = key.endswith("expert")
            blind.append(dict(index=n, id=tag, answer=str(n)))
            run.save(root / "raw" / f"{key}.json",
                     dict(request=req, response=dict(model=run.s.MODEL,
                          choices=[dict(message=dict(content=str(n)))])))
        run.save(root / "mapping.json", ids)
        run.save(root / "blind.json", blind)
    run.collect(plan)
    run.save(tmp_path / "grades.json", dict(blind=run.vr.sha(tmp_path / "blind.json"),
                                           rubric="r", judge="j", marks=marks))
    run.score(plan)
    result = run.vr.read(tmp_path / "result.json")["results"]
    assert result["skills"]["aided"] == 99 and result["skills"]["pure"] == 0
    assert result["rules"]["aided"] == 87
    assert result["direct"]["total"] == 54 and result["partial"]["total"] == 33

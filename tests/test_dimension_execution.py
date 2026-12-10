import json

import pytest

from scripts.prepare_dimension_execution import messages, execution_batches, check_returns, windows


def test_assignment_with_skips_and_return_binding():
    rows = [[i, "x = y"] for i in range(1,11)]
    request = messages("plan", dict(student_passages=rows), {"title":"HIDDEN"}, list(range(1,11)))
    plan = [dict(id=i,tasks=[dict(quote=t,compare="x versus y",definition_ids=[])]) for i,t in rows]
    with pytest.raises(ValueError):
        execution_batches(request,dict(plan=plan[:-1]))
    plan[-1].update(tasks=[],skip="not a claim")
    batches = execution_batches(request,dict(plan=plan))
    assert len(batches)==2 and "HIDDEN" not in str(batches)
    task, = json.loads(batches[1][1]["content"])["tasks"]
    with pytest.raises(ValueError):
        check_returns(batches[1],dict(checks=[]))
    check_returns(batches[1],dict(checks=[dict(task,verdict="compatible",dimensions="L = L")]))


def test_blocks_preserve_tail():
    ids = list(range(1,223))
    assert sum(windows(ids),[]) == ids and 212 in windows(ids)[8]


def test_bound_records_are_isolated_and_do_not_rebind():
    from scripts.bound_dimension import build, rows
    req = messages("plan", dict(student_passages=[[7,"x"],[8,"y"],[9,"z"]]), {"title":"note"}, [7,8,9])
    jobs = build({"block-8-0-title":req})
    a,b = jobs.values()
    assert a[1]==b[1] and a[0]!=b[0]
    text = "S01\tBAD\tA\tB\nS02\tOK\tC\tD\nS01\tBAD\tE\tF\nS03\tOK\nS04\tOK\tG\tH"
    choice = dict(finish_reason="stop",message=dict(content=text))
    assert rows(a,dict(choices=[choice]))=={8:dict(verdict="OK",task="C",evidence="D")}
    choice["finish_reason"]="length"
    assert not rows(a,dict(choices=[choice]))


def test_independent_operator_slots():
    from scripts.inner_dimension import build, rows
    req = messages("plan", dict(student_passages=[[7,r"x = \sqrt{1 - (v + u)^2}"]]), {"title":"note"}, [7])
    msgs = build({"block-8-0-title":req})["inner-8-0-title"]
    operators = json.loads(msgs[1]["content"])["focus"]["S01"]["slots"]
    assert len(operators)==4 and "⟦-⟧" in operators["S01C03"]
    content = "S01C03 BAD 1 vs speed squared\nS01C04 OK speeds\nS01C04 BAD duplicate\nS02C01 OK other"
    choice = dict(finish_reason="stop",message=dict(content=content))
    assert list(rows(msgs,dict(choices=[choice]))[7])==["S01C03"]
    choice["finish_reason"]="length"
    assert rows(msgs,dict(choices=[choice]))[7]=={}

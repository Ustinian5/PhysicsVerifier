from scripts import run_fixed33_tree as run
from scripts.prepare_fixed33_tree import MATCH


def test_missing_leaves_never_become_control_or_principle():
    rows = [dict(index=i, messages=[dict(content="solve"),dict(content="question")],
                 skill120b="SKILL", rule120b="LEAF" if leaf is not None else "",
                 treeexpert="ASTRA" if expert else "", ruleexpert="PRINCIPLE")
            for i,(leaf,expert,_) in enumerate(MATCH,1)]
    tasks = run.old.jobs(dict(rows=rows,seeds=[1,2,3]),run.ARMS)
    assert len(tasks)==246
    assert all("PRINCIPLE" not in q["messages"][1]["content"] for q in tasks.values())
    assert all(k.endswith("skill120b") for k in tasks if k.split("-")[0] in {"13","17","27"})
    assert sum(k.endswith("treeexpert") for k in tasks)==57


def test_same_question_denominators():
    rows = [dict(index=i,skill120b="s",**({"rule120b":"r"} if leaf is not None else {}),
                 **({"treeexpert":"t"} if expert else {}))
            for i,(leaf,expert,_) in enumerate(MATCH,1)]
    plan = dict(rows=rows,seeds=[1,2,3])
    answers = {f"{q['index']}-{seed}-{arm}":arm=="treeexpert" for q in rows
               for seed in plan["seeds"] for arm in (*run.ARMS,"pure","skillexpert")}
    result = run.summarize(plan,answers,{6,7,11,14,22,29,31,33})
    assert [v["total"] for v in result.values()] == [99,90,57,24]
    assert result["common"]["correct"]["treeexpert"] == 57
    assert result["same_history"]["paired"]["treeexpert_vs_rule120b"]["gains"] == 24

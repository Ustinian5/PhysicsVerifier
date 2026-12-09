"""The completion panel adds missing answers only."""
from scripts import extend_fixed33_tree as run
from scripts.prepare_fixed33_tree import MATCH as paired


def test_full33_shards_are_disjoint_and_exhaustive():
    assert set(run.EXTRA) == {i for i, (leaf, _, _) in enumerate(paired, 1) if leaf is None}
    assert set(run.MATCH) == {i for i, (_, peer, _) in enumerate(paired, 1) if peer is None}
    rows = [dict(index=i, messages=[dict(content="system"), dict(content="problem")],
                 treeexpert="new expert", rule120b="new production" if i in run.EXTRA else "",
                 ruleexpert="OLD PRINCIPLE", answer="HIDDEN") for i in run.MATCH]
    shards = {"0": list(run.EXTRA), **{str(i+1): list(run.MATCH)[i::3] for i in range(3)}}
    plan = dict(rows=rows, seeds=[1, 2, 3], shards=shards)
    expected = run.old.jobs(plan, run.ARMS)
    actual = {}
    for i in range(4):
        tasks = run.old.jobs(run.shard_plan(plan, i), run.ARMS)
        assert tasks.keys().isdisjoint(actual)
        assert all(key.endswith("rule120b" if i == 0 else "treeexpert") for key in tasks)
        actual.update(tasks)
    assert actual == expected and len(actual) == 51
    for task in actual.values():
        content = task["messages"][1]["content"]
        assert "HIDDEN" not in content and "OLD PRINCIPLE" not in content
        assert ("new expert" in content) != ("new production" in content)

"""Compare predicted coverage to rule text without changing any source selection."""
import argparse
from collections import Counter
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import source_increment as inc, select_sources33 as pick
from scripts.source_increment import ROOT, grade, pairs, require, save

WORK = Path("results/source_increment_20261219")
GUIDE = "f9304be69aec5e90d496027c02778e3c6656b6254b7d2cee81595093914275e6"
PLAN = "062c36389b7ba9fc9099f59c7ebaf68ae581de773f09ddbd4355b1ef33587150"
REFERENCE = "9f3a37837452489c1f2ca139cb629a70b379fb65bcb3376d8e1c77b6310f418b"
JOBS = ("j1", "j2", "j3")


def material():
    require(sha(ROOT/"reading.md") == GUIDE and sha(ROOT/"library_check.md") == PLAN,
            "Changed instructions")
    lock = grade.larger.ROOT / "lock.json"
    bank = pairs.base.ROOT / "rules.json"
    require(sha(lock) == grade.larger.LOCK and sha(bank) ==
            "887c7a8e2a3e2b6490b4272407bbbd0d837d3243ed3df1c91ed58d247a477a3b", "Library drift")
    members = read(lock)["order"][:24]
    entries = {r:e for r,e in read(bank)["entries"].items() if e["source"] in members}
    ids = sorted(entries, key=lambda r:digest(["rule-support",r]))
    aliases = {f"K{i:02}":r for i,r in enumerate(ids,1)}
    budgets = {str(n):[a for a,r in aliases.items() if entries[r]["source"] in members[:n]]
               for n in (12,24)}
    require([len(v) for v in budgets.values()] == [21,42], "Wrong budget")
    original = pairs.base.old.locked()
    needs = {f"{t}.{i}":e for t,v in original["needs"].items() for i,e in enumerate(v,1)}
    return aliases, budgets, needs, {a:entries[r]["text"] for a,r in aliases.items()}


def prepare():
    aliases, budgets, needs, rules = material()
    papers = read(pick.PUBLIC/"targets.json")
    require(digest(papers) == read(pick.RELEASE/"design.json")["targets"], "Changed public stems")
    jobs = {}
    for name in JOBS:
        order = sorted(rules,key=lambda k:digest([name,k]))
        packet = dict(papers=papers,needs=needs,
                      rules=[dict(code=k,text=rules[k]) for k in order])
        path = WORK / f"{name}.json"
        save(path,packet)
        jobs[name] = dict(order=order, visible=sha(path))
    save(ROOT/"library_lock.json",dict(plan=PLAN,guide=GUIDE,needs=digest(needs),
        targets=digest(papers),rules=digest(rules),jobs=jobs,budgets=budgets,aliases=aliases))

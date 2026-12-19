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


LOCK = "4c9ef135c8cd21d76f77d39aaec11f65cce3f692ef9010a763cd00a731e0d073"


def ballot(path, rules, needs):
    data = read(path)
    require(data.keys() == rules.keys(), "Missing reader assessment")
    scores = {}
    for r,item in data.items():
        require(set(item)=={"scope","hits"} and item["scope"].strip() and
                isinstance(item["hits"],dict) and item["hits"].keys() <= needs.keys(),
                f"Unknown need or empty response in {path} {r}")
        for k, (score, excerpt, reason) in item["hits"].items():
            require(type(score) is int and score in (1, 2) and excerpt.strip() and
                    excerpt in rules[r] and reason.strip(), f"Invalid excerpt in {path}, {r}, {k}")
            scores[r,k] = score
    return scores


def exposures(members, votes):
    """Take the majority grade on the same rule before taking the maximum over rules."""
    out = Counter()
    for r,k in set().union(*(v.keys() for v in votes)):
        if r in members:
            value = sorted(v.get((r,k),0) for v in votes)[len(votes)//2]
            out[k] = max(out[k],value)
    return out


def coverage(original, actual, needs):
    proposed = {k for k,v in original.items() if v == 2}
    actual_strong = {k for k in needs if actual[k] == 2}
    return dict(predicted=len(proposed), direct=len(actual_strong),
                kept=sorted(proposed & actual_strong),
                partial=sorted(k for k in proposed if actual[k] == 1),
                absent=sorted(k for k in proposed if not actual[k]),
                unpredicted=sorted(actual_strong - proposed))


def compare(spec, votes, needs, hits, outcomes):
    prior = Counter()
    for c in spec["base"]:
        prior |= Counter(hits[c])
    signals = {c:list(inc.gaps(hits[c],votes)) for c in spec["signals"]}
    arms = spec["groups"]
    matched = arms["strong"] + arms["control"]
    require(all(signals[c][0] == spec["signals"][c][0] for c in signals), "Changed B")
    results = {}
    for k,links in outcomes.items():
        before = inc.union(spec["base"], links)
        new = {c:links[c] - before for c in signals}
        results[k] = dict(paired=inc.predict(matched,new,signals),
                          same_b=inc.discrimination(matched,signals,new),
                          continuation=inc.predict(arms["continuation"],new,signals))
    return dict(coverage=coverage(prior,votes,needs), signals=signals, outcomes=results)


def useful(row):
    """Apply the previously written screen only to the 20 paired sources."""
    stats = row["median"]["outcomes"]
    key = stats["majority"]["same_b"]
    clear = key["higher"] > key["lower"] and key["tied"] <= key["higher"] + key["lower"]
    probes = [s["same_b"] for s in stats.values()] + [
        row[j]["outcomes"]["majority"]["same_b"] for j in JOBS]
    return clear and all(t["higher"] >= t["lower"] for t in probes)


def score():
    aliases, budgets, needs, rules = material()
    design = inc.design()
    require(sha(ROOT/"results.json") == REFERENCE and
            digest(design) == read(ROOT/"results.json")["features"], "Different enrollment")
    require(sha(ROOT/"library_lock.json") == LOCK, "Changed packet")
    locked = read(ROOT/"library_lock.json")
    require(locked["aliases"] == aliases and locked["budgets"] == budgets and
            locked["rules"] == digest(rules) and locked["needs"] == digest(needs),
            "Different rules or needs")
    paths = {job:ROOT/f"readers/{job}.json" for job in JOBS}
    ballots = {job:ballot(path,rules,needs) for job,path in paths.items()}
    outcomes,_ = inc.assess()
    hits = {c:r["hits"] for c,r in pairs.base.old.locked()["ratings"].items()}
    tables = {}
    for n, members in budgets.items():
        table = {}
        for mode in (*JOBS,"median"):
            group = list(ballots.values()) if mode == "median" else [ballots[mode]]
            actual = exposures(members,group)
            table[mode] = compare(design["stages"][n],actual,needs,hits,outcomes)
        tables[n] = table
    return dict(lock=LOCK, prior=REFERENCE, files={job:sha(path) for job,path in paths.items()},
                budgets=tables, proceed=all(useful(r) for r in tables.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","save","recount"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        result = score()
        path = ROOT/"library_results.json"
        if action == "save":
            save(path,result)
        require(result == read(path), "Recount differs")
        for n,rows in result["budgets"].items():
            row = rows["median"]
            print(n, "direct / expected",len(row["coverage"]["kept"]),row["coverage"]["predicted"],
                  "new score",row["outcomes"]["majority"]["same_b"])
        print("Meets the exploratory criterion",result["proceed"])

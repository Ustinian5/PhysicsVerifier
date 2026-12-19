"""Replay the original three public matching packets with compact annotations."""
import argparse
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import select_sources33 as pick, source_signal48 as diag
from scripts.select_sources33 import require, save

ROOT = Path("experiments/compact_match33")
WORK = Path("results/compact_match33_20261219")
BASE = diag.graded.ROOT
PRIOR = "823f52379ffc9de8675c33879d738dbb4f342f96792474d43d8521f9817616b8"
MODEL = "gpt-6.3-astra"
EFFORT = "max"
LOCK = "3dfe5bb5be7cc56ee1e6c13a73423f0d59fb0acddc05de86c3a9409d85cf29ed"


def prepare():
    design = read(pick.RELEASE / "design.json")
    old = diag.original.old.locked()
    src, tgt = pick.stems()
    needs, targets = pick.PUBLIC/"needs.json", pick.PUBLIC/"targets.json"
    require(read(targets) == tgt and digest(tgt) == design["targets"]
            and read(needs) == old["needs"] and digest(old["needs"]) == design["needs"]
            and sum(map(len,old["needs"].values())) == 93, "Visible inputs changed")
    require(sha(diag.ROOT/"results.json") == PRIOR and diag.report() == read(diag.ROOT/"results.json"),
            "Prior selection or blind review drift")
    packets = {}
    for i in range(3):
        pool = pick.PUBLIC/f"pool{i}.json"
        ids = list(old["candidates"].items())[i::3]
        require(read(pool)=={c:src[s] for c,s in ids}
                and list(read(pool)) == [c for c,_ in ids]
                and read(pick.PUBLIC/f"match{i}.json")=={c:old["ratings"][c] for c,_ in ids},
                "Packet or old grades changed")
        parts = (ROOT/"prompt.md",targets,needs,pool)
        payload = "".join(f"===== {p.name} =====\n{p.read_text()}\n" for p in parts)
        file = WORK/f"packet{i}.txt"
        file.parent.mkdir(parents=True,exist_ok=True)
        if not file.exists():
            with file.open("x",encoding="utf-8") as out:
                out.write(payload)
        require(file.read_text()==payload,"Packet changed")
        packets[str(i)] = dict(ids=[c for c,_ in ids],components={p.name:sha(p) for p in parts},
                               packet=sha(file))
    lock = dict(model=MODEL, effort=EFFORT, protocol=sha(ROOT/"protocol.md"), reference=PRIOR,
                previous=sha(pick.RELEASE/"selection.json"), usage=sha(BASE/"usage.json"), packets=packets)
    save(ROOT/"lock.json",lock)
    return lock


def parse(text, ids, needs):
    """Fail on missing, ambiguous, repeated or out-of-range labels."""
    valid = {f"{t}.{i+1}" for t, group in needs.items() for i in range(len(group))}

    def split(column, allowed):
        parts = [] if column == "-" else column.split(",")
        require(set(parts) <= set(allowed) and len(parts)==len(set(parts)), f"Bad labels {column}")
        return parts

    out = {}
    for line in text.splitlines():
        fields = line.split()
        require(len(fields)==4, f"Bad row {line}")
        c, strong, weak, risk = fields
        require(c in ids and c not in out, f"Unexpected or repeated {c}")
        high, low = split(strong, valid), split(weak, valid)
        require(set(high).isdisjoint(low), f"Conflicting grades for {c}")
        out[c] = dict(hits={**dict.fromkeys(high, 2), **dict.fromkeys(low, 1)}, risk=split(risk, needs))
    require(set(out) == set(ids), f"Missing rows {set(ids)-set(out)}")
    return out


def compare(a, b):
    def encode(group):
        return [list(x) if isinstance(x,tuple) else x for x in sorted(group)]

    return dict(before=len(a), after=len(b), shared=len(a&b),
                kept_pct=diag.graded.ratio(len(a&b),len(a)),
                from_original_pct=diag.graded.ratio(len(a&b),len(b)),
                lost=encode(a-b), added=encode(b-a))


def positive(rows, eligible, strong_only=True):
    return {(s,t) for s in eligible for t,v in rows[s]["hits"].items() if v==2 or not strong_only}


def per_source(pairs, eligible):
    out = {c:set() for c in eligible}
    for c,need in pairs:
        out[c].add(diag.paper(need))
    return out


def multiple(volumes):
    return {c for c,ts in volumes.items() if len(ts)>=2}


def valid_sources(by_source, volumes):
    """Group frozen evidence by a pre-review signal. Do not impute unassessed outcomes."""
    groups = {}
    for name in diag.BANDS:
        rows = [r for r in by_source.values() if diag.band(volumes[r["candidate"]]) == name]
        groups[name] = dict(n=len(rows), effective=sum(bool(r["observed"]) for r in rows),
                            novel=sum(bool(r["added"]) for r in rows),
                            novel_roots=sum(len(r["added"]) for r in rows))
    return groups


def costs(new):
    old = read(BASE/"usage.json")
    keys = diag.graded.MATCH
    require(set(new)==set(keys[1:]), "Wrong jobs")
    compact = {**new,keys[0]:old[keys[0]]}
    totals = {}
    for stage, jobs in (("selection",keys),("matching",keys[1:])):
        baseline, trial = [diag.graded.summary(r,jobs) for r in (old,compact)]
        fields = ("total","input","cached","uncached_input","output","ms")
        totals[stage] = dict(before=baseline, after=trial,
                             saved={k:baseline[k]-trial[k] for k in fields},
                             saved_pct={k:diag.graded.ratio(baseline[k]-trial[k],baseline[k]) for k in fields})
    return totals


def score():
    lock = read(ROOT/"lock.json")
    original = diag.original.old.locked()
    require(sha(ROOT/"lock.json")==LOCK and sha(ROOT/"protocol.md")==lock["protocol"]
            and sha(pick.RELEASE/"selection.json")==lock["previous"]
            and sha(BASE/"usage.json")==lock["usage"]
            and lock["reference"]==sha(diag.ROOT/"results.json")==PRIOR, "Changed experiment inputs")
    prior = read(diag.ROOT/"results.json")
    require(diag.report()==prior, "Historical ratings changed")
    rows, files = {}, {}
    for i, spec in lock["packets"].items():
        file = ROOT/f"m{i}.txt"
        expected = list(original["candidates"])[int(i)::3]
        require(spec["ids"]==expected and sha(ROOT/"prompt.md")==spec["components"]["prompt.md"],
                "Packet drift")
        rows.update(parse(file.read_text(),expected,original["needs"]))
        files[file.name] = sha(file)
    before = original["ratings"]
    eligible = {c for c,sid in original["candidates"].items() if sid not in original["blocked"]}
    require(set(rows)==set(before) and len(before)==166 and len(eligible)==162, "Changed cohort")
    old_risk, new_risk = ({(c,t) for c,r in data.items() for t in r["risk"]} for data in (before,rows))
    a, b = (positive(data,eligible) for data in (before,rows))
    left, right = (per_source(p,eligible) for p in (a,b))
    first, second = map(multiple,(left,right))
    require(len(first)==prior["multiple_strong"]==27, "Wrong denominator")
    shared_papers = {s:left[s]&right[s] for s in eligible}
    shared_relations = per_source(a&b,eligible)
    inherited = prior["by_source"]
    same_papers = multiple(shared_papers)
    same_needs = multiple(shared_relations)
    require(same_needs <= same_papers <= (first & second), "Retention mismatch")
    changed = first - second
    downgraded = {(c,t) for c,t in a-b if rows[c]["hits"].get(t)==1}
    new_alerts = {c for c,_ in new_risk} & eligible
    original_useful = {trial["candidate"] for trial in inherited.values() if trial["observed"]}
    return dict(lock=LOCK, responses=files, receipts=sha(ROOT/"usage.json"),
                cost=costs(read(ROOT/"usage.json")), eligible=len(eligible),
                source=compare(first,second),
                lost_to_one=sorted(c for c in changed if len(right[c])==1),
                lost_to_none=sorted(c for c in changed if not right[c]),
                strong_to_partial=len(downgraded), strong_to_zero=len(a-b-downgraded),
                unchanged_papers_at_least_two=sorted(same_papers),
                unchanged_needs_on_two_papers=sorted(same_needs),
                source_detail={c:dict(before=sorted(left[c]), after=sorted(right[c]))
                               for c in sorted(first|second)},
                strong_paper=compare(*({(s,diag.paper(t)) for s,t in p} for p in (a,b))),
                strong_relation=compare(a,b),
                all_positive=compare(*(positive(r,eligible,False) for r in (before,rows))),
                risks=compare(old_risk,new_risk),
                risk_sources=compare(*({s for s,_ in p} for p in (old_risk,new_risk))),
                excluding_new_alerts=compare(first-new_alerts,second-new_alerts),
                reviewed_48=dict(before=valid_sources(inherited,left),
                                 after=valid_sources(inherited,right),
                                 effective_multi=compare(first&original_useful,second&original_useful)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=["prepare","report","recount"])
    stage = parser.parse_args().step
    if stage=="prepare":
        prepare()
        require(sha(ROOT/"lock.json")==LOCK, "Unexpected input lock")
        return
    result = score()
    path = ROOT/"results.json"
    if stage=="report":
        save(path,result)
    require(read(path)==result,"Published diagnostics changed")
    print("Retained",result["source"],"same two papers",len(result["unchanged_papers_at_least_two"]))
    print("Token savings (%)", {k:v["saved_pct"]["total"] for k,v in result["cost"].items()})


if __name__ == "__main__":
    main()

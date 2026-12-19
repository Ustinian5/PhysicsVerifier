"""Recount blind votes for two arms of new sources against one fixed library."""
import argparse
from collections import Counter
from itertools import product

from rule_framework.verified_resume import read, sha
from scripts import expert_sources33 as base, score_expert_mix48 as larger
from scripts import score_expert_sources33 as grade, source_pairs20 as design
from scripts.source_pairs20 import ROOT, WORK, require, save

LOCK = "84222be3edc2c18b5fc0b65df0f48cae5991cfff057dc2bf3a2a8fca46277c7b"
ARMS = ("strong", "control")
POLICIES = {"majority":lambda v: sum(v)>=2, "first_two":lambda v: all(v[:2]), "unanimous":all}


def bound():
    sel = design.frozen()
    lock, bank, readers = (read(ROOT/f"{file}.json") for file in ("lock","rules","readers"))
    require(sha(ROOT/"lock.json")==LOCK==bank["lock"] and lock["selection"]==design.SELECTION
            and lock["isolation"]==sha(ROOT/"isolation.json"),"Changed enrollment")
    _, _, valid, before = grade.bound()
    require(sha(ROOT/"rules.json")==readers["rules"] and
            readers["guide"]==lock["guide"]==before["guide"] and readers["targets"]==before["targets"],
            "Changed evaluations")
    candidates = design.roster()[0]
    require({k:r["source"] for k,r in lock["jobs"].items()}==
            {k:candidates[c] for k,c in sel["codes"].items()} and
            bank["states"].keys()==lock["jobs"].keys(), "Unbound source")
    recorded = []
    for k,state in bank["states"].items():
        require(state["status"] in ("no_error_found","error_found","uncertain","invalid_output")
                and (not state["rules"] or state["status"]=="error_found") and len(state["rules"])<=2,
                "Invalid first review state")
        for r in state["rules"]:
            entry = bank["entries"][r]
            require(entry["source"]==k and entry["text"].strip(), "Unbound rule")
            recorded.append(r)
    require(len(recorded)==len(set(recorded))==len(bank["entries"]), "Missing rule")
    return sel, bank, valid, readers


def third():
    _, bank, valid, readers = bound()
    grade.distribute_third(bank, valid, readers, ROOT, WORK)


def deltas(pairs, reached, prior):
    """Deltas for one assignment. Recompute set unions even for label exchanges."""
    def measures(group):
        covered = set().union(*(reached[k] for k in group))
        return sum(bool(reached[k]) for k in group), len(covered-prior)
    a,b = (measures(side) for side in zip(*pairs,strict=True))
    return dict(effective=a[0]-b[0], added=a[1]-b[1])


def compare(pairs, reached, prior):
    observed = deltas(pairs,reached,prior)
    extreme = {k:0 for k in observed}
    for reverse in product((False,True),repeat=len(pairs)):
        swapped = [p[::-1] if flip else p for p,flip in zip(pairs,reverse,strict=True)]
        d = deltas(swapped,reached,prior)
        for k,v in d.items():
            extreme[k] += abs(v)>=abs(observed[k])
    drop = [deltas(pairs[:i]+pairs[i+1:],reached,prior) for i in range(len(pairs))]
    direction = Counter(("both" if reached[a] and reached[b] else "strong_only" if reached[a]
                         else "control_only" if reached[b] else "neither") for a,b in pairs)
    return dict(delta=observed, pairs=dict(direction), drop_one_pair=drop,
                swaps=2**len(pairs), absolute_at_least_observed=extreme)


def policy_result(name, sel, bank, votes, old):
    accept = POLICIES[name]
    prior = {r["target"] for r in old["confirmed"] if accept(r["votes"])}
    previous = old["runs"] if name=="majority" else old["strict"][name]
    require(len(prior)==previous["48"]["roots"], "Inconsistent 48-source reference")
    pairs = [(p["strong"],p["control"]) for p in sel["pairs"]]
    reached = {s:set() for s in bank["states"]}
    for (rule,t),v in votes.items():
        if accept(v):
            reached[bank["entries"][rule]["source"]].add(t)
    groups = {}
    for key, members in zip(ARMS,zip(*pairs,strict=True),strict=True):
        covered = set().union(*(reached[s] for s in members))
        groups[key] = dict(n=len(members), rules=sum(len(bank["states"][s]["rules"]) for s in members),
            effective=sum(bool(reached[s]) for s in members),
            new_sources=sum(bool(reached[s]-prior) for s in members),
            roots=len(covered), papers=len({design.signal.paper(t) for t in covered}),
            added=len(covered-prior), total=len(covered|prior), new_roots=sorted(covered-prior),
            by_source={s:sorted(reached[s]) for s in members})
    a,b = (set(groups[k]["new_roots"]) for k in ARMS)
    return dict(baseline=len(prior), groups=groups, both_new=sorted(a&b),
                strong_only_new=sorted(a-b), control_only_new=sorted(b-a),
                **compare(pairs,reached,prior))


def score():
    sel, bank, valid, readers = bound()
    old = read(larger.ROOT/"results.json")
    require(sha(larger.ROOT/"results.json")==design.signal.RESULT and old==larger.score(),
            "Original library cannot be reproduced")
    votes,files = grade.votes(bank["entries"], valid, readers, ROOT)
    usage = read(ROOT/"usage.json")
    require(usage.keys()==bank["states"].keys() | files.keys() and all(
        r["model"]=="gpt-6.3-astra" and r["effort"]=="medium" for r in usage.values()),
        "Author or reader mismatch")
    return dict(lock=LOCK, baseline=design.signal.RESULT,
        files={k:sha(ROOT/f"{k}.json") for k in ("rules","readers","third","usage")},
        ballots=files, rules=len(bank["entries"]), comparisons=len(bank["entries"])*len(valid),
        third=len(votes), confirmed=[dict(rule=r,target=t,votes=v)
            for (r,t),v in sorted(votes.items()) if POLICIES["majority"](v)],
        policies={k:policy_result(k,sel,bank,votes,old) for k in POLICIES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("third","score","recount"))
    stage = parser.parse_args().stage
    if stage=="third":
        return third()
    if stage=="score":
        save(ROOT/"usage.json",{**read(WORK/"authors_usage.json"),**read(WORK/"readers_usage.json")})
    result = score()
    if stage=="score":
        save(ROOT/"results.json",result)
    require(result==read(ROOT/"results.json"),"Published scores differ")
    for name,r in result["policies"].items():
        print(name,"reference",r["baseline"],"effective & added",
              [(x["effective"],x["added"]) for x in r["groups"].values()],r["pairs"])


if __name__ == "__main__":
    main()

"""Exact sensitivity to tied source choices in the fixed 12+12 comparison."""
import argparse
import csv
import io
from collections import Counter
from itertools import combinations
from math import comb, lcm
from statistics import median
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import source_extend24 as ext
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_ties24")
OLD = "00ba59bceaca1c00aec320b9bc77276531c224838294e510b1970737be871ce3"
# Each upper nine-set carries the same mass. C158 is consumed by the original list.
UNIT = lcm(comb(8,3),comb(9,3))


def layout(plan, families):
    base = plan["base"]
    strong = plan["lists"]["breadth"]
    top = [c for c in strong if plan["strength"][c] > 2]
    tied = [c for c in strong if plan["strength"][c] == 2]
    original = plan["additions"]["original"]
    fixed = plan["additions"]["alternate"]
    require(len(base) == len(original) == len(fixed) == 12 and len(top) == 3 and len(tied) == 15
            and strong[:18] == top + tied and plan["additions"]["breadth"] == top+tied[:9],
            "Wrong tie block")
    common = original[:6] + top
    require(fixed[::2] == original[:6] and fixed[1::2] == top+tied[:3],
            "Different prior alternation")
    pool = set(base+original+strong[:18])
    require(len(pool) == len({families[c] for c in pool}) == 40 and
            set(original) & set(strong[:18]) == {"C158","C133"} and
            set(common) & set(tied) == {original[0]} == {"C158"} and "C131" in tied,
            "Changed cross-list overlap")
    return dict(base=base,original=original,fixed=fixed,top=top,tied=tied,
                joint_prefix=common,skip=original[0])


def comparison(a,b):
    """Compare effective sources and distinct new errors. Counts have common denominators."""
    x = (a[0] > b[0]) - (a[0] < b[0])
    y = (a[1] > b[1]) - (a[1] < b[1])
    return (x,y)


def table(freq):
    n = sum(freq.values())
    def axis(index):
        return {key:sum(w for pair,w in freq.items() if pair[index] == s)
                for key,s in (("win",1),("tie",0),("loss",-1))}
    return dict(mass=n, effective=axis(0), added=axis(1), both_strict=freq[1,1],
                neither_worse=sum(v for (i,j),v in freq.items() if min(i,j)>=0),
                combinations={f"{i},{j}":v for (i,j),v in sorted(freq.items())})


def distribution(freq):
    n = sum(freq.values())
    return dict(minimum=min(freq), maximum=max(freq),median=median(freq.elements()),
                mean=sum(k*v for k,v in freq.items())/n,
                counts={str(k):v for k,v in sorted(freq.items())})


def paired_choices(nine, skip):
    """Distinct triples and their multiplicity for a uniformly ordered tie block."""
    available = tuple(c for c in nine if c != skip)
    require(len(nine) == len(set(nine)) == 9, "Nine distinct sources required")
    weight, rem = divmod(UNIT, comb(len(available),3))
    require(not rem,"Nonintegral weights")
    return combinations(available,3), weight


def benchmark(a,b):
    # To beat both baselines a source set must clear the larger value of each metric.
    return max(a[0],b[0]), max(a[1],b[1])


def summarize(layout, links, tied, writer=None):
    base, top = layout["base"], layout["top"]
    prior = ext.coverage(links,base)
    def score(members):
        return sum(bool(links[s]) for s in members), len(ext.coverage(links,members) - prior)

    original = score(layout["original"])
    fixed = score(layout["fixed"])
    thresholds = {"original":original, "fixed":fixed, "both":benchmark(original,fixed)}
    tests = {key:Counter() for key in (*thresholds,"same_order","same_order_both")}
    alt = {trio:score(layout["joint_prefix"]+list(trio))
           for trio in combinations([s for s in tied if s != layout["skip"]],3)}
    values, marginal = Counter(), Counter()
    inclusion = Counter()
    for nine in combinations(tied,9):
        current = score(top+list(nine))
        values[current] += 1
        inclusion.update(nine)
        for key,t in thresholds.items():
            tests[key][comparison(current,t)] += 1
        triples,w = paired_choices(nine,layout["skip"])
        same = same_both = 0
        for triple in triples:
            marginal[triple] += w
            a = alt[triple]
            diff = comparison(current,a)
            joint = comparison(current,benchmark(original,a))
            tests["same_order"][diff] += w
            tests["same_order_both"][joint] += w
            same += diff == (1,1)
            same_both += joint == (1,1)
        if writer is not None:
            new = ext.coverage(links,top+list(nine)) - prior
            writer.writerow([" ".join(nine),*current," ".join(sorted(new)),UNIT//w,same,same_both])
    n = comb(len(tied),9)
    require(sum(values.values()) == n and set(inclusion) == set(tied)
            and set(inclusion.values()) == {comb(len(tied)-1,8)}, "Unequal combination counts")
    require(marginal.keys()==alt.keys() and len(set(marginal.values()))==1
            and sum(marginal.values()) == UNIT*n, "Biased alternating marginal")
    counts = [Counter(), Counter()]
    for scores,freq in values.items():
        for i,v in enumerate(scores):
            counts[i][v] += freq
    return dict(combinations=n, initial_effective=sum(bool(links[s]) for s in base),
                initial_coverage=len(prior), original=list(original), fixed=list(fixed),
                effective=distribution(counts[0]), added=distribution(counts[1]),
                joint={f"{a},{b}":v for (a,b),v in sorted(values.items())},
                comparisons={k:table(v) for k,v in tests.items()},
                joint_weight_per_set=UNIT, alternate_sets=len(alt))


PROTOCOL = "9db634047fdf287ef1fb8b086e401ab520e42f3cff2076587b91ec0f6a7f2f03"


def inputs():
    from scripts import source_increment as inc
    require(sha(ROOT/"protocol.md")==PROTOCOL and sha(ext.ROOT/"results.json")==OLD
            and ext.score()==read(ext.ROOT/"results.json"), "Different extension release")
    l = layout(ext.frozen(),ext.pairs.roster()[1])
    links,_ = inc.assess()
    return l,links


def analyze(l,links,exclude):
    tied = [x for x in l["tied"] if not (exclude and x=="C131")]
    ids = sorted(set(l["base"]+l["top"]+l["original"]+tied))
    reuse = ext.sources({"chosen":ids})
    require(len(reuse)==len(ids) and all(set(ids) <= v.keys() for v in links.values()),
            "Missing reviews")
    buffer = io.StringIO()
    writer = csv.writer(buffer,lineterminator="\n")
    writer.writerow(["nine","effective_of_12","added","new_roots","eligible_alternates",
                     "wins_both_metrics_same_order","wins_both_metrics_vs_both_same_order"])
    results = {k:summarize(l,v,tied,writer if k=="majority" else None) for k,v in links.items()}
    result = dict(plan=PROTOCOL, reference=OLD, source_hash=digest(reuse),
                  source_count=len(ids), rule_count=sum(len(v["rules"]) for v in reuse.values()),
                  top=l["top"], tied=tied, policies=results)
    return result,buffer.getvalue()


def publish(l, links, exclude, create):
    result,rows = analyze(l,links,exclude)
    tag = "without_C131" if exclude else "all"
    path = ROOT/(tag+".csv")
    if create and not path.exists():
        with path.open("x",encoding="utf-8",newline="") as stream:
            stream.write(rows)
    require(path.read_bytes()==rows.encode("utf-8"), "Per-combination tables differ")
    result["csv_sha256"] = sha(path)
    record = ROOT/(tag+".json")
    if create:
        save(record,result)
    require(read(record)==result,"Different sensitivity results")
    for k,v in result["policies"].items():
        print(tag,k, v["combinations"], "both metrics vs both fixed",
              v["comparisons"]["both"]["both_strict"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("verify","save","recount"))
    action = parser.parse_args().stage
    if action in ("verify","save"):
        ext.check_originals()
    l,links = inputs()
    for omit in (False,True):
        publish(l,links,omit,action=="save")


if __name__ == "__main__":
    main()

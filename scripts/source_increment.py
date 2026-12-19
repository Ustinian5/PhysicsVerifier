"""Retrospective coverage of fixed additions to the mixed library, without reranking."""
import argparse
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import score_source_pairs20 as grade, source_pairs20 as pairs
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_increment")
PLAN = "ceb93d00190846e38d434dbc7f07c7abc4bff9d0c495625807f8d92c347c95b2"
PAIRED = "0beaf41c8993161f2cc715d1352c4b49de5bec8d0d9e8d2778837750caf6735b"
SIZES = (6, 12, 24, 48)


def paper(key):
    return key.split(".", 1)[0]


def gaps(hits, covered):
    """Each paper contributes at most once, and only for a strong match."""
    per_paper = {}
    for need, score in hits.items():
        if score == 2:
            t = paper(need)
            per_paper[t] = max(per_paper.get(t, 0), 2 - covered.get(need, 0))
    return len(per_paper), sum(per_paper.values())


def design():
    """Compute all question-only features before loading any assessments."""
    require(sha(ROOT / "protocol.md") == PLAN, "Changed analysis plan")
    selection = pairs.frozen()
    candidates, families, _, _ = pairs.roster()
    original = pairs.base.old.locked()
    code = {sid: c for c, sid in candidates.items()}
    needs = {f"{t}.{i+1}" for t, v in original["needs"].items() for i in range(len(v))}
    ratings = {c: original["ratings"][c]["hits"] for c in candidates}
    require(len(needs) == 93 and all(row.keys() <= needs for row in ratings.values()), "Demand drift")
    old = [code[s] for s in read(pairs.OLD)["ids"]]
    arms = {k: [selection["codes"][p[k]] for p in selection["pairs"]] for k in grade.ARMS}
    require(len({families[c] for c in old + sum(arms.values(), [])}) == 68, "Family collision")
    multi = {c for c in ratings if gaps(ratings[c], {})[0] >= 2}
    require(set(arms["strong"]) <= multi and not set(arms["control"]) & multi, "Changed strata")
    strata = dict(multi_sources=len(multi), multi_families=len({families[c] for c in multi}),
                  multi_papers=len({paper(k) for c in multi for k,v in ratings[c].items() if v == 2}))
    stages = {}
    for n in SIZES:
        base = old[:n]
        used = {families[c] for c in base}
        best = Counter()
        for c in base:
            best |= Counter(ratings[c])
        available = {c: gaps(hits, best) for c,hits in ratings.items() if families[c] not in used}
        groups = arms.copy()
        if n + 10 <= len(old):
            groups["continuation"] = old[n:n+10]
        require(all(len(v) == 10 and set(v) <= available.keys() for v in groups.values()), "Prefix leak")
        stats = dict(remaining_families=len(set(families.values()) - used),
                     gap_families=len({families[c] for c,(_,g) in available.items() if g}),
                     strong_needs=sum(v == 2 for v in best.values()))
        stages[str(n)] = dict(base=base, groups=groups, stats=stats,
                              signals={c:list(available[c]) for v in groups.values() for c in v})
    return dict(strata=strata, stages=stages)


def assess():
    """Replay prior majority decisions. Both stricter variants are subsets of the majority."""
    require(sha(pairs.ROOT / "results.json") == PAIRED, "Changed paired reference")
    recent = grade.score()
    require(recent == read(pairs.ROOT / "results.json"), "Paired votes changed")
    reference = grade.larger.ROOT
    old = read(reference / "results.json")
    original = read(reference / "lock.json")
    current = read(pairs.ROOT / "lock.json")
    require(all(original[k] == current[k] for k in
                ("author","effort","guide","gold","prompt","source_inputs","taxonomy")),
            "Inconsistent reference or author profile")
    reverse = {sid:c for c,sid in pairs.roster()[0].items()}
    sources = {s: reverse[job["source"]] for lock in (original,current) for s,job in lock["jobs"].items()}
    entries = {r: sources[x["source"]] for path in (pairs.base.ROOT,reference,pairs.ROOT)
               for r,x in read(path / "rules.json")["entries"].items()}
    require(len(sources) == len(set(sources.values())) == 68 and len(entries) == 108, "Inconsistent keys")
    usage = {**read(reference / "usage.json"), **read(pairs.ROOT / "usage.json")}
    cost = {c: usage[s]["input"] + usage[s]["output"] for s,c in sources.items()}
    policies = {}
    for name, accept in grade.POLICIES.items():
        links = {c:set() for c in sources.values()}
        for vote in old["confirmed"] + recent["confirmed"]:
            if accept(vote["votes"]):
                links[entries[vote["rule"]]].add(vote["target"])
        policies[name] = links
    return policies, cost


def expected_distinct(freq, m):
    """Expected unique roots in m pair draws without replacement (descriptive only)."""
    total = sum(freq.values())
    require(0 <= m <= total, "Invalid sample size")
    if not m:
        return 0.0
    den = comb(total, m)
    return round(float(sum(Fraction(den - comb(total-f, m), den) for f in freq.values())), 4)


def discrimination(codes, signals, novel):
    """Compare G only between sources with the same strong paper count B."""
    higher = tied = lower = 0
    for a in codes:
        if not novel[a]:
            continue
        for b in codes:
            if novel[b] or signals[a][0] != signals[b][0]:
                continue
            delta = signals[a][1] - signals[b][1]
            higher += int(delta > 0)
            tied += int(delta == 0)
            lower += int(delta < 0)
    n = higher + tied + lower
    return dict(higher=higher, tied=tied, lower=lower,
                rate=round((higher + tied/2) / n, 4) if n else None)


def union(codes, links):
    return set().union(*(links[c] for c in codes))


def predict(codes, novel, signals):
    positive = [c for c in codes if signals[c][1] > 0]
    zero = [c for c in codes if signals[c][1] == 0]
    return dict(gap=len(positive), gap_useful=sum(bool(novel[c]) for c in positive),
                no_gap=len(zero), no_gap_useful=sum(bool(novel[c]) for c in zero),
                lost_without_zero=sorted(union(zero,novel) - union(positive,novel)))


def stage(spec, links, cost):
    prior = union(spec["base"], links)
    old_papers = {paper(t) for t in prior}
    arms, signals = spec["groups"], spec["signals"]
    novel = {c: links[c] - prior for c in signals}
    paired = arms["strong"] + arms["control"]
    freq = {k: Counter(t for c in v for t in links[c]) for k,v in arms.items()}
    m = min(sum(freq[k].values()) for k in grade.ARMS)
    rows = {}
    for name, members in arms.items():
        covered = set(freq[name])
        added = covered - prior
        row = dict(effective=sum(bool(links[c]) for c in members), hits=sum(freq[name].values()),
                   distinct=len(covered), repeat=len(covered & prior), added=len(added),
                   incremental_sources=sum(bool(novel[c]) for c in members),
                   added_roots=sorted(added), new_papers=sorted({paper(t) for t in added} - old_papers),
                   total=len(prior | covered), tokens=sum(cost[c] for c in members),
                   proxy=predict(members,novel,signals))
        if name in grade.ARMS:
            row["standardized"] = expected_distinct(freq[name],m)
        rows[name] = row
    return dict(prior=len(prior), groups=rows, matched_hits=m, paired=predict(paired,novel,signals),
                same_b=discrimination(paired,signals,novel))


def summarize():
    features = design()
    policies, cost = assess()
    results = {}
    for name,links in policies.items():
        results[name] = {}
        for n,spec in features["stages"].items():
            row = stage(spec,links,cost)
            without = stage(spec,{**links, "C131":set()},cost)
            row["without_C131"] = dict(prior=without["prior"],
                                      added={k:v["added"] for k,v in without["groups"].items()})
            results[name][n] = row
    return dict(protocol=PLAN, old=pairs.signal.RESULT, paired=PAIRED, features=digest(features),
                strata=features["strata"], pool={n:v["stats"] for n,v in features["stages"].items()},
                policies=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("save","recount"))
    result = summarize()
    dst = ROOT / "results.json"
    if parser.parse_args().stage == "save":
        save(dst,result)
    require(read(dst) == result, "Recount differs")
    for n,row in result["policies"]["majority"].items():
        print(n, "prior",row["prior"], "added", {k:v["added"] for k,v in row["groups"].items()},
              "same B",row["same_b"])

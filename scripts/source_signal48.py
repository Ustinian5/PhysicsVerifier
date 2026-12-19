"""Diagnose frozen selection, without changing enrollment or asking for new judgements."""
import argparse
import math
from collections import Counter
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import expert_sources33 as original, score_expert_mix48 as graded, select_sources33 as pick
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_signal48")
PLAN = "aa6b5a2cb09d589f3c7bc6e5cf6b887f8c7224b24c3e8d01e525269397707d47"
RESULT = "fb85eccb1bc65cdfb208466da1ec785bc60a7543f6a18c4c08ca6f1244ed0dd2"
SIGNALS = ("lexical", "physical", "mean")
BANDS = ("none", "one", "multiple")


def midranks(scores):
    """Integer units of 1/(2*n). No match earns zero, including the all-zero case."""
    lower, values = 0, {}
    for value, freq in sorted(Counter(scores.values()).items()):
        require(math.isfinite(value) and value >= 0, "Expected nonnegative similarity")
        values[value] = 2*lower+freq if value else 0
        lower += freq
    return {s:values[v] for s,v in scores.items()}


def signals(lexical, physical):
    require(lexical.keys() == physical.keys() and len(lexical) >= 2, "Inconsistent target set")
    ids = next(iter(lexical.values())).keys()
    by_source = {s:[] for s in ids}
    for t in lexical:
        require(lexical[t].keys() == physical[t].keys() == ids, "Inconsistent candidate set")
        a, b = midranks(lexical[t]), midranks(physical[t])
        for s in ids:
            by_source[s].append((a[s], b[s], a[s]+b[s]))
    # Sum and mean have the same order. Integer units keep exact ties.
    return {s:{name:sorted(col)[-2] for name,col in zip(SIGNALS, zip(*row), strict=True)}
            for s,row in by_source.items()}


def compute_features(source_stems, target_stems, lexical):
    from scripts.physics_relation_cues import features, similarity
    sx = {c:features(stem) for c,stem in source_stems.items()}
    tx = {t:features(stem) for t,stem in target_stems.items()}
    physical = {t:{c:similarity(x,y) for c,y in sx.items()} for t,x in tx.items()}
    return signals(lexical, physical)


def extract():
    """Replay only public-stem inputs. Never condition scores on membership in the 48."""
    require(sha(ROOT / "protocol.md") == PLAN, "Protocol changed")
    src, tgt = pick.stems()
    original_mask = read(pick.WORK / "family_mask.json")
    plan = original.old.locked()
    require(digest(original_mask) == read(pick.RELEASE / "design.json")["mask"], "Wrong safety mask")
    families = original_mask["kept"]
    raw = pick.rank(src, tgt, families)
    ids = pick.shortlist(raw, families)
    require(ids == plan["candidates"] and len(ids) == 166, "Shortlist drift")
    eligible = {c:s for c,s in ids.items() if s not in plan["blocked"]}
    require(len(eligible) == 162, "Risk exclusion drift")
    reverse = {s:c for c,s in eligible.items()}
    merged = plan["merged_components"]
    groups = {c:merged.get(families[s], families[s]) for c,s in eligible.items()}
    # Recover which individual questions made each original top six before exclusions.
    hits = {c:[] for c in eligible}
    for t,row in raw.items():
        seen = set()
        for s in sorted(row,key=lambda sid:(-row[sid],sid)):
            if families[s] in seen:
                continue
            seen.add(families[s])
            if s in reverse:
                hits[reverse[s]].append(t)
            if len(seen)==6:
                break
    require(all(hits.values()), "Missing retrieval")
    lexical = {t:{c:r[s] for c,s in eligible.items()} for t,r in raw.items()}
    public = {c:src[s] for c,s in eligible.items()}
    scores = compute_features(public,tgt,lexical)
    return dict(protocol=PLAN, selection=sha(pick.RELEASE/"selection.json"),
                extractor=sha(Path("scripts/physics_relation_cues.py")),
                input=digest([public,tgt,lexical]), retrieved=hits, scores=scores, families=groups)


def discrimination(scores, positive):
    """Fraction of positive/negative pairs correctly ordered, counting ties as half."""
    require(positive <= scores.keys(), "Label outside pool")
    other = scores.keys()-positive
    den = len(positive)*len(other)
    twice = sum(2*(scores[i]>scores[j]) + (scores[i]==scores[j]) for i in positive for j in other)
    return dict(n=len(scores), positive=len(positive), comparisons=den,
                concordance=round(twice/(2*den),6) if den else None)


def fixed_screen(scores, positive, n):
    """Expected true positives for a screening cap, no favourable tie-breaking."""
    require(0 < n <= len(scores) and positive <= scores.keys(), "Bad cap or label")
    threshold = sorted(scores.values(),reverse=True)[n-1]
    above = {s for s,v in scores.items() if v>threshold}
    tied = {s for s,v in scores.items() if v==threshold}
    take = n-len(above)
    guaranteed = len(above & positive)
    return dict(n=n, tied=len(tied), take=take, fixed=guaranteed, positive_tied=len(tied & positive),
                expected=round(guaranteed+take*len(tied & positive)/len(tied),4),
                low=guaranteed+max(0,take-len(tied-positive)),
                high=guaranteed+min(take,len(tied & positive)))


def paper(root):
    return root.split(".")[0]


def band(ts):
    return BANDS[min(len(ts),2)]


def classify(order, states, reached):
    covered = set()
    incidence = Counter(t for s in order for t in reached[s])
    rows = {}
    for s in order:
        require(not reached[s] or states[s]["rules"], "Positive without a rule")
        fresh = reached[s]-covered
        only = {t for t in reached[s] if incidence[t]==1}
        status = ("new" if fresh else "repeat" if reached[s] else
                  "unmatched" if states[s]["rules"] else "empty")
        rows[s] = dict(status=status, added=sorted(fresh), irreplaceable=sorted(only))
        covered.update(reached[s])
    return rows


def totals(rows, members):
    counts = Counter(rows[s]["status"] for s in members)
    return dict(n=len(members), valid=counts["new"]+counts["repeat"],
                sources={k:counts[k] for k in ("empty","unmatched","repeat","new")},
                new_roots=sum(len(rows[s]["added"]) for s in members),
                exclusive_sources=sum(bool(rows[s]["irreplaceable"]) for s in members))


def cost_diagnostic():
    usage = read(graded.ROOT/"usage.json")
    selected = graded.summary(usage, graded.MATCH)
    match = graded.summary(usage, graded.MATCH[1:])
    authors = graded.summary(usage, read(graded.ROOT/"lock.json")["order"])
    equivalents = {}
    for name, fields in (("total", ("total",)), ("cache_free", ("uncached_input", "output"))):
        mean = sum(authors[k] for k in fields)/authors["tasks"]
        equivalents[name] = {label:round(sum(row[k] for k in fields)/mean,3)
                             for label,row in (("all_selection",selected),("matching_only",match))}
    return dict(selection=selected, matching=match, author_equivalents=equivalents,
                matching_fraction={k:round(match[k]/selected[k],6)
                                   for k in ("total","uncached_input","cached","output","ms")})


def report():
    feature_file = ROOT/"signals.json"
    evidence = read(feature_file)
    old = original.old.locked()
    require(sha(ROOT/"protocol.md") == PLAN == evidence["protocol"]
            and sha(pick.RELEASE/"selection.json") == evidence["selection"]
            and sha(Path("scripts/physics_relation_cues.py")) == evidence["extractor"],
            "Signal or protocol changed")
    lock, base, _, fresh, _, valid = graded.bound()
    previous = graded.score()
    require(sha(graded.ROOT/"results.json") == RESULT
            and previous == read(graded.ROOT/"results.json"), "Previous decisions changed")
    rules = {**base["entries"], **fresh["entries"]}
    states = {**base["states"], **fresh["states"]}
    order = lock["order"]
    ids = {sid:c for c,sid in old["candidates"].items() if sid not in old["blocked"]}
    labels = {s:ids[lock["jobs"][s]["source"]] for s in order}
    candidates, retrieved = evidence["scores"], evidence["retrieved"]
    require(set(candidates) == set(ids.values()) == set(retrieved) and len(ids)==162,
            "Candidate scope mismatch")
    require(set(labels.values()) <= set(candidates) and len(set(labels.values()))==48,
            "Cannot locate historical author")
    nominated = {c:{paper(t) for t in old["ratings"][c]["hits"]} for c in candidates}
    strong = {c:{paper(t) for t,k in old["ratings"][c]["hits"].items() if k==2} for c in candidates}
    multi = {c for c in candidates if len(strong[c])>=2}
    repeat = {c for c,ts in retrieved.items() if len(ts)>=2}
    groups = evidence["families"]
    taken = {groups[c] for c in labels.values()}
    require(groups.keys() == candidates.keys() and len(taken)==48, "Family audit changed")
    unseen = {c for c in candidates if groups[c] not in taken}
    unseen_multi = {groups[c] for c in unseen & multi}
    audit = dict(candidates=len(unseen), families=len(set(groups.values()) - taken),
                 multiple_candidates=len(unseen & multi), multiple_families=len(unseen_multi))
    tests = {}
    for name in SIGNALS:
        all_scores = {c:r[name] for c,r in candidates.items()}
        unused = {c:v for c,v in all_scores.items() if c not in labels.values()}
        tests[name] = dict(screen={str(n):fixed_screen(all_scores,multi,n) for n in (24,48)},
                           all_candidates=discrimination(all_scores,multi),
                           outside_48=discrimination(unused,multi & unused.keys()))
    by_source = {}
    measures = {}
    for policy, accept in [("majority",lambda v:sum(v)>=2), ("first_two",lambda v:all(v[:2])),
                           ("unanimous",all)]:
        reached = {s:set() for s in order}
        for vote in previous["confirmed"]:
            if accept(vote["votes"]):
                reached[rules[vote["rule"]]["source"]].add(vote["target"])
        rows = classify(order,states,reached)
        helpful = {labels[s] for s in order if reached[s]}
        pairs = {(s,paper(t)) for s in order for t in reached[s]}
        stated = {(s,t) for s,c in labels.items() for t in nominated[c]}
        high = {(s,t) for s,c in labels.items() for t in strong[c]}
        seen = {t for s in order for t in reached[s]}
        in_scope = {t for s in order for t in reached[s] if (s,paper(t)) in stated}
        reference = previous["runs"] if policy == "majority" else previous["strict"][policy]
        require(seen <= valid and len(seen) == reference["48"]["roots"], "Inconsistent target set")
        groups = {}
        for name, members in [("all", order),("1-12", order[:12]),("13-24",order[12:24]),
                              ("1-24",order[:24]),("25-48",order[24:])]:
            groups[name] = dict(total=totals(rows,members), by_strong_count={
                b:totals(rows,[s for s in members if band(strong[labels[s]])==b]) for b in BANDS})
        analysis = {name:discrimination({c:candidates[c][name] for c in labels.values()},helpful)
                    for name in SIGNALS}
        measures[policy] = dict(coverage=len(seen), matched_on_nominated=len(in_scope),
                               outside_only=sorted(seen-in_scope), pairs_observed=len(pairs),
                               pair_counts={name:dict(n=len(ps), observed=len(ps & pairs))
                                            for name,ps in (("strong",high),("partial",stated-high),
                                            ("other",{(s,t) for s in order for t in old["order"]}-stated))},
                               sources=groups, effectiveness_in_48=analysis)
        if policy=="majority":
            for s,c in labels.items():
                by_source[s] = dict(candidate=c, strong=sorted(strong[c]), partial=sorted(nominated[c]-strong[c]),
                                    observed=sorted({paper(t) for t in reached[s]}), **rows[s])
            require(seen==set(previous["runs"]["48"]["roots_reached"]), "Different root IDs")
    return dict(results=RESULT, features=sha(feature_file), costs=cost_diagnostic(), by_source=by_source,
                unreviewed_families=audit,
                multiple_strong=len(multi), multiple_bm25=len(repeat), shared=len(repeat & multi),
                tests=tests, decisions=measures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract","report","recount"])
    stage = parser.parse_args().stage
    if stage == "extract":
        save(ROOT/"signals.json",extract())
        return
    result = report()
    path = ROOT/"results.json"
    if stage == "report":
        save(path,result)
    require(read(path)==result, "Published diagnostics changed")
    print("Effective sources by strong matches",
          result["decisions"]["majority"]["sources"]["all"]["by_strong_count"])
    print("Top 24 diagnostic screening", {k:v["screen"]["24"] for k,v in result["tests"].items()})


if __name__ == "__main__":
    main()

"""Offline blind-review materialization and coverage of the frozen source selections."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

from rule_framework.verifier_english import case_text, review_text
from rule_framework.verified_resume import read, sha, digest
from scripts.select_sources33 import (BENCH, BUDGETS, FULL, PUBLIC, RELEASE, ROOT, SEEDS,
                                      SOURCE, WORK, require, save)

GOLD = ROOT / "local_judge33_20261216"
CASES = FULL / "libraries/cases.json"
INDEX = FULL / "analysis/review_comparison.json"
PACK = WORK / "blind"
REVIEW = RELEASE / "reviews"


def locked():
    pin = read(RELEASE/"lock.json")
    require(sha(RELEASE/"lock.json") == "942fc0d04314e6f2ecff8e2dce371539549c706bb007097ec7404920fa0aa9fa"
            and set(pin) == {"design.json", "mask.json", "selection.json"} and
            all(sha(RELEASE/name) == h for name, h in pin.items()), "Unsealed selection")
    plan = read(RELEASE/"selection.json")
    require(sha(RELEASE/"design.json") == plan["design"], "Unsealed design")
    return plan


def originals():
    selection = locked()
    receipt = read(FULL/"libraries/rag_source_acceptance.json")
    delivery = FULL/"construction/reference_delivery.json"
    require(receipt["passed"] and receipt["pending_overlaps"] == 0 and
            sha(CASES) == receipt["cases_sha256"] == "85e857f7619491f4a031ae327d200bcb8a0683c23e835a5795b3ebff9641674d"
            and sha(delivery) == receipt["delivery_sha256"] == "bb67f80a32dc156f77fca293257ac260548115c3c4963ee4f49dd8936b664d61"
            and sha(INDEX) == "95cf30ef0b468815d7720c89af57c58a11d178f8722b05bdd8afef820b375034",
            "Different full-reference first reviews")
    rows = read(SOURCE)
    require(digest(rows) == read(delivery)["inputs_sha256"], "Wrong source inputs")
    inputs = {row["id"]: row for row in rows}
    index = {r["id"]: r["full_reference"] for r in read(INDEX)["records"]}
    counts = Counter(e["status"] for e in index.values())
    counts["invalid_output"] = counts.pop("invalid", 0)
    require(len(inputs) == 1952 and set(index) == set(inputs) and counts == read(delivery)["counts"],
            "Unbound first-review outcomes")
    cases = {}
    for item in read(CASES):
        sid, = item["source_ids"]
        require(sid not in cases, "Duplicate case")
        cases[sid] = item
    require({s for s in index if index[s]["status"] == "error_found"} == set(cases), "Missing cases")
    status, audits = {}, {}
    for alias, sid in selection["blind"].items():
        state = index[sid]["status"]
        status[alias] = dict(status=state, review=index[sid]["normalized_sha256"])
        if state != "error_found":
            continue
        case = cases[sid]["text"]
        value = json.loads(review_text(case))
        require(value["status"] == state and value["key_errors"], "Missing first-review item")
        src = inputs[sid]
        require(case_text(src["question"], src["prediction"], value) == case, "Case not bound to original")
        for item in value["key_errors"]:
            require(src["prediction"][item["start"]:item["end"]] == item["evidence"],
                    "Unbound first-review quotation")
        status[alias]["audit_digest"] = digest(value)
        audits[alias] = value
    targets = read(GOLD/"labels.json")
    require(digest(targets) == read(GOLD/"gold.json")["labels"] ==
            "107d6427a79cb5e03d0f4989bf0a94eaea9df016b5c986ce89975eaf51444585"
            and sum(len(r["roots"]) for r in targets) == 127 and
            [r["id"] for r in targets] == read(BENCH/"registry.json")["cohorts"]["fixed33"],
            "Different active gold or paper order")
    exported = read(Path("experiments/local_judge33/annotations.json"))
    require(exported["gold"] == read(GOLD/"gold.json"), "Exported gold drift")
    for paper, public in zip(targets, exported["annotations"], strict=True):
        require(paper["id"] == public["id"], "Wrong gold label")
        for e, x in zip(paper["roots"], public["annotation"]["result"]["errors"], strict=True):
            start, end = x["evidence_span"]
            require(e["quote"] == paper["prediction"][start:end] and
                    all(e[k] == x[k] for k in e if k != "quote"), "Wrong target information")
    return selection, status, audits, targets


def target_code(i, error):
    return f"T{i:02}.{error['root_id']}"


def packets(data=None):
    selection, states, audits, papers = originals() if data is None else data
    save(RELEASE/"status.json", states)
    prompts = {}
    records = {}
    public = read(PUBLIC/"targets.json")
    for i, p in enumerate(papers, 1):
        pid = f"T{i:02}"
        require(p["question"] == public[pid] and not p["context"], pid)
        save(PACK/f"{pid}.json", {k: p[k] for k in ("question", "context", "prediction", "roots")})
        for e in p["roots"]:
            key = target_code(i, e)
            require(p["prediction"].count(e["quote"]) == 1, "Unbound quote")
            records[key] = [e["claim"], e["correct_relation"], e["quote"]]
    save(PACK/"claims.json", records)
    save(PACK/"full_audits.json", audits)
    src = {r["id"]: r for r in read(SOURCE)}
    for code, a in audits.items():
        identifier = selection["blind"][code]
        row = src[identifier]
        save(PACK/f"{code}.json", dict(question=row["question"], context=row["context"],
                                       original=row["prediction"], review=a))
    for panel in ("a", "b"):
        shuffled = sorted(audits, key=lambda h: digest(["blind", panel, h]))
        for j in range(3):
            job = panel + str(j)
            names = shuffled[j::3]
            values = {k: audits[k] for k in names}
            save(PACK/f"{job}.json", values)
            prompts[job] = dict(sources=sorted(names), audit_sha256=digest(values),
                                targets_sha256=digest(records))
    save(RELEASE/"batches.json", prompts)
    print(len(states), len(audits), len(records), sum(len(a["key_errors"]) for a in audits.values()))


def pure_misses(targets):
    detail = GOLD/"comparison/details.json"
    require(sha(detail) == "7bef9a8a9ad802a470866d8bc67e81d22137d75a41e86938b39014727cb4ccd3",
            "Different main adjudication")
    rows = read(detail)["judge1"]["details"]["plain"]
    misses = set()
    for i, (p, row) in enumerate(zip(targets, rows, strict=True), 1):
        gold = {e["root_id"] for e in p["roots"]}
        ids = {match["root_id"].removeprefix(p["id"] + "/") for match in row["matches"]}
        require(p["id"] == row["id"] and len(ids) == row["hits"] and ids <= gold, "Pure result mismatch")
        misses.update(f"T{i:02}.{k}" for k in gold - ids)
    require(len(misses) == 107, "Pure miss count mismatch")
    return misses


def evidence(key, triple, audits, claims):
    h, t = key
    require(t in claims and len(triple) == 3, f"Bad target {key}")
    source, quote, why = triple
    items = {e["id"]: e for e in audits[h]["key_errors"]}
    require(source in items and len(quote.strip()) >= 5 and why.strip() and
            any(quote in items[source][f] for f in ("message", "correction")), f"Unbound evidence {key}")


def panel(name, audits, claims, parts=(0, 1, 2)):
    seen, accepted, considered = set(), {}, set()
    batches = read(RELEASE/"batches.json")
    for j in parts:
        job = f"{name}{j}"
        assigned = batches[job]
        path = REVIEW/f"{job}.json"
        value = read(path)
        require(sorted(value) == assigned["sources"] and not seen.intersection(value) and
                assigned["audit_sha256"] == digest({k: audits[k] for k in value})
                and assigned["targets_sha256"] == digest(claims), f"Incomplete assignment {job}")
        seen.update(value)
        for h, r in value.items():
            require(set(r) == {"read", "note", "yes", "close"} and r["note"].strip() and
                    sorted(r["read"]) == sorted(e["id"] for e in audits[h]["key_errors"])
                    and isinstance(r["yes"], dict) and isinstance(r["close"], dict)
                    and not (set(r["yes"]) & set(r["close"])), f"Invalid record {job}/{h}")
            for t, triple in r["yes"].items():
                evidence((h, t), triple, audits, claims)
                accepted[h, t] = triple
            for t, why in r["close"].items():
                require(t in claims and why, f"Bad near miss {job}/{h}/{t}")
                considered.add((h, t))
    if len(parts) == 3:
        require(seen == set(audits), "Incomplete cross-review")
    return accepted, considered


def ballot(j):
    audits, claims = read(PACK/"full_audits.json"), read(PACK/"claims.json")
    a, close_a = panel("a", audits, claims)
    b, close_b = panel("b", audits, claims, parts=(j,))
    sources = set(read(PACK/f"b{j}.json"))
    cases = defaultdict(list)
    for h, t in sorted(set(a) | set(b) | close_a | close_b):
        if h in sources:
            cases[h].append(t)
    save(PACK/f"check{j}.json", dict(cases))
    print(j, len(cases), sum(map(len, cases.values())))
    return cases


def decisions():
    audits, claims = read(PACK/"full_audits.json"), read(PACK/"claims.json")
    a, close_a = panel("a", audits, claims)
    b, close_b = panel("b", audits, claims)
    # Ask the tie-breaker to read original evidence, without votes, explanations or group names.
    # All nominated positives and all near misses are mixed so the source of a question is hidden.
    pairs = set(a) | set(b) | close_a | close_b
    pairs_by_source = defaultdict(list)
    for h, t in sorted(pairs):
        pairs_by_source[h].append(t)
    require({h: v for j in range(3) for h, v in ballot(j).items()} == pairs_by_source, "Ballot mismatch")
    save(PACK/"check.json", dict(pairs_by_source))
    save(RELEASE/"readers.json", dict(files={p.stem: sha(p) for p in sorted(REVIEW.glob("[ab][012].json"))},
                                     check=digest(pairs_by_source)))
    print("nominations", len(a), len(b), "both", len(a.keys() & b.keys()), "adjudication pool", len(pairs))
    return a, b, pairs


def reconcile(a, b, pairs, audits, claims):
    # A positive needs two independent votes. A third vote alone cannot convert a double negative.
    ref = {}
    for j in range(3):
        result = read(REVIEW/f"check{j}.json")
        require({h: sorted(v) for h, v in result.items()} == read(PACK/f"check{j}.json"), "Wrong ballot")
        ref.update(result)
    require({(h, t) for h in ref for t in ref[h]} == pairs, "Incomplete adjudication")
    decisions = {}
    for h, t in sorted(pairs):
        answer = ref[h][t]
        if isinstance(answer, list):
            evidence((h, t), answer, audits, claims)
        else:
            require(isinstance(answer, str) and answer.strip(), f"Unreasoned decision {h}/{t}")
        votes = [v for v in (a.get((h,t)), b.get((h,t)), answer) if isinstance(v, list)]
        if len(votes) >= 2:
            decisions[h, t] = votes[-1]
    return decisions, ref


def paired(selection, positive, missed):
    """Overlap in input lists, proxy relations and confirmed outcomes are different quantities."""
    aliases = {s: code for code, s in selection["blind"].items()}
    grades = {s: selection["ratings"][c]["hits"] for c, s in selection["candidates"].items()}
    out = {}
    for n in BUDGETS:
        sets = {g: set(selection["arms"][g][:n]) for g in ("near", "joint")}
        near, joint = sets["near"], sets["joint"]
        selected = {g: {aliases[s] for s in ss} for g, ss in sets.items()}
        roots = {g: {t for h, t in positive if h in names} for g, names in selected.items()}
        diff = {g: sorted(roots[g] - roots[other]) for g, other in (("near", "joint"), ("joint", "near"))}
        proxy = {g: {k for s in ss for k, grade in grades[s].items() if grade == 2} for g, ss in sets.items()}
        out[str(n)] = dict(shared_sources=len(near & joint),
                           shared_families=len({selection["families"][s] for s in near} &
                                               {selection["families"][s] for s in joint}),
                           strong_stem_matches={g: len(v) for g, v in proxy.items()},
                           shared_roots=sorted(roots["near"] & roots["joint"]),
                           shared_papers=sorted({t[:3] for t in roots["near"]} & {t[:3] for t in roots["joint"]}),
                           unique=diff, unique_missed={g:sorted(missed.intersection(v)) for g,v in diff.items()})
    return out


def counts(aliases, links, missed):
    reached = {t for h in aliases for t in links.get(h, set())}
    papers = {t.split(".")[0] for t in reached}
    return dict(papers=len(papers), roots=len(reached), missed=len(reached & missed))


def summarize(selection, states, pairs, missed, detail=True):
    names = {s: k for k, s in selection["blind"].items()}
    links = defaultdict(set)
    for h, t in pairs:
        require(states[h]["status"] == "error_found", "Non-error source voted")
        links[h].add(t)
    runs, means = {}, {}
    for arm, members in selection["arms"].items():
        runs[arm] = {}
        prev = set()
        for n in BUDGETS:
            aliases = [names[s] for s in members[:n]]
            metric = counts(aliases, links, missed)
            if detail:
                roots = set().union(*(links[h] for h in aliases))
                unique = Counter(r for h in aliases for r in links[h])
                drops = {h: sum(unique[t] == 1 for t in links[h]) for h in aliases if links[h]}
                metric.update(audits=sum(states[h]["status"] == "error_found" for h in aliases),
                              useful_sources=len(drops), roots_added=sorted(roots-prev),
                              added_misses=sorted((roots-prev) & missed), lost_if_removed=drops,
                              papers_reached=sorted({t.split(".")[0] for t in roots}), roots_reached=sorted(roots))
                prev = roots
            runs[arm][str(n)] = metric
    for n in map(str, BUDGETS):
        random_stats = [runs[str(seed)][n] for seed in SEEDS]
        means[n] = {}
        for m in ["papers", "roots", "missed"] + (["audits", "useful_sources"] if detail else []):
            v = [r[m] for r in random_stats]
            means[n][m] = dict(mean=sum(v)/len(v), minimum=min(v), maximum=max(v))
    return dict(random=means, runs=runs)


def report():
    data = originals()
    packets(data)
    selection, states, audits, targets = data
    a, b, pairs = decisions()
    claims = read(PACK/"claims.json")
    positive, third = reconcile(a, b, pairs, audits, claims)
    missed = pure_misses(targets)
    metrics = summarize(selection, states, positive, missed)
    alt = {"a": a.keys(), "b": b.keys(), "intersection": a.keys() & b.keys(), "union": a.keys() | b.keys()}
    sensitivity = {label: summarize(selection, states, votes, missed, False) for label, votes in alt.items()}
    proven = []
    for (h, t), (source, quote, reason) in sorted(positive.items()):
        i = int(t[1:3])
        original = targets[i-1]["prediction"]
        evidence_quote = claims[t][2]
        start = original.index(evidence_quote)
        proven.append(dict(source=h, error=source, excerpt=quote, target=t, explanation=reason,
                           span=[start, start+len(evidence_quote)], student_quote_sha256=digest(evidence_quote),
                           missed=t in missed, votes=[(h, t) in a, (h, t) in b, isinstance(third[h][t], list)]))
    save(RELEASE/"evidence.json", proven)
    # Independent recount by a boolean incidence matrix: adding a source cannot lose any root.
    aliases = {s: k for k, s in selection["blind"].items()}
    for arm, sources in selection["arms"].items():
        for n in BUDGETS:
            available = {aliases[s] for s in sources[:n]}
            roots = {k for k in claims if any((h, k) in positive for h in available)}
            row = metrics["runs"][arm][str(n)]
            require(row["roots_reached"] == sorted(roots) and row["missed"] == len(roots & missed)
                    and row["papers"] == len({k[:3] for k in roots}), "Independent count failed")
    save(RELEASE/"coverage.json", dict(
        lock=sha(RELEASE/"lock.json"), readers=sha(RELEASE/"readers.json"), rules=sha(REVIEW/"README.md"),
        evidence=sha(RELEASE/"evidence.json"), tie_break=digest(third),
        panel=sha(RELEASE/"batches.json"), first_reviews=sha(RELEASE/"status.json"),
        sources=len(states), status=Counter(x["status"] for x in states.values()),
        source_errors=sum(len(v["key_errors"]) for v in audits.values()), all_roots=len(claims),
        pure_misses=sorted(missed), reviewed_pairs=len(audits)*len(claims),
        confirmations=len(positive), third_review=len(pairs), methods=metrics, sensitivity=sensitivity,
        paired=paired(selection, positive, missed)))
    for size in map(str, BUDGETS):
        print(size, {name: tuple(metrics["runs"][name][size][m] for m in ("audits","papers","roots","missed"))
                     for name in ("near","joint", *map(str,SEEDS))})


def recount():
    """Recount from repository evidence without the private stems or submissions."""
    selection = locked()
    final = read(RELEASE/"coverage.json")
    states = read(RELEASE/"status.json")
    checks = ((RELEASE/"lock.json", "lock"), (RELEASE/"readers.json", "readers"),
              (REVIEW/"README.md", "rules"), (RELEASE/"evidence.json", "evidence"),
              (RELEASE/"batches.json", "panel"),
              (RELEASE/"status.json", "first_reviews"))
    for path, label in checks:
        require(sha(path) == final[label], f"Changed {label}")
    files = read(RELEASE/"readers.json")["files"]
    assignments = read(RELEASE/"batches.json")
    require(len(files) == len(assignments) == 6, "Missing reader")
    votes = Counter()
    for job, pin in files.items():
        path = REVIEW/(job+".json")
        answers = read(path)
        require(sha(path) == pin and sorted(answers) == assignments[job]["sources"], "Bad review")
        votes.update((h,t) for h, entry in answers.items() for t in entry["yes"])
    third = {h: v for j in range(3) for h,v in read(REVIEW/f"check{j}.json").items()}
    require(digest(third) == final["tie_break"], "Different third read")
    votes.update((h, t) for h, entry in third.items()
                 for t, answer in entry.items() if isinstance(answer, list))
    pairs = {p for p, n in votes.items() if n >= 2}
    require(pairs == {(r["source"], r["target"]) for r in read(RELEASE/"evidence.json")}, "Vote mismatch")
    reproduced = summarize(selection, states, pairs, set(final["pure_misses"]))
    require(reproduced == final["methods"], "Count mismatch")
    for n in map(str, BUDGETS):
        print(n, "papers, roots, pure misses")
        keys = ("papers", "roots", "missed")
        print("random mean", *(reproduced["random"][n][k]["mean"] for k in keys))
        for method in ("near", "joint"):
            print(method, *(reproduced["runs"][method][n][k] for k in keys))


def diagnostics():
    """Post-hoc set operations only. No additional selection, votes or inference."""
    selection = locked()
    final = read(RELEASE/"coverage.json")
    records = read(RELEASE/"evidence.json")
    require(sha(RELEASE/"evidence.json") == final["evidence"], "Evidence mismatch")
    states, missed = read(RELEASE/"status.json"), set(final["pure_misses"])
    aliases = {s: k for k, s in selection["blind"].items()}
    links = defaultdict(set)
    unanimous = set()
    for row in records:
        links[row["source"]].add(row["target"])
        if all(row["votes"]):
            unanimous.add((row["source"], row["target"]))
    consensus = summarize(selection, states, unanimous, missed, False)
    unions, removal = {}, {}
    for n in BUDGETS:
        selected = {g: {aliases[s] for s in selection["arms"][g][:n]} for g in ("near", "joint")}
        merged = selected["near"] | selected["joint"]
        unions[str(n)] = dict(sources=len(merged), **counts(merged, links, missed))
        removal[str(n)] = {g: {h: counts(values - {h}, links, missed) for h in sorted(values) if links[h]}
                           for g, values in selected.items()}
    save(RELEASE/"diagnostics.json", dict(
        exploratory=True, coverage_sha256=sha(RELEASE/"coverage.json"), unanimous=consensus, union=unions,
        leave_one_source_out=removal, supporting_sources=len({r["source"] for r in records}),
        all_sources=counts(aliases.values(), links, missed)))
    print("post-hoc paired unions", unions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "resolve", "report", "recount", "diagnostics"])
    action = parser.parse_args().action
    if action == "pack":
        packets()
    elif action == "resolve":
        decisions()
    elif action == "recount":
        recount()
    elif action == "diagnostics":
        diagnostics()
    else:
        report()

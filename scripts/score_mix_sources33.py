"""Score the sealed equal-budget rankings using only archived source reviews."""
from rule_framework.verified_resume import read, sha
from scripts import audit_sources33 as audit
from scripts.mix_sources33 import BUDGETS, ORDER, OUT, build, check
from scripts.select_sources33 import RELEASE, save

LOCK = "b564f99bf66fb9b5bb0554d9d147fd12b07235e8c74ff7ed38bb95a5fdeb9db5"
PARENT = "ef72c3b6fad491f42e707219b72ca54da241c87c6aaf153436349fa9258dbb9a"
SIZES = tuple(map(str, BUDGETS))


def difference(row, reference, misses):
    x, y = set(row["roots_reached"]), set(reference["roots_reached"])
    return dict(gained=sorted(x-y), lost=sorted(y-x),
                missed_gained=sorted((x-y) & misses), missed_lost=sorted((y-x) & misses),
                papers_delta=row["papers"] - reference["papers"])


def margins(runs, method):
    return {n: runs[method][n]["roots"] - max(runs[g][n]["roots"] for g in ORDER)
            for n in SIZES}


def removal(runs, method, n):
    """Drop the same source wherever it occurs, with no replacement. Diagnostic only."""
    rows = {g: runs[g][n] for g in (*ORDER, method)}
    sources = set().union(*(r["lost_if_removed"] for r in rows.values()))
    result = {}
    for h in sorted(sources):
        counts = {g: r["roots"] - r["lost_if_removed"].get(h, 0) for g, r in rows.items()}
        result[h] = counts[method] - max(counts[g] for g in ORDER)
    return result


def score():
    check(sha(OUT/"frozen.json") == LOCK and read(OUT/"frozen.json") == build(),
          "Mixed rankings differ from the pre-scoring commit")
    check(sha(RELEASE/"coverage.json") == PARENT, "Wrong original audit release")
    audit.recount()  # Reconstruct the accepted pairs from all nine reader files.
    parent = audit.locked()
    new = read(OUT/"frozen.json")["arms"]
    check(not new.keys() & parent["arms"].keys(), "Baseline overwritten")
    plan = dict(parent, arms={**parent["arms"], **new})
    status = read(RELEASE/"status.json")
    old = read(RELEASE/"coverage.json")
    misses = set(old["pure_misses"])
    votes = {(r["source"], r["target"]): r["votes"] for r in read(RELEASE/"evidence.json")}
    check(len(votes) == old["confirmations"] and set(status) == set(parent["blind"]),
          "Incomplete previous review")
    together = audit.summarize(plan, status, votes, misses)
    runs = together["runs"]
    check(all(runs[k] == v for k, v in old["methods"]["runs"].items()) and
          together["random"] == old["methods"]["random"], "Original controls changed")
    deltas = {g: margins(runs, g) for g in new}
    contrasts = {g: {n: {base: difference(runs[g][n], runs[base][n], misses)
                          for base in ORDER} for n in SIZES} for g in new}
    # Keep post-hoc sensitivity separate. Neither variant changes the frozen rankings.
    strict = {}
    for name, limit in (("first_two", 2), ("unanimous", 3)):
        pairs = {key for key, flags in votes.items() if all(flags[:limit])}
        data = audit.summarize(plan, status, pairs, misses, detail=False)["runs"]
        strict[name] = {g: {n: data[g][n]["roots"] for n in SIZES} for g in (*ORDER, *new)}
    stress = {g: {n: removal(runs, g, n) for n in SIZES} for g in new}
    return dict(frozen=LOCK, parent_coverage=PARENT, evidence=old["evidence"],
                runs={g: runs[g] for g in new}, contrasts=contrasts, margin_vs_best=deltas,
                all_positive={g: min(m.values()) > 0 for g, m in deltas.items()},
                exploratory=dict(stricter_votes=strict, drop_one_margin=stress))


if __name__ == "__main__":
    report = score()
    save(OUT/"comparison.json", report)
    for name, rows in report["runs"].items():
        for size in SIZES:
            print(name, size, *(rows[size][k] for k in ("papers", "roots", "missed")),
                  "margin", report["margin_vs_best"][name][size])

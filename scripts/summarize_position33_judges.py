"""Audit saved position-study judgments without generating or modifying a score."""
from collections import Counter
import json
from pathlib import Path

from rule_framework.verified_resume import read, sha
from scripts import audit_auto_position33 as audit, audit_multi_position33 as multi


def targets(entry):
    verdict = entry["effective_decision"]
    return set(verdict["root_ids"]) if verdict["disposition"] == "same_root" else set()


def touches(span, roots):
    """Half-open character ranges in the original student text, never locator lines."""
    return any(max(span["start"], root["start_char"]) < min(span["end"], root["end_char"])
               for root in roots)


def saved_decisions():
    """Bind the six automatic arms to both reviews before one-to-one assignment."""
    out = audit.run.ROOT
    sig, rows, _, _, release, codex, _ = audit.packets(out)
    auto_report = read("experiments/auto_position33_results.json")
    scores = "scoring/decisions.json"
    audit.require(sig == auto_report["codex"] and sha(out/scores) == auto_report["sha256"][scores],
                  "Changed automatic judgments")
    machine = read(out/scores)
    paper = {k: b["id"] for b in release["bindings"] for k in b["keys"]}
    audit.require(paper.keys() == machine.keys() == codex.keys(), "Different decision sets")
    return rows, paper, codex, machine


def diagnosis_comparison(saved=None):
    if saved is None:
        saved = saved_decisions()
    rows, paper, codex, machine = saved
    index = {r["id"]: r for r in rows}
    counts, disjoint, extra = Counter(), Counter(), Counter()
    for key, sid in paper.items():
        a, b = targets(codex[key]), targets(machine[key])
        if a and a == b:
            counts["exact_positive"] += 1
            roots = [g for g in index[sid]["gt"] if g["error_id"] in {sid + "/" + t for t in a}]
            audit.require(len(roots) == len(a), "Unknown root")
            # A disjoint quote may be an alternative occurrence or a bad citation.
            for judge, entries in (("codex", codex), ("oss120b", machine)):
                if not touches(entries[key]["span"], roots):
                    disjoint[judge] += 1
        elif a and b:
            counts["different_positive_sets"] += 1
        elif b:
            counts["only_oss120b"] += 1
            extra[codex[key]["effective_decision"]["disposition"]] += 1
        elif a:
            counts["only_codex"] += 1
        else:
            counts["neither"] += 1
    return dict(unique=len(paper), before_assignment=counts, codex_on_only_oss120b=extra,
                disjoint_from_all_matched_quotes_among_exact_positive=disjoint,
                machine_status=Counter(v["location_status"] for v in machine.values()))


def calibration_panel(saved):
    """Keep the six automatic arms and corrected U/V only. Never count shared calls twice."""
    rows, paper, codex, machine = saved
    out = multi.study.RUN
    sig, inputs, _, releases, reviewed, _ = multi.packets(out)
    report = read("experiments/multi_position33_results.json")
    audit.require(rows == inputs["rows"] and sig == report["codex"], "Different papers or reviews")
    extra, old = {}, {}
    for batch, release in releases.items():
        name = batch + "/scoring/decisions.json"
        audit.require(sha(out.parent/name) == report["sha256"][name], "Changed multi-position judgments")
        values = read(out.parent/name)
        for binding in release["bindings"]:
            if binding["arm"] in ("U", "V"):
                for key in binding["keys"]:
                    extra[key] = binding["id"]
                    old[key] = values[key]
    combined = paper | extra
    audit.require(len(paper) == 199 and len(extra) == 98 and len(combined) == 297 and len(rows) == 33
                  and set(combined.values()) == {r["id"] for r in rows}, "Different calibration panel")
    return combined, codex | {k: reviewed[k] for k in extra}, machine | old


def outcome(reference, candidate):
    """A failed or undecided judgment cannot earn agreement on an empty reference set."""
    def usable(entry):
        return (entry["location_status"] in ("located", "no_passage")
                and entry["effective_decision"]["disposition"] != "unclear")

    audit.require(usable(reference), "Indeterminate reference")
    if not usable(candidate):
        return "unusable"
    a, b = targets(reference), targets(candidate)
    if a == b:
        return "exact_positive" if a else "exact_negative"
    if not a:
        return "extra_credit"
    if not b:
        return "missed_credit"
    return "different_positive_sets"


def alignment(paper, reference, candidate):
    audit.require(paper.keys() == reference.keys() == candidate.keys() and paper, "Unpaired decisions")
    outcomes = {k: outcome(reference[k], candidate[k]) for k in paper}
    counts = Counter(outcomes.values())
    exact = counts["exact_positive"] + counts["exact_negative"]
    positives = {k: targets(reference[k]) for k in paper if targets(reference[k])}
    return dict(papers=len(set(paper.values())), unique=len(paper), positive=len(positives),
                positive_roots=len({(paper[k], rid) for k, ids in positives.items() for rid in ids}),
                multiple_roots=sum(len(ids) > 1 for ids in positives.values()),
                exact=exact, exact_rate=exact/len(paper), outcomes=counts,
                extra_credit_by_reference=Counter(reference[k]["effective_decision"]["disposition"]
                                                  for k, v in outcomes.items() if v == "extra_credit"))


def position_comparison():
    path = Path("experiments/multi_position33_results.json")
    audit.require(sha(path) == sha(Path("results/multi_position33_20261215/codex/results.json")),
                  "Different publication")
    rows = read(path)["rows"]
    result = {}
    for arm in ("U", "V"):
        a, b = ({(r["id"], k) for r in rows for k in r[j][arm]["hits"]} for j in ("codex", "machine"))
        result[arm] = dict(common=len(a & b), only_codex=len(a - b), only_oss120b=len(b - a))
    return result


if __name__ == "__main__":
    saved = saved_decisions()
    print(json.dumps(dict(multi_after_assignment=position_comparison(),
                          automatic_diagnoses=diagnosis_comparison(saved),
                          alignment_before_assignment=alignment(*calibration_panel(saved))), indent=2))

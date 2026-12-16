"""Post hoc audit of the three semantic labels, independent of quote/index acceptance.

No generation, repair, filling missing votes, or mutation of the primary experiment.
"""
import argparse
from collections import Counter

from rule_framework.verified_resume import digest, read, sha
from scripts import run_context33 as trial

run, require, write = trial.run, trial.require, trial.write
SUBDIR = "three_axes"
FREEZE = "846d124e6d5c333d30f40507c5a0c68fcc42dc617037c4ee6a38c8840154c759"


def extract(response):
    if response.get("error"):
        return dict(error="incomplete")
    try:
        body = run.transport.base.r.parse_json(response["content"])
        labels = {k: body[k] for k in trial.policy.LABELS}
        if any(v not in trial.policy.LABELS[k] for k, v in labels.items()):
            return dict(error="unknown_label")
    except (KeyError, ValueError, TypeError, AttributeError):
        return dict(error="unreadable")
    if "unclear" in labels.values():
        choice = "unclear"
    elif labels == dict(target="same", coverage="present", soundness="consistent"):
        choice = "credit"
    else:
        choice = "reject"
    return dict(labels, decision=choice)


def read_originals(out, data, strict):
    items, evidence = {}, {}
    for job in data[-2]:
        h = job[4]
        folder = out/"judgments"/h
        # Read-only even in case of a partial run.
        require((folder/"result.json").exists() and (folder/"endpoint.json").exists(), "Missing first judgment")
        require(run.request(out, job, data[-1]) == strict[h], "Inconsistent frozen decision")
        response = read(folder/"response.json")
        items[h] = extract(response)
        evidence[h] = sha(folder/"response.json")
        if "decision" in strict[h]:
            require(all(strict[h][k] == v for k, v in items[h].items()), "Original valid labels changed")
    return items, digest(evidence)


def analyze(out, data, items, strict, raw_hash):
    rows, panel, first, links, jobs, _ = data
    parent, path = out.parent/run.NAME, out/SUBDIR
    require(set(items) == set(strict) == {t[4] for t in jobs}, "Different sample")
    # Resolve and persist the two conditions before opening the reference labels.
    tests = {v: trial.policy.resolve(rows, panel, first, m, items) for v, m in links.items()}
    for v, decisions in tests.items():
        write(path/(v+".json"), decisions)
    tests["prior"] = read(parent/"attribution/main.json")
    control = read(parent/"control.json")
    require(digest(control) == trial.prior.scoring.CONTROL and digest(tests["prior"]) == trial.HISTORY,
            "Changed references or baseline")
    score = trial.scoring.score(rows, panel, read(parent/"freeze.json"), control, tests)
    tables = {}
    for v, mapping in links.items():
        reasons, labels, extra = Counter(), Counter(), Counter()
        for refs in mapping.values():
            for h in refs.values():
                stage = strict[h]
                labels[items[h].get("decision", "invalid")] += 1
                if "decision" not in stage:
                    reasons[stage["reason"]] += 1
                    extra[items[h].get("decision", "invalid")] += 1
        tables[v] = dict(first_validation_failures=dict(reasons), three_axis_labels=dict(labels),
                         labels_on_invalid_first_responses=dict(extra))
    score["diagnostic_validation"] = score.pop("release")
    for ref in score["comparisons"].values():
        ref["passes_as_diagnostic_only"] = ref.pop("passes")
    return dict(score, diagnostic_only=True, eligible_for_formal_release=False, additional_model_calls=0,
                primary_freeze=FREEZE, primary_summary=sha(out/"summary.json"), input_responses=raw_hash,
                audit_code=sha(__file__), axes=digest(items), counts=tables)


def verify(out):
    require(sha(out/"freeze.json") == FREEZE, "Unknown primary experiment")
    data = trial.study(out)
    strict = read(out/"values.json")
    original = read(out/"summary.json")
    require(original["freeze"] == FREEZE and original["values"] == digest(strict), "Primary result changed")
    return data, strict


def perform(out, attempt, signature):
    data, strict = verify(out)
    items, raw_hash = read_originals(out, data, strict)
    dest = out/SUBDIR
    write(dest/"fields.json", items)
    write(dest/"summary.json", analyze(out, data, items, strict, raw_hash))
    write(attempt/"replay.json", dict(signature=signature, result=sha(dest/"summary.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "confirm", "replay"))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "replay":
        out = trial.ROOT
        data, strict = verify(out)
        stored = read(out/SUBDIR/"summary.json")
        result = analyze(out, data, read(out/SUBDIR/"fields.json"), strict, stored["input_responses"])
        require(stored == result, "Diagnostic replay mismatch")
        print(sha(out/SUBDIR/"summary.json"))
        return
    location, _, check = run.model.host()
    out = location.parent/trial.NAME
    signature = digest([FREEZE, sha(__file__), sha(out/"summary.json")])
    run.runner.detached(out/SUBDIR, args.attempt, signature, lambda f: perform(out, f, signature),
                        args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()

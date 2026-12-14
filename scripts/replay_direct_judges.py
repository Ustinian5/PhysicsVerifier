"""Compare two readings of identical STEP_DIRECT publications. No model calls."""
import argparse
from pathlib import Path

from rule_framework import step_match, step_match_lines as lines
from scripts import audit_expert_direct33 as audit
from scripts import expert_direct33 as study
from scripts.run_step_match_judge import benchmark
from scripts.step_judge_release import PURE_FIRST_PASS

read, sha, digest, require = study.read, study.sha, study.digest, study.require
NAME = "pure_judge_review_20261214"
EXTRA = "52d03b46b74491a8f487cf2102ba2c062cb8f25d5d21a381a451d27e3b697e33"


def bundle(results):
    """Bind all old publications to the original judge inputs, including zero reports."""
    old = study.BENCH / "step_pure"
    full = study.BENCH / "step_judge_lines"
    nine = study.BENCH / study.fixed.NAME
    recent = results / study.NAME
    current, _ = study.verify(recent)
    original, _ = benchmark(study.ROOT / "aligned_old99/evaluation")
    extras = study.BENCH / "skill_transfer_study_20261205/fresh-operations/bundle.json"
    require(sha(extras) == study.fixed.BUNDLE and sha(old / "plan.json") == study.fixed.PLAN
            and sha(full / "protocol.json") == sha(nine / "blind_judge/protocol.json")
            == sha(recent / "blind_judge/protocol.json") == study.fixed.JUDGE, "Changed source protocol")
    rows = {r["id"]: r for r in original + [p["row"] for p in read(extras)["papers"]]}
    require(len(rows) == 108 and all(rows[r["id"]] == r for r in current["rows"]), "Different papers")
    samples = {read(f)["id"]: f for root in (old, nine)
               for f in (root / "formal/pure/samples").glob("*/*/result.json")}
    evidence, receipts = [], []
    for root, expected in [(full / "pure", PURE_FIRST_PASS), (nine / "scoring", EXTRA)]:
        first = read(root / "first_pass.json")
        details = read(root / "details.json")
        decisions = read(root / "decisions.json")
        require(sha(root / "first_pass.json") == expected and digest(details) == first["details_sha256"]
                and sha(root / "publication.json") == first["publication_sha256"], "Changed baseline")
        for b, ref in zip(read(root / "publication.json")["bindings"], details["pure"], strict=True):
            sid = b["id"]
            path = samples[sid]
            raw = read(path)
            require(sid == ref["id"] and sha(path) == b["result_sha256"], "Changed publication")
            evidence.append(dict(row=rows[sid], result=dict(diagnostics=raw["diagnostics"],
                                 status=raw["status"], failed=raw["status"] != "completed"),
                                 keys=b["keys"], original=ref, decisions=[decisions[k] for k in b["keys"]]))
    for r in current["rows"]:
        sid = r["id"]
        before, after = samples[sid], recent / "checks/pure" / sid
        raw = read(before)
        original_request = before.parent / "turn_01/request.json"
        effective = read(after / "result.json")["effective_input"]
        previous = before.parents[5] / "effective_inputs" / (effective["sha256"] + ".json")
        require(sha(original_request) == sha(after / "request.json") and read(previous) == effective,
                "Changed first check request or token sequence")
        initial = before.with_name("first_diagnosis.json")
        if not initial.exists():
            require(raw["status"] == "failed" and not raw["diagnostics"], "Missing initial check")
            changes = 0
        else:
            require(sha(initial) == raw["first_diagnosis_sha256"], "Changed first diagnosis")
            pairs = list(zip(read(initial)["diagnostics"], raw["diagnostics"], strict=True))
            require(all(a["message"] == b["message"] for a, b in pairs), "Diagnosis rewritten")
            changes = sum(a["evidence"]["quote"] != b["evidence"]["quote"] for a, b in pairs)
        receipts.append(dict(id=sid, request=sha(original_request), tokens=effective["sha256"],
                             old_quote_changes=changes))
    return dict(evidence=evidence, receipts=receipts)


def compare(left, right):
    """Use one diagnosis at most once and pair the same paper across readings."""
    def hits(batch):
        return {m["root_id"] for r in batch for m in r["matches"]}

    a, b = hits(left), hits(right)
    published = [[dict(r, locatable=r["published"]) for r in batch] for batch in (left, right)]
    return dict(common=len(a & b), left_only=sorted(a - b), right_only=sorted(b - a),
                paired_all_published=study.paired_f1(*published))


def score(source, parts, recent):
    old, reviewed = {}, {}
    bindings = source["evidence"]
    keys = {k for item in bindings for k in item["keys"]}
    require(len(keys) == sum(len(i["keys"]) for i in bindings) == 77, "Missing or duplicate judgment")
    decisions = audit.combine(parts, keys)
    for item in bindings:
        row, result = item["row"], item["result"]
        sid = row["id"]
        checks = []
        for k, d in zip(item["keys"], result["diagnostics"], strict=True):
            require(digest([sid, lines.messages(row, d)]) == k, "Not the original judge input")
            v = lines.validate(row, decisions[k])
            require(v["location_status"] in ("located", "no_passage"), "Invalid supporting passage")
            checks.append(v)
        for group, records in ((old, item["decisions"]), (reviewed, checks)):
            group[sid] = lines.original.score_row(row, result, [d["effective_decision"] for d in records],
                                                  [d["span"] for d in records])
        require(old[sid] == item["original"], "Original score did not replay")
    require(len(old) == 108 and sha(recent / "readout.json") == audit.PRIMARY, "Wrong cohorts")
    ids = [row["id"] for row in source["receipts"]]
    full, extra = list(old)[:99], list(old)[99:]
    require(len(ids) == len(set(ids)) == 33 and ids[:9] == extra and set(ids[9:]) <= set(full),
            "Unexpected overlap")
    current = read(recent / "scoring/details.json")
    supplemental = read(recent / audit.FOLDER / "details.json")
    for group, report in [(current, read(recent / "readout.json")),
                          (supplemental, read(recent / audit.FOLDER / "readout.json"))]:
        require(study.score_panel(group, range(33)) == report["panels"]["all"], "Changed new readout")
    panels = {k: ([old[s] for s in cases], [reviewed[s] for s in cases])
              for k, cases in dict(old99=full, old33=ids, overlap24=ids[9:], extra9=extra).items()}
    for arm in study.ARMS:
        panels[arm] = (current[arm], supplemental[arm])
    return dict(source=digest(source), review=digest(decisions),
                scores={k: {name: step_match.summarize(batch) for name, batch in zip(("oss120b", "codex"), p)}
                        for k, p in panels.items()},
                by_judge={k: compare(*p) for k, p in panels.items()},
                by_run={k: compare(panels["old33"][i], panels["pure"][i])
                        for i, k in enumerate(("oss120b", "codex"))},
                historical_details=reviewed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "confirm", "replay"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    node = study.runner.node
    local = args.action in ("prepare", "replay")
    results = Path("results") if local else node.RUNS
    root = results / NAME
    if args.action == "prepare":
        study.write(root / "source.json", bundle(results))
        return
    source = read(root / "source.json")
    parts = [read(root / str(i) / "decisions.json") for i in range(1, 7)]
    if local:
        require(bundle(results) == source and score(source, parts, results / study.NAME)
                == read(root / "readout.json"), "Offline replay differs")
        return
    signature = digest([source, parts, sha(Path(__file__))])

    def action(folder):
        study.write(root / "readout.json", score(source, parts, results / study.NAME))
        study.write(folder / "receipt.json", dict(signature=signature, result=sha(root / "readout.json")))

    study.runner.detached(root, args.attempt, signature, action, args.action == "confirm",
                          check_host=node.check_host)


if __name__ == "__main__":
    main()

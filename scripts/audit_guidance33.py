"""Blind Codex packet export and detached CPU scoring, reusing old identical judgments."""
import argparse
import json
from pathlib import Path

from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import digest, read, sha
from scripts import audit_expert_direct33 as prior, prepare_guidance33 as prep, run_guidance33 as run

require, write = run.require, run.write
N = 3
FREEZE = "1cdd860cbb7c272938c1ab3a32343eaff48f9645dac50300224ce6bb2974a8ed"


def corpus(out):
    require(sha(out/"freeze.json") == FREEZE, "Unregistered launch")
    inputs, _, stamp = run.verify(out)
    original = inputs["original"]
    papers = {row["id"]: row for row in original["data"]["rows"]}
    pub = read(out/"published_checks.json")
    release = read(out/"scoring/publication.json")
    require(release["source"]["checks_sha256"] == sha(out/"published_checks.json")
            and release["source"]["freeze_sha256"] == FREEZE
            and release["protocol_sha256"] == run.direct.JUDGE, "Different frozen publication")
    records = {(v["id"], v["arm"]): v for v in pub}
    expected = [(sid, a) for sid in papers for a in run.ARMS]
    require(list(records) == expected == [(b["id"], b["arm"]) for b in release["bindings"]]
            and len(pub) == len(expected), "Unpaired publications")
    for old in original["publication"]:
        sid, arm = old["id"], {"pure": "P", "treeexpert": "R"}[old["arm"]]
        require(records[sid, arm] == dict(old, arm=arm), "Original publication changed")
    for assigned in stamp["assignments"]:
        sid = assigned["id"]
        for arm in "LG":
            record = records[sid, arm]
            if not assigned["selected"]:
                require(record == dict(records[sid, "R"], arm=arm), "Inconsistent fallback")
            else:
                path = out/"checks"/arm/sid/"result.json"
                value = read(path)
                require(sha(path) == record["sha256"] and value["input_sha256"] == assigned["inputs"][arm]
                        and (value["value"] or []) == record["diagnostics"]
                        and value["status"] == record["status"]
                        and record["failed"] == (value["status"] == "content_failure"),
                        "Unbound checker output")
    jobs = {}
    for b in release["bindings"]:
        sid = b["id"]
        record = records[sid, b["arm"]]
        require(record["sha256"] == b["result_sha256"], "Checker receipt changed")
        for key, diag in zip(b["keys"], record["diagnostics"], strict=True):
            msg = lines.messages(papers[sid], diag)
            require(key == digest([sid, msg]), "Wrong judgment input")
            jobs[key] = (sid, msg)
    require(set(original["old_codex"]) <= set(jobs) and len({k[:10] for k in jobs}) == len(jobs),
            "Unbound references or ambiguous key")
    return original, records, release, jobs


def packets(original, jobs):
    """Group the identical public part once per paper. Exclude arm labels and prior scores."""
    groups = {}
    for k in sorted(jobs, key=lambda item: digest(["blind33", item])):
        if k in original["old_codex"]:
            continue
        sid, msg = jobs[k]
        require(msg[0]["content"] == lines.INSTRUCTION, "Wrong instructions")
        row = json.loads(msg[1]["content"])
        diagnosis = row.pop("published_diagnosis")
        group = groups.setdefault(sid, dict(paper=row, diagnoses={}))
        require(group["paper"] == row, "Mixed public contexts")
        group["diagnoses"][k[:10]] = diagnosis
    parts = [dict(rubric=lines.INSTRUCTION, papers=[]) for _ in range(N)]
    sizes = [0] * N
    for group in sorted(groups.values(), key=lambda p: -len(p["diagnoses"])):
        i = sizes.index(min(sizes))
        parts[i]["papers"].append(group)
        sizes[i] += len(group["diagnoses"])
    return parts


def export(out):
    original, _, _, jobs = corpus(out)
    for i, packet in enumerate(packets(original, jobs), 1):
        path = out/"codex"/str(i)/"packet.json"
        write(path, packet)
        print(i, len(packet["papers"]), sum(len(g["diagnoses"]) for g in packet["papers"]), sha(path))


def collect(out, check_only=False):
    original, records, release, jobs = corpus(out)
    parts, receipts = [], []
    for i, packet in enumerate(packets(original, jobs), 1):
        folder = out/"codex"/str(i)
        require(read(folder/"packet.json") == packet, "Different packet")
        part = json.loads((folder/"decisions.json").read_text(encoding="utf-8"), object_pairs_hook=prep.unique)
        require(set(part) == {k for group in packet["papers"] for k in group["diagnoses"]},
                "Missing or swapped judgments")
        parts.append(part)
        receipts.append(dict(packet=sha(folder/"packet.json"), decisions=sha(folder/"decisions.json")))
    keys = set(jobs) - original["old_codex"].keys()
    decisions = {**original["old_codex"], **prior.combine(parts, keys)}
    by_id = {r["id"]: r for r in original["data"]["rows"]}
    all_values = {}
    for k, decision in decisions.items():
        item = lines.validate(by_id[jobs[k][0]], decision)
        require(item["location_status"] in ("located", "no_passage"), "Invalid evidence for " + k[:10])
        all_values[k] = item
    signature = digest([sha(Path(__file__)), FREEZE, release, receipts])
    if check_only:
        return signature
    details, counts = run.score(original, records, release, all_values)
    panels = run.study.comparisons(details, original["data"]["direct"])
    return details, dict(primary="Codex", human_gold=False, metric="all_published", freeze=FREEZE,
                         publication=sha(out/"scoring/publication.json"), decisions=digest(decisions),
                         new=len(keys), reused=len(original["old_codex"]), sources=receipts, counts=counts,
                         panels=panels, details=digest(details))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "validate", "run", "confirm"))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action in ("export", "validate"):
        out = Path("results")/prep.NAME
        if args.action == "export":
            return export(out)
        print(collect(out, check_only=True))
        return
    out, _, check = run.host()
    folder = out/"codex"
    signature = collect(out, check_only=True)

    def score(attempt):
        details, report = collect(out)
        require(collect(out, check_only=True) == signature, "Inputs changed during scoring")
        write(folder/"details.json", details)
        write(folder/"readout.json", report)
        write(attempt/"receipt.json", dict(configuration=signature, result=sha(folder/"readout.json"),
                                           details=sha(folder/"details.json")))

    run.runner.detached(folder, args.attempt, signature, score, args.action == "confirm", check_host=check)


if __name__ == "__main__":
    main()

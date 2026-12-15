"""Build or verify the Combined Language reference layer. Never labels or scores a submission."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

from rule_framework import bench_reference as ref
from rule_framework.verified_resume import atomic, digest, read, sha, stamp
from scripts.combined_language_io import iter_rollout_batches

require = ref.require
DATA = Path("data/combined_language_only.json")
ROOT = Path("results/qwen30b_step_verifier")
OUT = Path("results") / ref.VERSION
RECEIPT = Path("experiments") / (ref.VERSION + ".json")
SCREEN = ROOT / "corrected/source_screen"
STEP = ROOT / "aligned_old99/evaluation/inputs.json"
FINAL = ROOT / "aligned_old99/final_revision_balanced/inputs.json"
FINAL_PLAN = ROOT / "english_blind_verifier/formal/final_structured/plan.json"
FIXED = Path("results/auto_position33_20261215/labels.json")
STEP_REFS = ROOT / "step_exam_reference/source_answers.json"
FINAL_REFS = ROOT / "final_exam_reference/source_answers.json"
FAMILIES = SCREEN / "family_components.json"
SPLIT = SCREEN / "split.json"
HIPHO = ROOT / "hipho_overlap_audit.json"
PARENTS = {
    DATA: "c1c2401fb8dd8a730dd3777f5d7103bcd4c1a2750f42b5b58911ec2b49da7b24",
    STEP: "ebbbe347e2afe84fa9a8ae148fb1796979461e08363daf8eb5841f7e2926a327",
    FINAL: "aba1a7141354af824793646f16e968b680d9ab97909c47ce71e3fb8c1185d901",
    FINAL_PLAN: "3b4b9d585f91f7c7c6563d2cffc954b9538bad6b27dffdabd92cec5290866863",
    FIXED: "02e0dcec97d317e11a70d52cebf76c8897651471a13fa962a31a354b391c0f5a",
    STEP_REFS: "29222b9f6a2ced51616d069bde2242b02fc61b8a913d92df17a68c0477455363",
    FINAL_REFS: "af20cbb402c2ac4311b4ebc669403a5d3ffa53a669079e9c601c43e35b96fa01",
    SPLIT: "899d29698618bf87f228673a6bcd2444007f7ed49fbb5deb09ecd21f748f9f58",
    FAMILIES: "57d4296ea30bcfef3d37e4ca176e50a7d1b69fd1b7876298efb43890fe04feff",
    HIPHO: "7da3aef051672584a464a52a0edebb6be08da2f7e808bcdfc4e58da6f9c6bf2d",
}


def roster():
    """Use the evaluation release's own coordinates, never a first match by stem or label."""
    step, final = read(STEP_REFS), read(FINAL_REFS)
    require(step["dataset_sha256"] == final["dataset_sha256"] == PARENTS[DATA], "Source version mismatch")
    plan = read(FINAL_PLAN)["configuration"]
    omitted = {"step": ["cl_191_114424"], "final": plan["held_ids"]}
    papers, requests = {}, {}
    for group, file in (("step", STEP), ("final", FINAL)):
        registered = read(file)
        held = set(omitted[group])
        require(held <= {r["id"] for r in registered}, "Unknown held paper")
        for row in registered:
            sid = row["id"]
            if sid in held:
                continue
            require(sid not in papers and row == ref.public(row), "Duplicate or non-public input")
            if group == "step":
                record = step["answers"][sid]
                loc = dict(rollout_id=record["rollout"], sample_index=record["index"],
                           sample_position=record["position"])
                requests[sid] = (loc, record["source_id"], record["label"])
            else:
                record = final["rows"][sid]
                requests[sid] = (record["original_location"], sid, record["answer"])
            require(record["input_sha256"] == digest(row), "30B submission changed: " + sid)
            papers[sid] = row
    ids = list(papers)
    require(set(ids[:99]) == step["answers"].keys() and ids[99:] == plan["eligible_ids"]
            and set(ids[99:]) == final["rows"].keys() and len(ids) == 566, "Frozen population changed")
    fixed = read(FIXED)
    require(all(ref.public(r) == papers[r["id"]] for r in fixed), "Different 33-paper submission")
    dev = [r["id"] for r in fixed]
    require(len(set(dev)) == len(dev) == 33 and set(dev[:9]) <= set(ids[99:])
            and set(dev[9:]) <= set(ids[:99]), "Unexpected overlap between cohorts")
    cohorts = dict(step99=ids[:99], fixed33=dev, step108=ids[:99]+dev[:9], final467=ids[99:])
    return papers, requests, cohorts, omitted


def check_split(requests, cohorts):
    split, hipho = read(SPLIT), read(HIPHO)
    build = {r["id"] for r in split["build"]}
    reserve = {r["id"] for r in split["reserve"]}
    selected = {sid: source_id for sid, (_, source_id, _) in requests.items()}
    require(len(set(selected.values())) == len(selected) and not build.intersection(selected.values())
            and set(cohorts["final467"]) <= reserve, "Unexpected source reuse or construction overlap")
    require(hipho["benchmark_rows"] == 128 and all(
        hipho["cohorts"][group]["reviewed_confirmed_duplicate_sources"] == 0
        for group in ("current_step_bench_100", "current_reserve_702")), "Recheck HiPhO exclusion")
    families = {sid: c["id"] for c in read(FAMILIES)["components"] for sid in c["members"]}
    # The old 99 were already held out before the later reserve components were constructed.
    require(set(cohorts["final467"]) <= families.keys()
            and {families[k] for k in build}.isdisjoint(families[k] for k in cohorts["final467"]),
            "Family overlap with construction")
    require(all(selected[k] not in families for k in cohorts["step99"]), "Unexpected step family")
    return {sid: families.get(key, key) for sid, key in selected.items()}


def collect(batches, papers, requests):
    pending, found = defaultdict(dict), {}
    for sid, (loc, source_id, label) in requests.items():
        batch, pos = loc["rollout_id"], loc["sample_position"]
        require(type(pos) is int and pos >= 0 and pos not in pending[batch], "Invalid or repeated location")
        pending[batch][pos] = (sid, source_id, loc, label)
    for batch in batches:
        for pos, (sid, source_id, loc, label) in pending.pop(batch["rollout_id"], {}).items():
            require(pos < len(batch["samples"]), "Missing source position")
            found[sid] = ref.bind(papers[sid], loc, source_id, label, batch["samples"][pos])
        if not pending:
            break
    require(not pending and found.keys() == papers.keys(), "Incomplete source coverage")
    return found


def summary(ids, references):
    items = [references[sid] for sid in ids]
    points = [len(v["source"]["marking"]) for v in items]
    return dict(papers=len(ids), marking_entries=sum(points), single_entry=points.count(1),
                with_units=sum(any(t.strip() for t in v["source"].get("unit", [])) for v in items),
                **{k: sum(bool(v["flags"][k]) for v in items) for k in items[0]["flags"]})


def material():
    before = stamp(DATA)
    for path, expected in PARENTS.items():
        require(sha(path) == expected, "Frozen input changed: " + str(path))
    papers, requests, cohorts, omitted = roster()
    families = check_split(requests, cohorts)
    sources = collect(iter_rollout_batches(DATA), papers, requests)
    require(stamp(DATA) == before, "Source changed while reading")
    for sid, row in papers.items():
        ref.verified_source(row, sources[sid])
    files = {"public.json": papers, "references_private.json": sources,
             "registry.json": dict(cohorts=cohorts, held=omitted, families=families)}
    stats = {k: summary(ids, sources) for k, ids in dict(cohorts, unique=list(papers)).items()}
    report = dict(version=ref.VERSION, status="source_bound_only", human_gold=False,
                  inputs={str(p): h for p, h in PARENTS.items()}, coverage=stats,
                  content_sha256={name: digest(data) for name, data in files.items()})
    return files, report


def verify_files(folder, receipt):
    require(receipt["version"] == ref.VERSION and read(folder/"manifest.json") == receipt,
            "Different reference version")
    for name, expected in receipt["content_sha256"].items():
        require(digest(read(folder/name)) == expected, "Changed file: " + name)


def build(folder, files, report):
    """Publish the complete directory once. An existing copy must already agree."""
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as directory:
            stage = Path(directory)
            for name, data in files.items():
                atomic(stage/name, data)
            atomic(stage/"manifest.json", report)
            verify_files(stage, report)
            stage.rename(folder)
    verify_files(folder, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    args = parser.parse_args()
    files, report = material()
    require(report == read(RECEIPT), "Different source version or exported contents")
    if args.action == "build":
        build(OUT, files, report)
    else:
        verify_files(OUT, report)
    print(json.dumps(report["coverage"], indent=2))


if __name__ == "__main__":
    main()

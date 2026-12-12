"""Finish the production flat-skill library from the original full-reference checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event

from rule_framework.current_120b_tree import current_catalog
from scripts import reference_review_pool as pool
from scripts import run_reference_rag_priority as pilot
from scripts import timed_retrieval_runtime as runtime

vr, require, materials = pilot.vr, pilot.require, pilot.workflow.materials
SOURCE = pilot.WORK / "libraries"
OUT = pilot.BASE / "aligned_libraries_1212"
PLAN = "0a2fca0baadce1b2cd79412c6328340023c377557af3fc6d5fb61e727dfdfe5e"


def verify(out, case, cfg, tokenizer):
    saved = materials.skill_outcome(out, cfg, case)
    evidence = saved["evidence"]
    raw = vr.read(out / evidence["file"])
    decoded = vr.read(out / "decoded/skills" / (vr.digest(case["id"]) + ".json"))
    body = raw["request"]
    require(raw["status"] == "received" and body["model"] == raw["response"]["model"] == cfg["transport"]["model"]
            and body["messages"] == materials.skills.skill_messages(case, english=True)
            and body["max_tokens"] == cfg["transport"]["max_tokens"] and body["reasoning_effort"] == "medium"
            and decoded["evidence"] == evidence and decoded["value"] == saved["value"]
            and decoded["effective_input"] == materials.validate_effective_input(
                raw["response"], tokenizer, cfg["transport"]["fixed_date"]), case["id"])
    return saved


def complete(folder, gpu):
    from transformers import AutoTokenizer

    catalog = current_catalog()
    release = vr.read(catalog.parents[1] / "latest_120b_tree.json")
    plan = vr.read(SOURCE / "plan.json")
    cfg = plan["configuration"]
    cases = vr.read(SOURCE / "cases.json")
    receipt = vr.read(SOURCE / "rag_source_acceptance.json")
    require(vr.sha(SOURCE / "plan.json") == PLAN == receipt["library_plan_sha256"]
            and vr.digest(cfg) == plan["configuration_sha256"] == release["configuration_sha256"]
            and cfg["reference_profile"] == release["reference_profile"] and receipt["passed"]
            and vr.sha(SOURCE / "cases.json") == cfg["frozen_files"]["cases.json"] == receipt["cases_sha256"]
            and receipt["delivery_sha256"] == release["source_delivery_sha256"]
            and len(cases) == receipt["cases"] == len({c["id"] for c in cases}) == 989, "Different author release")
    tokenizer = AutoTokenizer.from_pretrained(pilot.workflow.node.host.HOT / "models/gpt-oss-120b", local_files_only=True)
    source_ids = {p.stem for p in (SOURCE / "skill_outcomes").glob("*.json")}
    require(source_ids <= {c["id"] for c in cases}, "Unknown archived case")
    outputs, pending = {}, []
    for case in cases:
        sid = case["id"]
        if sid in source_ids:
            outputs[sid] = verify(SOURCE, case, cfg, tokenizer)
        elif (OUT / "skill_outcomes" / (sid + ".json")).exists():
            outputs[sid] = verify(OUT, case, cfg, tokenizer)
        else:
            pending.append(case)
    registry = dict(source_plan=PLAN, template=vr.sha(Path(materials.skills.__file__)),
                    catalog=vr.sha(catalog), cases=receipt["cases_sha256"], source_delivery=receipt["delivery_sha256"],
                    original_checkpoint={sid: vr.sha(SOURCE / "skill_outcomes" / (sid + ".json")) for sid in sorted(source_ids)})
    materials.immutable(OUT / "sources.json", registry)
    if pending:
        stop = Event()
        with pool.replica_service(folder, gpu, 18456, OUT / "STOP", vr.digest(registry), cfg["transport"]["fixed_date"]) as url:
            journal = materials.c.corpus.Journal(OUT, dict(cfg["transport"], auditor_api=url), stop)
            with ThreadPoolExecutor(max_workers=8) as workers:
                futures = {workers.submit(materials.skill_outcome, OUT, cfg, c, journal, tokenizer): c for c in pending}
                try:
                    for future in as_completed(futures):
                        case = futures[future]
                        future.result()
                        outputs[case["id"]] = verify(OUT, case, cfg, tokenizer)
                        vr.atomic(OUT / "progress.json", dict(completed=len(outputs), cases=len(cases)))
                except BaseException:
                    stop.set()
                    for future in futures:
                        future.cancel()
                    raise
    materials.publish_skills(OUT, cases, [outputs[c["id"]] for c in cases])
    skills = vr.read(OUT / "materials/skills.json")
    allowed = {sid for c in cases for sid in c["source_ids"]}
    require(all(d["source_ids"] and set(d["source_ids"]) <= allowed for d in skills), "Unbound skill")
    materials.immutable(OUT / "acceptance.json", dict(passed=True, source=vr.sha(OUT / "sources.json"),
                        cases=receipt["cases_sha256"], skills=vr.sha(OUT / "materials/skills.json"),
                        items=len(skills), original=len(source_ids), completed_cases=len(outputs),
                        content_failures=sum(o["status"] == "content_failure" for o in outputs.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    signature = vr.digest([PLAN, vr.sha(Path(__file__)), args.gpu])
    runtime.detached(OUT, args.attempt, signature, lambda folder: complete(folder, args.gpu), args.confirm)


if __name__ == "__main__":
    main()

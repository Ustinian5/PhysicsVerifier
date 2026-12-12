"""Prepare the separately authorized source-error route, sharing the original skill writer."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

from scripts import author_original_expansion as writer

vr, require, prior, save = writer.vr, writer.require, writer.prior, writer.save
LOCAL = writer.sources.LOCAL / "authoring_supplement"
ROOT = writer.sources.ROOT / "authoring_supplement"
SUPPLEMENT = Path("experiments/skill_transfer/supplement_author.txt")


def register():
    study = writer.sources.LOCAL
    reg = vr.read(study / "registration.json")
    historical = {r["id"] for r in vr.read(study / "historical/plan.json")["rows"]}
    selected = {r["source"] for r in vr.read(writer.LOCAL / "writer_jobs.json")["jobs"].values()}
    pool = vr.read(study / "source_pool.json")["sources"]
    ids = [s for s in reg["ids"] if s not in set(reg["original"]) | historical | selected]
    require(len(ids) == 24, "Changed authorized supplemental scope")
    requests = {}
    for sid in ids:
        p = pool[sid]
        original = p["submission"]
        history = dict(
            historical_submission={k: v for k, v in original.items()
                                   if k not in {"topics", "max_rules_per_sample", "sample_id"}},
            historical_audit=json.loads(p["ragexpert"])["historical_library_case"]["historical_review"],
        )
        body = dict(instructions=SUPPLEMENT.read_text().strip() +
                    "\nThere is no existing skill for this historical source.",
                    input=dict(historical_record=history, existing_skill=None))
        path = LOCAL / "selection" / sid / "request.json"
        save(path, body)
        requests[sid] = dict(request=vr.sha(path), first_response=p["receipt"]["expert"],
                             author_request=p["receipt"]["request"], official=p["receipt"]["official"])
    save(LOCAL / "registration.json", dict(
        cohort=vr.sha(study / "registration.json"), supplement_prompt=vr.sha(SUPPLEMENT),
        source_passage="Review every historical key_error against the actual original submission and official materials. "
                       "Use the complete correction for each distinct, confirmed transferable operation; use its message "
                       "only when that field alone identifies the supported operation more faithfully. Deduplicate passages. "
                       "No invented or rewritten excerpt; no downstream results for selection.",
        sources=requests,
    ))
    print(len(ids), vr.sha(LOCAL / "registration.json"))


def prepare():
    reg = vr.read(LOCAL / "registration.json")
    base = prior.fixed.BLIND / "expert_skill_trial/authoring"
    expert = vr.read(next((base / "api/primary").glob("*/request.json")))
    production = vr.read(next((base / "production").glob("*/request.json")))["request"]
    require(vr.digest(expert["instructions"]) == "b3fc400aa6734a1bb993555b163842d78be2c1c095e32d84f057912b45dbc6fd"
            and expert["instructions"] == production["messages"][0]["content"]
            and expert["max_output_tokens"] == production["max_tokens"] == 8192
            and expert["reasoning"]["effort"] == production["reasoning_effort"] == "medium", "Writer drift")
    jobs, evidence = {}, {}
    for sid, spec in reg["sources"].items():
        folder = LOCAL / "selection" / sid
        path = folder / "request.json"
        require(vr.sha(path) == spec["request"], sid)
        history = vr.read(path)["input"]["historical_record"]
        skills = vr.read(folder / "response.json")["skills"]
        review = vr.read(folder / "review.json")
        require(review["request_sha256"] == spec["request"]
                and review["response_sha256"] == vr.sha(folder / "response.json")
                and review["model_requested"] == "gpt-6.2-astra"
                and review["reasoning_effort"] == "medium" and review["route"] == "conversation_subagent", sid)
        approved = {(v["source_error"], v["field"]) for v in review["approved"]}
        retained = {r["source_error"] for r in skills}
        require(all(set(r) == {"source_error", "title", "text"} for r in skills)
                and {i for i, _ in approved} == retained
                and len(approved) == len(retained), sid)
        errors = history["historical_audit"]["key_errors"]
        evidence[sid] = dict(review=vr.sha(folder / "review.json"), jobs=[])
        for i, field in sorted(approved):
            require(type(i) is int and 1 <= i <= len(errors) and field in ("correction", "message"), sid)
            quote = errors[i-1][field]
            require(isinstance(quote, str) and quote.strip(), sid)
            packet = dict(historical_record=history, highlighted_source_passage=quote)
            job = vr.digest(packet)
            user = dict(role="user", content=json.dumps(packet, ensure_ascii=False).replace("<|", "\\u003c|"))
            body = dict(expert, input=[user])
            jobs[job] = dict(source=sid, chat=dict(production, messages=[production["messages"][0], user]), expert=body)
            save(LOCAL / "expert_inputs" / (job + ".json"), body)
            evidence[sid]["jobs"].append(dict(job=job, source_error=i, field=field))
    save(LOCAL / "writer_jobs.json", dict(jobs=jobs, evidence=evidence))
    print(len(jobs), sum(bool(v["jobs"]) for v in evidence.values()), vr.sha(LOCAL / "writer_jobs.json"))


def production13(fp, attempt, mode):
    """Use the same 120B client with the verified node13 checkpoint and fixed-date launcher."""
    from transformers import AutoTokenizer
    from scripts import run_expert_skill_single_pass_node13 as node

    node.check_host()
    directory = node.RUNS / writer.sources.NAME / "authoring_supplement"
    path = directory / "writer_jobs.json"
    require(vr.sha(path) == fp and mode in {"run", "confirm"}, "Changed fallback writer inputs")
    root = directory / "production"
    signature = vr.digest([fp, attempt, vr.sha(Path(__file__)), "node13"])

    def run(folder):
        handoff = directory / "node13_handoff.json"
        while not handoff.exists():
            require(not (root / "STOP").exists(), "Node13 fallback not needed")
            vr.atomic(folder / "queue.json", dict(state="waiting_for_writer_handoff", time=time.time()))
            time.sleep(8)
        authorization = vr.read(handoff)
        require(authorization["writer_jobs_sha256"] == fp and authorization["node14_completed"] == 0
                and authorization["node14_queue_exited"] and authorization["node14_never_deployed"],
                "Ambiguous writer ownership")
        while True:
            require(not (root / "STOP").exists(), "Node13 writer stopped")
            snap = node.host.resources()
            require(snap["disk_free_bytes"] > 10**10, "Insufficient space")
            if node.host.idle_card(dict(snap, gpus=[g for g in snap["gpus"] if int(g[0]) in (4, 5, 6, 7)])):
                break
            vr.atomic(folder / "queue.json", dict(state="waiting_for_idle_card", time=time.time()))
            time.sleep(15)
        physical, script, protocol, proof = node.launcher()
        require(protocol["fixed_harmony_date"] == node.server.CHECK_DATE and script.count(str(node.PORT)) == 2,
                "Changed author runtime")
        tokenizer = AutoTokenizer.from_pretrained(physical, local_files_only=True)
        module = prior.t.sources

        def serve(work, gpu, stop, key):
            port = node.host.PORT
            return node.server.serve_verified_card(
                work, gpu, stop, key, model=protocol["model"], date=protocol["fixed_harmony_date"],
                script=script.replace(str(node.PORT), str(port)), project=node.base.cohort.PROJECT,
                locks=node.RUNS, cache=node.HOT / "physicsverifier_cache/oss120b_corrected",
                extra_env={}, proof=proof,
            )

        def mapped_tokenizer(key, *, local_files_only):
            require(local_files_only and Path(key) == node.HOT / "models/gpt-oss-120b", "Unexpected tokenizer")
            return tokenizer

        with patch.object(module.b.node, "service", serve), patch.object(AutoTokenizer, "from_pretrained", mapped_tokenizer):
            module.production(folder, root, vr.read(path)["jobs"], signature)

    node.detached(root, int(attempt), signature, run, mode == "confirm", check_host=node.check_host)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "register":
        register()
    elif cmd == "prepare":
        prepare()
    elif cmd == "production13":
        production13(*args)
    elif cmd in {"production", "assemble"}:
        with patch.multiple(writer, LOCAL=LOCAL, ROOT=ROOT):
            getattr(writer, cmd)(*args)
    else:
        raise SystemExit("Use register, prepare, production or assemble")

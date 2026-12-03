"""Register matched historical evidence and distil skills without revealing target papers to either writer."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import complete_single_pass_reviews as api
from scripts import run_gold_principle_trial as parent

read, sha, digest, freeze, require = parent.read, parent.sha, parent.digest, parent.freeze, parent.require
SOURCE = parent.OUT
OUT = SOURCE.with_name("expert_skill_trial")
SPEC = parent.SPEC.with_name("expert_skill_trial.json")
WRITERS = ("production", "expert")


def encode(value):
    return json.dumps(value, ensure_ascii=False).replace("<|", "\\u003c|")


def register(root=OUT, source=SOURCE):
    spec = read(SPEC)
    require(sha(source/"assigned.json") == spec["parent_assignment_sha256"]
            and sha(source/"public.json") == spec["parent_public_sha256"]
            and read(source/"verification.json")["offline_replay"], "Unverified parent cohort")
    selections = read(source/"assigned.json")["selections"]
    public = read(source/"public.json")
    routes, packets = {}, {}
    for sid, choice in selections.items():
        history_id = choice["source"]
        history = read(source/"source_inputs"/(history_id+".json"))
        passage = choice["support_quote"]
        require(digest(history) == choice["source_packet"]
                and any(" ".join(passage.split()) in " ".join(text.split())
                        for text in parent.source.all_strings(history)), "Unbound historical quotation")
        packet = dict(historical_record=history, highlighted_source_passage=passage)
        require(not parent.source.SENSITIVE.search(str(packet)+str(public[sid])), "Ineligible material")
        job = digest(packet)
        packets[job] = packet
        routes[sid] = dict(job=job, source=history_id, designated=choice["root"])
    require(len(routes) == 23 and len(packets) == 22 and len({r["source"] for r in routes.values()}) == 21,
            "Wrong source or target population")
    for job, packet in packets.items():
        freeze(root/"writer_inputs"/(job+".json"), packet)
    freeze(root/"routes.json", routes)
    freeze(root/"public.json", public)
    record = dict(spec=sha(SPEC), code=sha(Path(__file__)), jobs=sorted(packets),
                  routes=sha(root/"routes.json"), public=sha(root/"public.json"),
                  inputs={j:sha(root/"writer_inputs"/(j+".json")) for j in sorted(packets)})
    freeze(root/"authoring"/"plan.json", record)
    return record


def skill_value(obj):
    require(isinstance(obj, dict) and set(obj) == {"skills"} and isinstance(obj["skills"], list)
            and len(obj["skills"]) <= 1, "Expected zero or one skill")
    for skill in obj["skills"]:
        require(isinstance(skill, dict) and set(skill) == {"title", "text"}
                and all(isinstance(s, str) and s.strip() for s in skill.values()), "Incomplete skill")
        require(not parent.source.SENSITIVE.search(str(skill)), "Ineligible generated skill")
    return obj["skills"]


def source_messages(job):
    folder = OUT/"writer_inputs"/(job+".json")
    packet = read(folder)
    require(digest(packet) == job, "Historical writer input changed")
    return [dict(role="system", content=read(SPEC)["author_prompt"]), dict(role="user", content=encode(packet))]


def expert_body(job):
    messages = source_messages(job)
    cfg = read(SPEC)["authors"]
    return dict(model=cfg["expert"], reasoning={"effort":cfg["effort"]}, tools=[], store=False, stream=True,
                max_output_tokens=cfg["max_output_tokens"], instructions=messages[0]["content"], input=messages[1:])


def write_expert(job, url, client, slot):
    body = expert_body(job)
    dest = OUT/"authoring"/"expert"/(job+".json")
    store = OUT/"authoring"/"api"/slot
    if dest.is_file():
        existing = read(dest)
        require(existing["request"] == digest(body) and existing["source"] == job, "Wrong expert cache key")
        return
    response = api.request(store, body, client, url)
    reason, skills = None, []
    if response["status"] == "completed":
        try:
            skills = skill_value(parent.judge.base.r.parse_json(api.author.final_text(response)))
        except (ValueError, TypeError, KeyError) as exc:
            reason = str(exc)
    else:
        require(response["status"] == "incomplete", "Unexpected expert API status")
        reason = "incomplete"
    freeze(dest, dict(source=job, model=response["model"], request=digest(body), response=digest(response),
                      credential_slot=slot, skills=skills, status="content_failure" if reason else "complete",
                      reason=reason))
    print("Expert skill", job[:10], "content_failure" if reason else len(skills), flush=True)


def expert_run(credentials, slot):
    plan = register()
    stage = OUT/"authoring"
    with api.author.final.base.r.run_lock(stage/"active.lock"):
        api.author.final.base.runtime.wait_detached(stage, sha(stage/"plan.json"))
        pending = [j for j in plan["jobs"] if not (stage/"expert"/(j+".json")).exists()]
        if pending:
            url, client = api.connection(credentials,slot)
            with client:
                write_expert(pending[0], url, client, slot)
                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(lambda j: write_expert(j,url,client,slot), pending[1:]))
        freeze(stage/"expert_complete.json", {j:sha(stage/"expert"/(j+".json")) for j in plan["jobs"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","confirm","expert"))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--credential", choices=("primary","backup"), default="primary")
    args = parser.parse_args()
    if args.action == "prepare":
        register()
    elif args.action == "confirm":
        api.author.final.confirm(OUT/"authoring", sha(OUT/"authoring/plan.json"))
    else:
        expert_run(args.env_file, args.credential)

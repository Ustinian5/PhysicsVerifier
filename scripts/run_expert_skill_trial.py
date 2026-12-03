"""Matched single-pass step checks with source-only Astra and 120B skills."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts import author_expert_skills as writers

parent = writers.parent
old, judge, line, study = parent.old, parent.judge, parent.line, parent.study
read, sha, digest, freeze, require = writers.read, writers.sha, writers.digest, writers.freeze, writers.require
OUT, SOURCE = writers.OUT, writers.SOURCE
CONTROLS = writers.SPEC.with_name("target_bound_case_protocol.json")
CODE = (*parent.CODE, Path(writers.__file__), Path(writers.api.__file__), Path(writers.api.author.__file__),
        writers.SPEC, CONTROLS, Path(__file__))
ARMS = ["pure", *writers.WRITERS]
PORT = read(writers.SPEC)["port"]
URL = f"http://127.0.0.1:{PORT}/v1"
judge_request = line.request
# This completed run used the same inputs, but its reader lost field insertion order on replay.
ORIGINAL_PLAN = "ec326888d92623288e9c1ba3d52c202cf5e576134d4066577b7e3d4e5f06cfbb"
ORIGINAL_RUNNER = "f9a5ad3b61cbd99e66bd4b10b6b5cf2c138e2feabfdd8e9d9df364d8e5bfb4cd"


def prepare():
    study.t.node.node()
    authors = writers.register()
    public = read(OUT/"public.json")
    rows = {r["id"]:r for r in parent.cross.benchmark()}
    origin = read(SOURCE/"plan.json")
    require(public == {s:old.public_row(rows[s]) for s in origin["order"]} and
            sum(len(rows[s]["gt"]) for s in public) == 74 and origin["judge"] == line.contract() and
            origin["prompt"] == parent.PROMPT, "Frozen papers, prompt or scoring changed")
    spec = read(writers.SPEC)
    plan = dict(code={f.name:sha(f) for f in CODE}, public=sha(OUT/"public.json"), routes=authors["routes"],
                writers=sha(OUT/"authoring/plan.json"), parent=sha(SOURCE/"plan.json"),
                pure_publication=sha(SOURCE/"publication.json"), base=sha(old.PURE/"plan.json"),
                judge=line.contract(), arms=ARMS, order=origin["order"], cap=origin["max_tokens"],
                author_cap=spec["authors"]["max_output_tokens"], system=digest(parent.PROMPT), port=PORT,
                control_jobs=dict(zip(("cart","circuit"),authors["jobs"][:2])), human_gold=False)
    path = OUT/"plan.json"
    if path.exists() and sha(path) == ORIGINAL_PLAN and (OUT/"readout.json").is_file():
        plan["code"][Path(__file__).name] = ORIGINAL_RUNNER
    freeze(path, plan)
    return plan


def inference(path, messages, cap, validator, *, author=False):
    original = read(old.PURE/"plan.json")["configuration"]
    cfg = dict(original, model=original["model"]["model"], api_base=URL)
    if author:
        cfg["online_reference_visible"] = True
    options = dict(configuration=cfg, configuration_sha256=digest(cfg))
    args = (path, messages, cap, validator, options)
    timeout = cfg["limits"]["request_timeout_seconds"]
    if (path/"result.json").exists():
        result = judge.transport.saved_request(*args, available=timeout)
    else:
        require(parent.client is not None, "Missing inference while replaying")
        result = judge.transport.request_once(OUT, *args, parent.tok, parent.client, available=timeout)
    raw = read(path/"raw.json")
    judge.transport.validate_effective_input(raw, parent.tok, cfg["fixed_harmony_date"])
    actual = parent.tok.decode(raw["prompt_token_ids"], skip_special_tokens=False)
    parent.cross.en.verify_visible_users(actual, messages)
    require(messages[0]["content"] in actual, "Real system message differs")
    return result


def production_skill(item):
    job, cap = item
    messages = writers.source_messages(job)
    body = writers.expert_body(job)
    require(body["instructions"] == messages[0]["content"] and body["input"] == messages[1:],
            "Writers saw different evidence")
    path = OUT/"authoring/production"/job
    result = inference(path, messages, cap, writers.skill_value, author=True)
    skills = []
    if result["status"] == "complete":
        # The checker received the writer's field order. Canonical result files sort object keys.
        content = read(path/"response.json")["content"]
        skills = writers.skill_value(judge.base.r.parse_json(content))
        require(skills == result["value"], "Decoded skill differs from its original response")
    return job, dict(skills=skills, status=result["status"], reason=result["reason"],
                     request=sha(path/"request.json"), raw=sha(path/"raw.json"))


def expert_skills(job, manifest):
    path = OUT/"authoring/expert"/(job+".json")
    rec, body = read(path), writers.expert_body(job)
    require(manifest[job] == sha(path) and rec["source"] == job and rec["request"] == digest(body) and
            rec["model"] == body["model"], "Different expert model or author input")
    archive = OUT/"authoring/api"/rec["credential_slot"]
    found = [p for p in archive.glob("**/"+rec["request"]+"/response.json")
             if digest(read(p)) == rec["response"] and read(p.with_name("request.json")) == body]
    require(found, "No original expert response")
    raw = read(found[0])
    require(raw["model"] == rec["model"] and raw["reasoning"]["effort"] == body["reasoning"]["effort"],
            "Expert identity or reasoning differs")
    if rec["status"] == "complete":
        require(raw["status"] == "completed" and writers.skill_value(judge.base.r.parse_json(
            writers.api.author.final_text(raw))) == rec["skills"], "Expert skill differs from original output")
    else:
        require(rec["status"] == "content_failure" and not rec["skills"] and rec["reason"], "Unclassified writer failure")
    return rec


def make_banks(pool, plan, public):
    authors = read(OUT/"authoring/plan.json")
    manifest = read(OUT/"authoring/expert_complete.json")
    jobs = authors["jobs"]
    require(set(manifest) == set(jobs), "Incomplete expert bank")
    production = dict(parent.execute(pool, production_skill, [(j,plan["author_cap"]) for j in jobs], "120B skills"))
    screen = study.t.audit.FamilyScreen(list(public.values()))
    banks = {}
    for j in jobs:
        banks[j] = dict(production=production[j], expert=expert_skills(j, manifest))
        for rec in banks[j].values():
            for skill in rec["skills"]:
                require(not screen.matches(dict(id=j, question="", prediction=skill["title"]+" "+skill["text"])),
                        "A generated skill contains a test-family passage")
    freeze(OUT/"banks.json", banks)
    return banks


def check(item):
    stage, sid, arm, row, material, cap = item
    if stage == "checks" and material is None:
        sid, _, result = parent.check((sid,"pure",row,None,cap))
        require(result == read(SOURCE/"publication.json")[sid]["pure"], "Original matched pure check changed")
        return sid, arm, result
    path = OUT/stage/arm/sid
    result = inference(path, parent.messages(row, material), cap, old.validate)
    return sid, arm, dict(status=result["status"], failed=result["status"]!="complete",
                          diagnostics=result["value"] or [], reason=result["reason"],
                          request=sha(path/"request.json"), raw=sha(path/"raw.json"),
                          input_tokens=result["effective_input"]["token_count"])


def skill(banks, job, arm):
    entries = [] if arm == "pure" else banks[job][arm]["skills"]
    return entries[0] if entries else None


def engineering_controls(pool, plan, banks):
    controls = read(CONTROLS)["controls"]
    jobs = [("controls",sid,arm,controls[sid],skill(banks,j,arm),plan["cap"])
            for sid,j in plan["control_jobs"].items() for arm in ARMS]
    receipts = {}
    for sid,arm,row in parent.execute(pool,check,jobs,"target binding"):
        require(not row["failed"], "Invalid control response: "+sid+"/"+arm)
        if sid == "circuit":
            require(not row["diagnostics"], "Alleged an error in the correct circuit: "+arm)
        else:
            wrong = controls[sid]["prediction"].splitlines()[-1]
            require(row["diagnostics"] and all(d["evidence"]["quote"].strip() in wrong and
                    d["evidence"]["quote"].strip() for d in row["diagnostics"]), "Cart evidence missed the wrong step: "+arm)
            require(any("multipl" in d["message"].lower() or "product" in d["message"].lower() or
                        "12" in d["message"] for d in row["diagnostics"]), "Cart error not identified: "+arm)
        receipts[sid+"/"+arm] = row
    freeze(OUT/"controls_passed.json", receipts)


def publish(pool, plan, public, routes, banks):
    jobs = [("checks",sid,arm,public[sid],skill(banks,routes[sid]["job"],arm),plan["cap"])
            for sid in plan["order"] for arm in ARMS]
    jobs.sort(key=lambda job:digest(["expert_skill",job[1],job[2]]))
    pub = {sid:{} for sid in plan["order"]}
    for sid,arm,row in parent.execute(pool,check,jobs,"step checks"):
        pub[sid][arm] = row
    pairs = {}
    for _,sid,arm,row,mat,_ in jobs:
        orig = read(SOURCE/"checks/pure"/sid/"request.json")["request"]
        path = (SOURCE/"checks/pure"/sid if mat is None else OUT/"checks"/arm/sid)/"request.json"
        body = read(path)["request"]
        require(orig["messages"] == parent.messages(row) and body == dict(orig,messages=parent.messages(row,mat))
                and sha(path) == pub[sid][arm]["request"], "Checker differs beyond assigned skill")
        pairs.setdefault(sid,{})[arm] = dict(material=digest(mat), wire_request=digest(body))
    freeze(OUT/"pairing.json", pairs)
    freeze(OUT/"publication.json",pub)
    return pub


def route_request(shared, key, row, messages, cfg, endpoint, client, tokenizer):
    # Cached judgments bind their original service port. The new service uses exactly the same judge contract.
    route = shared/"judgments"/key/"transport.json"
    actual = read(route)["api_base"] if route.exists() else endpoint
    require(actual in {URL,parent.cross.ENDPOINT,"http://127.0.0.1:18083/v1"}, "Unexpected judge transport")
    if actual == URL:
        with patch.object(line,"PORT",PORT):
            return judge_request(shared,key,row,messages,cfg,actual,client,tokenizer)
    return judge_request(shared,key,row,messages,cfg,actual,client,tokenizer)


def decide(item):
    key,(row,msg),cfg = item
    value = route_request(OUT/"blind_judge",key,row,msg,cfg,URL,parent.client,parent.tok)
    require(value is not None,"Missing first-pass blind judgment")
    return key


def score(pool, plan, rows, pub):
    records = {(s,a):dict(v,sha256=digest(v)) for s,arms in pub.items() for a,v in arms.items()}
    data = (rows,records,dict(evaluated_questions=len(rows),evaluated_active_roots=sum(len(r["gt"]) for r in rows)),
            dict(arms=ARMS,trial=sha(OUT/"plan.json"),publication=sha(OUT/"publication.json")))
    shared,scoring = OUT/"blind_judge",OUT/"scoring"
    cfg,_,jobs = line.bind(scoring,data,shared)
    require(cfg == plan["judge"],"One-pass judge protocol changed")
    cache = shared/"judgments"
    cache.mkdir(parents=True,exist_ok=True)
    for key in jobs:
        original = SOURCE/"blind_judge/judgments"/key
        if (original/"result.json").is_file() and not (cache/key).exists():
            (cache/key).symlink_to(original,target_is_directory=True)
    for _ in parent.execute(pool,decide,[(k,v,cfg) for k,v in jobs.items()],"blind judgments"):
        pass
    with patch.object(line,"request",route_request):
        return line.evaluate(scoring,data,shared,endpoint=URL)


def summarize(plan, report, routes):
    details = read(OUT/"scoring/details.json")
    results = {}
    subsets = dict(all=plan["order"], common_valid=[s for s in plan["order"] if all(not r["failed"]
                   for a in ARMS for r in details[a] if r["id"]==s)])
    for name,ids in subsets.items():
        groups = {a:[r for r in details[a] if r["id"] in ids] for a in ARMS}
        hits = {a:{m["root_id"] for r in g for m in r["matches"]} for a,g in groups.items()}
        target = {s+"/"+routes[s]["designated"] for s in ids}
        comparisons = {}
        for a,b in (("pure","expert"),("production","expert"),("pure","production")):
            gain,loss = hits[b]-hits[a],hits[a]-hits[b]
            comparisons[b+"_vs_"+a] = dict(paired=old.paired.paired_f1(groups[a],groups[b]),
                gained=sorted(gain),lost=sorted(loss),designated_gained=sorted(gain&target),
                designated_lost=sorted(loss&target))
        results[name] = dict(metrics={a:judge.match.summarize(g) for a,g in groups.items()},
                             designated={a:sorted(v&target) for a,v in hits.items()},comparisons=comparisons)
    require(results["all"]["metrics"]["pure"] == read(SOURCE/"readout.json")["subsets"]["all"]["metrics"]["pure"],
            "Baseline scores differ from frozen parent")
    freeze(OUT/"readout.json",dict(subsets=results,first_pass=report["first_pass"],unique=report["unique"],
           judge_passed={a:c["total"]>0 and c["technical_failure_rate"]<=.05 for a,c in report["first_pass"].items()},
           human_gold=False))


def run(online):
    plan = prepare()
    routes,public = read(OUT/"routes.json"),read(OUT/"public.json")
    require((OUT/"authoring/expert_complete.json").is_file(),"Expert sources have not finished")
    online = online and not (OUT/"readout.json").is_file()
    with ExitStack() as stack:
        if online:
            stack.enter_context(patch.object(study.merge.trial,"TRIAL_FILES",CODE))
            _,start = stack.enter_context(study.merge.trial.runtime(OUT,(6,4,5,7),PORT))
            start()
        with ProcessPoolExecutor(3,initializer=parent.initialize,initargs=(online,),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            banks = make_banks(pool,plan,public)
            engineering_controls(pool,plan,banks)
            pub = publish(pool,plan,public,routes,banks)
            benchmark = {r["id"]:r for r in parent.cross.benchmark()}
            report = score(pool,plan,[benchmark[s] for s in plan["order"]],pub)
    summarize(plan,report,routes)
    if not online:
        path = max(OUT.glob("service_run_*/release.json"),key=lambda p:int(p.parent.name.split("_")[-1]))
        receipt = read(path)
        require(receipt["gauges"] and not any(receipt["gauges"].values()) and not receipt["owned_gpu_pids"]
                and not receipt["session_workers"] and not receipt["port_listeners"],"Service release incomplete")
        freeze(OUT/"verification.json",dict(node="node14",gpu=read(path.parent/"deployment.json")["gpu_index"],
               released_unix=receipt["unix"],release=sha(path),offline_replay=True,
               replay_runner=sha(Path(__file__)),
               hashes={n:sha(OUT/(n+".json")) for n in ("plan","banks","pairing","controls_passed","publication","readout")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","run","verify","confirm"))
    action = cli.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "confirm":
        study.t.p.final.confirm(OUT,sha(OUT/"plan.json"))
    else:
        run(action == "run")

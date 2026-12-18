"""Detached pairwise point selection. The worker has no access to a gold file via this path."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import json
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from rule_framework.verifier_english import verify_visible_users
from scripts import run_distill24 as prev, select_points24 as spec
from scripts import auto_position33

run, write, require = prev.run, prev.write, prev.require
STUDY = "points24_20261218"
LOCAL = Path("results")/STUDY
DESIGN = "1214f888294e583dc28a675e79f9128db97ae690839c604db22b0065f1a87e37"
VERSION = "2239bf8e62538c991601aa54c687c1d40eb2b6c819072b43db40314ba8d58ad4"
RUNTIME = "31e0fb8029906117c1f51d4e37023c5ae99ccc0f273ee3525664a4ca58eb6b96"
ARMS = ("plain","history")


def prepare():
    from scripts import select_sources33 as source, organize_sources24 as org
    from scripts.distill_sources24 import original_records
    require(sha("experiments/points24/protocol.md")==DESIGN and sha(org.OLD)==spec.MIX_SHA,
            "Wrong design or selection")
    require(all(sha(p)==pin for p,pin in source.PINS.items()), "Change to source, split, or public data")
    org.sources()
    selection = read(source.RELEASE/"selection.json")
    selected = read(org.OLD)["arms"]["mix"]
    mask = read(source.RELEASE/"mask.json")
    require(sha(source.RELEASE/"lock.json")=="942fc0d04314e6f2ecff8e2dce371539549c706bb007097ec7404920fa0aa9fa"
            and all(sha(source.RELEASE/k)==v for k,v in read(source.RELEASE/"lock.json").items())
            and not set(selected).intersection(mask["excluded"]), "Different source screening")
    history = org.material(original_records())
    require(org.describe(original_records())==read(org.OUT/"lengths.json")["flat"],"History drift")
    registry, public = (read(source.BENCH/name) for name in ("registry.json","public.json"))
    cohort = registry["cohorts"]["fixed33"]
    families = {s:registry["families"][s] for s in cohort}
    require(set(selected).isdisjoint(public) and
            set(families.values()).isdisjoint(selection["families"][s] for s in selected), "Family overlap")
    rows = []
    for i,s in enumerate(cohort,1):
        x=public[s]
        require(set(x)=={"id","question","context","prediction"} and x["id"]==s,"Public projection")
        rows.append(dict(i=i, sid=s, family=families[s], public=auto_position33.core(x)))
    data = dict(rows=rows, material=history, public=sha(source.BENCH/"public.json"),
                registry=sha(source.BENCH/"registry.json"), mix=spec.MIX_SHA,
                sources=sha(org.OUT/"sources.json"), mask=sha(source.RELEASE/"mask.json"))
    write(LOCAL/"inputs.json",data)
    write(LOCAL/"freeze.json",plan(data))
    jobs = verify(LOCAL)
    print(sha(LOCAL/"freeze.json"),len(jobs),len(history),len(set(families.values())))


def runtime():
    files = (prev.__file__, prev.design.__file__, run.__file__, prev.runtime.__file__,
             run.server.__file__,run.transport.__file__,prev.harmony.__file__,prev.harmony.r.__file__,
             run.server.host.__file__,"scripts/start_oss120b_step_service.sh","scripts/run_qwen30b_step_checks.py")
    code={Path(f).name:sha(f) for f in files}
    require(digest(code)==RUNTIME and sha(spec.__file__)==VERSION and
            sha(auto_position33.__file__)=="856c6f5754d30d9c4c33f16583938c2e21a448d1dcd5160e6d2d0774712d3526",
            "Different transport or selector")
    return dict(runner=sha(__file__), source=VERSION, frozen=RUNTIME, workers=run.WORKERS)


def plan(data):
    rows, history = data["rows"], data["material"]
    require(len(rows)==len({r["sid"] for r in rows})==33 and data["mix"]==spec.MIX_SHA and
            len(history)==10900 and digest(history)==spec.MATERIAL_DIGEST, "Unexpected cohort")
    jobs=[]
    for i,r in enumerate(rows,1):
        require(r["i"]==i and r["family"],"Unexpected paper order")
        pair=spec.paired_messages(r["public"],history)
        public=[]
        for a in (ARMS if i%2 else ARMS[::-1]):
            msg=pair[a]
            obj=json.loads(msg[1]["content"])
            require(msg[0]==dict(role="system",content=spec.PROMPT) and len(msg)==2
                    and msg[1]["role"]=="user" and obj.pop("history")==("" if a=="plain" else history),
                    "Message drift")
            public.append(obj)
            req=dict(model=prev.MODEL, messages=msg, stream=False, return_token_ids=True, **spec.SETTINGS)
            require(req.pop("n")==1, "Single first answer")
            wire=prev.harmony.r.request_body(prev.MODEL,msg,req["max_tokens"],"vllm",None)
            wire.update(stream=False,return_token_ids=True,reasoning_effort="medium")
            wire.pop("stream_options",None)
            require(req==wire, "Transport will change the request")
            jobs.append(dict(i=i,arm=a,pin=digest(req)))
        require(public[0]==public[1] and set(public[0])=={"student_lines","question","context"},
                "Differences outside history")
    require(len({v["pin"] for v in jobs})==66, "Duplicate request")
    return dict(protocol=DESIGN, model=prev.MODEL, date=prev.DATE, inputs=digest(data),
                runtime=runtime(), params=spec.SETTINGS, schedule=jobs)


def verify(out):
    data=read(out/"inputs.json")
    frozen=read(out/"freeze.json")
    require(plan(data)==frozen,"Different freeze")
    jobs=[]
    for job in frozen["schedule"]:
        row=data["rows"][job["i"]-1]["public"]
        msgs=spec.paired_messages(row,data["material"])[job["arm"]]
        req=dict(model=prev.MODEL,messages=msgs,stream=False,return_token_ids=True,**spec.SETTINGS)
        req.pop("n")
        require(digest(req)==job["pin"], "Changed request")
        jobs.append(dict(job,request=req,prediction=row["prediction"]))
    return jobs


def point_result(job, content, failure=None):
    points=(None,None)
    invalid=()
    if not failure:
        try:
            points,invalid=spec.parse(job["prediction"],content)
        except (ValueError,TypeError) as exc:
            failure=str(exc)
    return dict(i=job["i"],arm=job["arm"],pin=job["pin"],failure=failure,
                invalid=[list(x) for x in invalid],points=[asdict(p) if p else None for p in points])


def inspect(path,job):
    rec=read(path/"response.json")
    raw=read(path/"raw.json")
    wire=read(path/"request.json")
    visible=read(path/"visible.json")
    req=job["request"]
    require(wire["request"]==req and wire["request_sha256"]==prev.harmony.r.sha256_value(req)
            and read(path/"endpoint.json") in run.model.URLS and rec["http_status"]==200 and
            rec["model_ids"]==[prev.MODEL] and raw["model"]==prev.MODEL and len(raw["choices"])==1
            and rec["raw_sse_sha256"]==sha(path/"raw.json"),"Request/response mismatch")
    tokens=raw["usage"]
    choice=raw["choices"][0]
    require(0<tokens["completion_tokens"]==len(choice["token_ids"])<=req["max_tokens"] and
            len(raw["prompt_token_ids"])==tokens["prompt_tokens"] and
            tokens["prompt_tokens"]+req["max_tokens"]<=131072 and
            tokens["total_tokens"]==tokens["prompt_tokens"]+tokens["completion_tokens"] and
            tokens==rec["usage"], "Token mismatch")
    verify_visible_users(visible["actual"],req["messages"])
    require(visible["actual"].count(spec.PROMPT)==1 and
            digest(raw["prompt_token_ids"])==visible["binding"]["sha256"] and
            f"Current date: {prev.DATE}" in visible["binding"]["system_header"],"Rendered input changed")
    error=rec.get("error")
    if error:
        require(choice["finish_reason"]=="length" or any(s in error for s in
                ("Incomplete model output","Missing final message","No authoritative final/tool termination",
                 "Incomplete Harmony message")), "Unknown transport failure")
    else:
        require(rec["content"]==prev.harmony.decode_response(raw,model=prev.MODEL,
                max_tokens=req["max_tokens"],native_tools=None)["content"], "Final answer mismatch")
    return dict(point_result(job,rec.get("content"),error),usage=tokens,elapsed=rec["elapsed_seconds"],
                prompt=visible["binding"]["sha256"],files={n:sha(path/n) for n in
                         ("raw.json","request.json","response.json","visible.json","endpoint.json")})


def replay(out,jobs):
    results=[]
    for job in jobs:
        path=out/"calls"/job["pin"]
        result=inspect(path,job)
        require(result==read(path/"result.json"),"Point evidence changed")
        results.append(result)
    seal=dict(freeze=sha(out/"freeze.json"),inputs=sha(out/"inputs.json"),results=digest(results),
              calls=len(results),failures=sum(bool(r["failure"]) for r in results),
              bad_addresses=sum(len(r["invalid"]) for r in results),
              addressed=sum(bool(p) for r in results for p in r["points"]))
    write(out/"answers.json",results)
    write(out/"sealed.json",seal)
    print(seal,flush=True)


def one(out,job,client,url,tok):
    path=out/"calls"/job["pin"]
    path.mkdir(parents=True,exist_ok=True)
    require(not (out/"STOP").exists() and url in run.model.URLS,"Stop or unknown endpoint")
    if not (path/"request.json").exists():
        write(path/"endpoint.json",url)
        req=job["request"]
        try:
            prev.harmony.chat_response(client,endpoint=url+"/chat/completions",model=prev.MODEL,
                messages=req["messages"],max_tokens=req["max_tokens"],timeout=1800,
                raw_path=path/"raw.json",response_path=path/"response.json",request_path=path/"request.json")
        except Exception:
            if not (path/"raw.json").is_file() or not (path/"response.json").is_file():
                raise
    raw=read(path/"raw.json")
    binding=run.transport.validate_effective_input(raw,tok,prev.DATE)
    text=tok.decode(raw["prompt_token_ids"],skip_special_tokens=False)
    write(path/"visible.json",dict(binding=binding,actual=text))
    write(path/"result.json",inspect(path,job))


def execute(out,folder,on13,sig,jobs):
    import httpx
    from threading import Lock
    done=0
    lock=Lock()
    for j in jobs:
        path=out/"calls"/j["pin"]
        if (path/"result.json").exists():
            require(inspect(path,j)==read(path/"result.json"),"Changed answer")
            done+=1
        elif (path/"request.json").exists():
            require((path/"raw.json").is_file() and (path/"response.json").is_file(),"Inspect interrupted call")
    def paper(pair):
        nonlocal done
        for j in pair:
            if (out/"calls"/j["pin"]/"result.json").exists():
                continue
            one(out,j,client,url,tok)
            with lock:
                done+=1
                atomic(out/"progress.json",dict(done=done,total=len(jobs),unix=time.time()))
                print(done, "of", len(jobs),flush=True)
    if done<len(jobs):
        model,service=prev.runtime.service(folder,on13,out/"STOP",sig,parallel=True)
        tok=run.Tokenizer(model)
        with service as url, httpx.Client(trust_env=False) as client, ThreadPoolExecutor(run.WORKERS) as pool:
            tasks=[pool.submit(paper,jobs[i:i+2]) for i in range(0,len(jobs),2)]
            for task in as_completed(tasks):
                task.result()
        receipt=read(folder/"release.json")
        require(not receipt["owned_gpu_pids"] and not receipt["session_workers"] and
                not any(receipt["gauges"].values()), "Release incomplete")
    require(sha(out/"freeze.json")==sig and jobs==verify(out),"Changed during run")
    replay(out,jobs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","verify","run","confirm","replay"])
    parser.add_argument("--attempt",type=int,default=1)
    args=parser.parse_args()
    if args.action=="prepare":
        return prepare()
    if args.action=="replay":
        require((LOCAL/"sealed.json").is_file(),"Not sealed")
        return replay(LOCAL,verify(LOCAL))
    parent,on13,guard=run.model.host()
    out=parent.parent/STUDY
    jobs=verify(out)
    sig=sha(out/"freeze.json")
    if args.action=="verify":
        print(out,sig,len(jobs))
        return
    run.runner.detached(out,args.attempt,sig,lambda folder:execute(out,folder,on13,sig,jobs),
                        args.action=="confirm",check_host=guard)


if __name__=="__main__":
    main()

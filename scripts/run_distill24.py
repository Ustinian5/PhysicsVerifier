"""Detached, local-only generation. No evaluation data or semantic labels on this path."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import distill_sources24 as design, run_review33 as runtime
from scripts import gpt_oss_harmony_transport as harmony

run = runtime.run
write, require = run.write, run.require
STUDY = "distill24_20261218"
LOCAL = Path("results")/STUDY
MODEL = "/slow_share/jinjianhan/models/gpt-oss-120b"
DATE = "2026-11-03"
VERSION = "ac43050f900109cb5324bd58fbd9268e5a7f315a9f03060d8ad288f702298e62"
DOC = "3bd3b03f204f35c7acff94fc4b8989026f36878e6bdc367860e21614bf450412"


def plan():
    require(sha(design.__file__) == VERSION, "Changed design")
    jobs = []
    for k, arm, req in design.paired_requests(design.original_records()):
        req = dict(req, model=MODEL, stream=False, return_token_ids=True)
        require(req.pop("n") == 1, "Single completion required")
        jobs.append(dict(key=k, arm=arm, request=req, pin=digest(req)))
    require(len(jobs) == len({j["pin"] for j in jobs}) == 42, "Unexpected request count")
    files = (__file__, design.__file__, run.__file__, runtime.__file__, run.server.__file__,
             run.transport.__file__, harmony.__file__, harmony.r.__file__, run.server.host.__file__,
             "scripts/start_oss120b_step_service.sh", "scripts/run_qwen30b_step_checks.py")
    return dict(model=MODEL, date=DATE, design=DOC, source=design.SOURCE_SHA, parallel=run.WORKERS,
                code={Path(f).name:sha(f) for f in files}, jobs=jobs)


def verify(out):
    value = read(out/"freeze.json")
    require(value == plan(), "Changed code, prompts, schedule or input")
    return value["jobs"]


def inspect(folder, job):
    rec = read(folder/"response.json")
    raw = read(folder/"raw.json")
    wire = read(folder/"request.json")
    msg = wire["request"]
    require(msg == job["request"] and digest(msg) == job["pin"] and
            wire["request_sha256"] == harmony.r.sha256_value(msg), "Different request")
    require(rec["http_status"] == 200 and rec["model_ids"] == [MODEL] and raw["model"] == MODEL
            and len(raw["choices"]) == 1 and rec["raw_sse_sha256"] == sha(folder/"raw.json"),
            "Model or envelope drift")
    u = raw["usage"]
    require(len(raw["prompt_token_ids"]) == u["prompt_tokens"] and
            0 < u["completion_tokens"] == len(raw["choices"][0]["token_ids"]) <= msg["max_tokens"]
            and u["total_tokens"] == u["completion_tokens"] + u["prompt_tokens"], "Usage mismatch")
    card = note = failure = None
    if rec.get("error"):
        require(raw["choices"][0]["finish_reason"] == "length" or
                any(s in rec["error"] for s in ("Incomplete model output", "Missing final message",
                    "No authoritative final/tool termination", "Incomplete Harmony message")),
                "Unknown transport error")
        failure = rec["error"]
    else:
        try:
            card, note = design.parse(rec["content"])
        except ValueError as exc:
            failure = str(exc)
    return dict(key=job["key"], arm=job["arm"], card=card, note=note, failure=failure, usage=u,
                prompt=digest(raw["prompt_token_ids"]), files={n:sha(folder/n) for n in
                         ("raw.json","response.json","request.json","visible.json","endpoint.json")})


def single(out, job, url, client, tok):
    path = out/"calls"/job["pin"]
    path.mkdir(parents=True, exist_ok=True)
    req = job["request"]
    require(url in run.model.URLS and not (out/"STOP").exists(), "Endpoint or stop")
    write(path/"endpoint.json", url)
    if not (path/"request.json").exists():
        try:
            harmony.chat_response(client, endpoint=url+"/chat/completions", model=MODEL,
                                  messages=req["messages"], max_tokens=req["max_tokens"], timeout=1200,
                                  raw_path=path/"raw.json", response_path=path/"response.json",
                                  request_path=path/"request.json")
        except Exception:
            if not (path/"raw.json").is_file() or not (path/"response.json").is_file():
                raise
    raw = read(path/"raw.json")
    binding = run.transport.validate_effective_input(raw, tok, DATE)
    text = tok.decode(raw["prompt_token_ids"], skip_special_tokens=False)
    require(all(text.count(m["content"]) == 1 for m in req["messages"]), "Lost or repeated input")
    require(text.count("<|start|>user<|message|>") == 1, "Unexpected user history")
    write(path/"visible.json", dict(binding=binding, actual=text))
    write(path/"result.json", inspect(path, job))


def replay(out, jobs):
    results = []
    for job in jobs:
        folder = out/"calls"/job["pin"]
        visible = read(folder/"visible.json")
        result = inspect(folder, job)
        require(read(folder/"result.json") == result and read(folder/"endpoint.json") in run.model.URLS
                and result["prompt"] == visible["binding"]["sha256"]
                and f"Current date: {DATE}" in visible["binding"]["system_header"]
                and all(m["content"] in visible["actual"] for m in job["request"]["messages"]),
                "Replay failed")
        results.append(result)
    seal = dict(freeze=sha(out/"freeze.json"), results=digest(results), calls=len(results),
                failures=sum(bool(v["failure"]) for v in results),
                abstained=sum(not v["failure"] and v["card"] is None for v in results))
    write(out/"answers.json", results)
    write(out/"sealed.json", seal)
    print(seal, flush=True)


def execute(out, folder, on13, sig, jobs):
    import httpx
    todo = [j for j in jobs if not (out/"calls"/j["pin"]/"result.json").exists()]
    for j in todo:
        p = out/"calls"/j["pin"]
        if (p/"request.json").exists():
            require((p/"raw.json").exists() and (p/"response.json").exists(), "Inspect interrupted call")
    n = len(jobs)-len(todo)
    if todo:
        model, service = runtime.service(folder, on13, out/"STOP", sig, parallel=True)
        tok = run.Tokenizer(model)
        with service as url, httpx.Client(trust_env=False) as client, ThreadPoolExecutor(run.WORKERS) as pool:
            for start in range(0, len(todo), run.WORKERS):
                futures = [pool.submit(single, out, j, url, client, tok)
                           for j in todo[start:start+run.WORKERS]]
                for result in as_completed(futures):
                    result.result()
                    n += 1
                    atomic(out/"progress.json", dict(done=n, total=len(jobs), unix=time.time()))
                    print(n, "of", len(jobs), flush=True)
        receipt = read(folder/"release.json")
        require(not receipt["owned_gpu_pids"] and not receipt["session_workers"] and
                not any(receipt["gauges"].values()), "Release incomplete")
    require(sig == sha(out/"freeze.json"), "Changed plan")
    replay(out, jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","verify","run","confirm","replay"))
    parser.add_argument("--attempt",type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        require(sha("experiments/distill24/README.md") == DOC, "Wrong protocol")
        write(LOCAL/"freeze.json", plan())
        print(sha(LOCAL/"freeze.json"))
        return
    if args.action == "replay":
        require((LOCAL/"sealed.json").is_file() and (LOCAL/"answers.json").is_file(), "Incomplete")
        return replay(LOCAL, verify(LOCAL))
    parent, on13, guard = run.model.host()
    out = parent.parent/STUDY
    jobs = verify(out)
    sig = sha(out/"freeze.json")
    if args.action == "verify":
        print(out, sig, len(jobs))
        return
    run.runner.detached(out, args.attempt, sig, lambda f:execute(out,f,on13,sig,jobs),
                        args.action=="confirm",check_host=guard)


if __name__ == "__main__":
    main()

"""Node14 only. Isolate labels from inference and checkpoint each actual response."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import bound_dimension as bound, inner_dimension as inner
from scripts import prepare_dimension_execution as prep
from scripts import run_solver_transfer as s
from scripts import serve_frozen_bm25 as node
from scripts.run_qwen30b_step_checks import validate_effective_input

host, vr, require = s.host, s.vr, s.require
ROOT = host.HOT / "results/dimension_execution"
SHA = "4a581bd2c8cd857cc993269914d74e2af2fbd7404842d9df5d9613f99dccb993"


def inputs():
    require(vr.sha(ROOT/"manifest.json") == SHA, "Changed manifest")
    manifest = vr.read(ROOT/"manifest.json")
    jobs = {k:v for k,v in vr.read(ROOT/"requests.json").items() if int(k.split("-")[1]) in prep.PILOT}
    require(len(jobs)==82 and all(vr.digest(v)==manifest["jobs"][k] for k,v in jobs.items())
            and vr.sha(prep.PROMPTS/"execute.txt")==manifest["executor"], "Input drift")
    return jobs


def root_for(key):
    if key.startswith("inner-"):
        return ROOT/"inner"
    return ROOT/"bound" if key.split("-")[0] in bound.SCOPES else ROOT


def raw(key):
    return root_for(key)/"raw"/(key+".json")


def decode(data):
    c = data["choices"][0]
    require(c["finish_reason"]=="stop", "Truncated")
    return json.loads(c["message"]["content"])


def validate(key, msgs, data):
    if key.startswith("inner-"):
        inner.rows(msgs,data)
        return []
    if key.split("-")[0] in bound.SCOPES:
        bound.rows(msgs,data)
        return []
    obj = decode(data)
    if key.startswith(("plan-", "block-")):
        return prep.execution_batches(msgs, obj)
    if key.startswith("exec-"):
        prep.check_returns(msgs, obj)
    else:
        ids = json.loads(msgs[1]["content"]).get("assigned_ids")
        if ids:
            require(sorted(x["id"] for x in obj["checks"])==sorted(ids), "Missing assigned checks")
        require(isinstance(obj["checks"], list), "Missing checks")
    return []


def run(folder, stage, gpu, sig):
    host.set_environment()
    from transformers import AutoTokenizer
    jobs = inputs()
    if stage.startswith(("bound-","inner-")):
        paper = stage.split("-")[1]
        require(paper in ("8","16","20"), "Wrong paper")
        module = inner if stage.startswith("inner-") else bound
        panel = module.build(jobs)
        if module is inner:
            require(vr.digest(panel)==inner.FROZEN,"Changed operator panel")
        jobs = {k:v for k,v in panel.items() if k.split("-")[1]==paper}
        vr.atomic(folder/"inputs.json",{k:vr.digest(v) for k,v in jobs.items()})
    elif stage == "located":
        jobs = {k:v for k,v in jobs.items() if k.startswith("located-")}
    else:
        require(stage in ("8","16","20"), "Wrong paper")
        jobs = {k:v for k,v in jobs.items() if k.split("-")[1]==stage and not k.startswith("located-")}
    tok = AutoTokenizer.from_pretrained(host.HOT/"models/gpt-oss-120b", local_files_only=True)
    def fits(msgs):
        require(sum(len(tok.encode(m["content"])) for m in msgs)+17408 < 131072, "Overflow")
    for msgs in jobs.values():
        fits(msgs)
    model = vr.read(host.OUT/"plan.json")["configuration"]["model"]
    require(model.endswith("/gpt-oss-120b"), "Wrong model")
    port = 18860+gpu
    original = host.service_script

    def launcher(cfg):
        script, paths = original(cfg)
        require(script.count("18083")==2, "Launcher changed")
        return script.replace("18083",str(port)), paths

    with (patch.object(host,"PORT",port), patch.object(host,"service_script",launcher),
          node.service(folder,gpu,ROOT/"STOP",sig) as url, httpx.Client(trust_env=False,timeout=3600) as client):
        def call(item):
            key, msgs = item
            fits(msgs)
            body = dict(model=model,messages=msgs,temperature=0,top_p=1,max_tokens=16384,
                        stream=False,return_token_ids=True,reasoning_effort="medium")
            path = raw(key)
            if not path.exists():
                require(not (ROOT/"STOP").exists(), "Stopped")
                temp = folder/path.name
                vr.atomic(temp,dict(request=body))
                start = time.time()
                response = client.post(url+"/chat/completions",json=body)
                if response.is_error:
                    temp.with_suffix(".error").write_text(response.text)
                response.raise_for_status()
                data = response.json()
                vr.atomic(temp,dict(request=body,response=data,seconds=time.time()-start,gpu=gpu))
                require(data["model"]==model, "Wrong weights")
                validate_effective_input(data,tok,node.CHECK_DATE)
                received = tok.decode(data["prompt_token_ids"],skip_special_tokens=False)
                require(all(m["content"] in received for m in msgs), "Incomplete input")
                path.parent.mkdir(parents=True,exist_ok=True)
                temp.rename(path)
            saved = vr.read(path)
            require(saved["request"]==body, "Checkpoint drift")
            try:
                batches = validate(key,msgs,saved["response"])
            except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,AssertionError) as exc:
                print(key,"INVALID",str(exc),flush=True)
                return {}
            print(key,"OK",len(batches),flush=True)
            return {f"exec-{key}-{j}":v for j,v in enumerate(batches)}

        with ThreadPoolExecutor(6) as pool:
            for types in [("located-","direct-","plan-"),("block-",),("all-","select-","inner-")]:
                initial = sorted(((k,v) for k,v in jobs.items() if k.startswith(types)),
                                 key=lambda pair:int(pair[0].split("-")[2]) if pair[0].startswith(("block-","all-","select-","inner-")) else 0)
                follow = {}
                for result in pool.map(call,initial):
                    follow.update(result)
                list(pool.map(call,follow.items()))


if __name__ == "__main__":
    stage, gpu, attempt, mode = sys.argv[1:]
    sig = vr.digest([stage,gpu,vr.sha(Path(__file__)),vr.sha(Path(prep.__file__)),vr.sha(Path(bound.__file__)),vr.sha(bound.PROMPT),vr.sha(Path(inner.__file__)),vr.sha(inner.PROMPT),SHA])
    s.detached(ROOT/stage,int(attempt),sig,lambda folder:run(folder,stage,int(gpu),sig),
               mode=="confirm",check_host=s.check_host)

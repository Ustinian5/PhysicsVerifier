"""Blind the registered sites before human review. Rebuild the task chain for scoring."""
import json
import secrets
import sys
from pathlib import Path

from scripts.run_dimension_execution import ROOT, inputs, prep, raw, require, s, validate, vr, decode


def collect(phase):
    labels = vr.read(ROOT/"offline_labels.json")
    require(vr.digest({int(k):v for k,v in labels.items()})==vr.read(ROOT/"manifest.json")["labels"], "Label drift")
    jobs = inputs()
    evidence, audit = {}, {}
    for paper in sorted(prep.PILOT):
        probes = labels[str(paper)]["probes"]
        ids = [x[k] for x in probes for k in ("target","control")]
        for stage in (["located"] if phase=="local" else ["direct","plan","block"]):
            for arm in ("title","body"):
                name = f"{stage}-{paper}-{arm}"
                keys = sorted([k for k in jobs if k.startswith(f"{stage}-{paper}-") and k.endswith(arm)],
                              key=lambda k:int(k.split("-")[2]) if stage=="block" else 0)
                rows = {str(i):[] for i in ids}
                record = dict(calls={},batches=0)
                audit[name] = record
                def read(k, msgs):
                    saved = vr.read(raw(k))
                    require(saved["request"]["messages"]==msgs, "Task mismatch")
                    data = saved["response"]
                    entry = dict(sha=vr.sha(raw(k)), usage=data["usage"], seconds=saved["seconds"])
                    record["calls"][k] = entry
                    try:
                        batches = validate(k,msgs,data)
                        return batches,decode(data)
                    except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,AssertionError) as exc:
                        entry["invalid"] = str(exc)
                        return [],{}
                for key in keys:
                    batches, obj = read(key,jobs[key])
                    if not obj and stage in ("plan","block"):
                        # Diagnostic only. Never submit a rejected plan to the executor.
                        try:
                            rejected = decode(vr.read(raw(key))["response"])["plan"]
                            for row in rejected:
                                if str(row["id"]) in rows:
                                    for task in row["tasks"]:
                                        rows[str(row["id"])].append(dict(task=task,check=None,
                                                                         batch=None,rejected=True))
                        except (KeyError,ValueError,TypeError,RuntimeError,AttributeError):
                            pass
                    for x in obj.get("checks",[]):
                        if str(x["id"]) in rows:
                            rows[str(x["id"])].append(dict(check=x,batch=0))
                    for j,msgs in enumerate(batches):
                        record["batches"] += 1
                        _, reply = read(f"exec-{key}-{j}",msgs)
                        checks = {x["task_id"]:x for x in reply.get("checks",[])}
                        for task in json.loads(msgs[1]["content"])["tasks"]:
                            if str(task["id"]) in rows:
                                rows[str(task["id"])].append(dict(task=task,check=checks.get(task["task_id"]),
                                                                  batch=record["batches"]))
                evidence[name] = dict(paper=paper,rows=rows)
    return evidence,audit


def process(phase,action):
    evidence,audit = collect(phase)
    out = ROOT/phase
    out.mkdir(exist_ok=True)
    if action=="blind":
        names = list(evidence)
        secrets.SystemRandom().shuffle(names)
        key = {str(j):name for j,name in enumerate(names)}
        require(not (out/"key.json").exists(), "Already blinded")
        vr.atomic(out/"key.json",key)
        vr.atomic(out/"audit.json",audit)
        vr.atomic(out/"blind.json",{i:evidence[n] for i,n in key.items()})
        return
    key = vr.read(out/"key.json")
    require(action=="score" and audit==vr.read(out/"audit.json") and
            {i:evidence[n] for i,n in key.items()}==vr.read(out/"blind.json"), "Review drift")
    grades = vr.read(out/"grades.json")
    require(grades.keys()==key.keys(), "Incomplete review")
    labels = vr.read(ROOT/"offline_labels.json")
    results = {}
    for i,name in key.items():
        stage,p,arm = name.split("-")
        cap = min(audit[f"{stage}-{p}-{a}"]["batches"] for a in ("title","body"))
        calls = audit[name]["calls"]
        r = dict(calls=len(calls),invalid=sum("invalid" in x for x in calls.values()),
                 batches=audit[name]["batches"],prefix=cap,seconds=sum(x["seconds"] for x in calls.values()),
                 **{k:sum(x["usage"][k] for x in calls.values()) for k in ("prompt_tokens","completion_tokens")})
        results[name]=r
        rows = evidence[name]["rows"]
        require(rows.keys()==grades[i].keys(),"Missing grade")
        for probe in labels[p]["probes"]:
            for kind in ("target","control"):
                site = str(probe[kind])
                g = grades[i][site]
                require(len(g)==len(rows[site]) and set(g)<=set("-LHF"),"Invalid review")
                flags = set()
                for mark,x in zip(g,rows[site]):
                    if mark=="-":
                        continue
                    if x.get("rejected"):
                        require(mark=="L", "Rejected plans cannot score")
                        flags.add("rejected_"+kind)
                        continue
                    flags.add("located_"+kind)
                    if mark in "HF":
                        require(x["check"] and x["check"]["verdict"]=="incompatible" and
                                (mark=="H")== (kind=="target"), "Invalid hit")
                        flags.add("hit" if mark=="H" else "fp")
                        if x["batch"]<=cap:
                            flags.add("prefix_hit" if mark=="H" else "prefix_fp")
                for flag in sorted(flags):
                    r.setdefault(flag,[]).append(int(site))
    vr.atomic(out/"result.json",results)


if __name__=="__main__":
    phase,action,attempt,mode=sys.argv[1:]
    require(phase in ("local","main") and action in ("blind","score"),"Bad operation")
    sig=vr.digest([phase,action,vr.sha(Path(__file__))])
    s.detached(ROOT/(phase+"-"+action),int(attempt),sig,lambda folder:process(phase,action),
               mode=="confirm",check_host=s.check_host)

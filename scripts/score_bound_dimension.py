"""Freeze randomized, arm-hidden probe records and score reviewed comparisons."""
import json
import secrets
import sys
from pathlib import Path

from scripts.run_dimension_execution import ROOT, bound, inputs, prep, raw, require, s, vr

OUT = ROOT/"bound"
FROZEN = "524cc1b804c5ce6baba5cb402c79244139ccbedf92a748ee38a47627f6dc3736"


def collect():
    jobs = bound.build(inputs())
    require(vr.digest(jobs)==FROZEN, "Bound input drift")
    labels = vr.read(ROOT/"offline_labels.json")
    require(vr.digest({int(k):v for k,v in labels.items()})==vr.read(ROOT/"manifest.json")["labels"],
            "Label drift")
    audit, evidence, kinds = {}, {}, {}
    for key,msgs in jobs.items():
        scope,p,block,arm = key.split("-")
        group = f"{scope}-{arm}"
        saved = vr.read(raw(key))
        require(saved["request"]["messages"]==msgs, "Request drift")
        data = saved["response"]
        valid = bound.rows(msgs,data)
        focus = json.loads(msgs[1]["content"])["focus"]
        audit[key] = dict(sha=vr.sha(raw(key)), usage=data["usage"], seconds=saved["seconds"],
                          returned=len(valid), assigned=len(focus), finish=data["choices"][0]["finish_reason"])
        marked = {q[k]:k for q in labels[p]["probes"] for k in ("target","control")}
        for item in focus.values():
            i = item["id"]
            if i in marked:
                site = f"{p}.{i}"
                kinds[site] = marked[i]
                evidence[f"{group}/{site}"] = dict(site=site,text=item["text"],row=valid.get(i))
    require(len(evidence)==40 and len(audit)==128, "Panel changed")
    return audit,evidence,kinds


def process(action):
    audit,evidence,kinds = collect()
    if action=="blind":
        names = list(evidence)
        secrets.SystemRandom().shuffle(names)
        key = {str(i):name for i,name in enumerate(names)}
        require(not (OUT/"key.json").exists(), "Already blinded")
        vr.atomic(OUT/"audit.json",audit)
        vr.atomic(OUT/"key.json",key)
        vr.atomic(OUT/"blind.json",{i:evidence[n] for i,n in key.items()})
        return
    key = vr.read(OUT/"key.json")
    grades = vr.read(OUT/"grades.json")
    require(action=="score" and grades.keys()==key.keys() and set(key.values())==evidence.keys()
            and audit==vr.read(OUT/"audit.json") and
            {i:evidence[n] for i,n in key.items()}==vr.read(OUT/"blind.json"), "Review drift")
    result = {}
    for i,name in key.items():
        group,site = name.split("/")
        r = result.setdefault(group,dict(target=[],control=[],hit=[],fp=[]))
        mark = grades[i]
        require(mark in ("-","L","H","F"), "Bad grade")
        if mark=="-":
            continue
        row = evidence[name]["row"]
        require(row and row["verdict"]!="SKIP","No evidence")
        r[kinds[site]].append(site)
        if mark in ("H","F"):
            require(row["verdict"]=="BAD" and (mark=="H")==(kinds[site]=="target"),"Wrong judgment")
            r["hit" if mark=="H" else "fp"].append(site)
    for group,r in result.items():
        scope,arm = group.split("-")
        calls = [v for k,v in audit.items() if k.startswith(scope+"-") and k.endswith("-"+arm)]
        require(len(calls)==32,"Unmatched calls")
        r.update(calls=len(calls),returned=sum(x["returned"] for x in calls),
                 assigned=sum(x["assigned"] for x in calls),
                 **{k:sum(x["usage"][k] for x in calls) for k in ("prompt_tokens","completion_tokens")})
    vr.atomic(OUT/"result.json",result)


if __name__=="__main__":
    action,attempt,mode=sys.argv[1:]
    sig=vr.digest([action,vr.sha(Path(__file__)),vr.sha(Path(bound.__file__)),FROZEN])
    s.detached(OUT/action,int(attempt),sig,lambda folder:process(action),
               mode=="confirm",check_host=s.check_host)

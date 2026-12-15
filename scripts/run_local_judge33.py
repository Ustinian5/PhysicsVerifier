"""Paired local 120B replay on the same frozen diagnoses. GPU runners serve loopback only."""
import argparse
from functools import partial
from pathlib import Path
import time

from rule_framework import step_match_lines as lines, step_match
from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import run_auto_position33 as model, run_step_line_judge as backend, step_judge_release

NAME = "local_judge33_20261216"
PROTOCOL = "paired_fixed33_20261216_v1"
ARMS = ("plain", "empty", "rules", "generic", "locations", "linked", "U", "V")
METHODS = ("base", "detailed")
SEED = 20261216
require = model.require
write = model.base.transport.immutable


def messages(row, job, cards=None):
    if cards is not None:
        enhanced = []
        for r in row["roots"]:
            extra=cards[r["root_id"]]
            enhanced.append(dict(r, grading_supplement=extra) if extra is not None else r)
        row=dict(row, roots=enhanced)
    d = job["diagnosis"]
    return lines.messages(row,dict(message=d['message'],evidence=dict(quote=d['quote'])))


def jobs(rows,panel,cards):
    for j,k in enumerate(sorted(panel["jobs"],key=lambda k:digest([SEED,k]))):
        spec=panel["jobs"][k]
        row=rows[spec["i"]-1]
        for arm in (METHODS if j%2==0 else METHODS[::-1]):
            msg=messages(row,spec,cards[row["id"]] if arm=="detailed" else None)
            key=digest([row["id"],msg])
            if arm=="base":
                require(key==spec["base"],"Base request changed")
            yield k,arm,row,msg,key


def schedule(rows,panel,cards):
    keys=[[k,a,h] for k,a,_,_,h in jobs(rows,panel,cards)]
    require(len(keys)==594 and len({h for k,a,h in keys})==594,"Incomplete or duplicated schedule")
    require(len(panel["groups"])==264 and sum(len(g["keys"]) for g in panel["groups"])==327,
            "Wrong number of publications")
    require(len(rows)==33 and sum(len(r["roots"]) for r in rows)==127 and
            {r["id"] for r in rows}==set(cards),"Wrong frozen panel")
    return keys


def plan(rows,panel,cards):
    cfg=backend.contract()
    require(digest(cfg)==model.direct.JUDGE, "Judge code changed")
    return dict(version=PROTOCOL, model=cfg, rows=digest(rows), panel=digest(panel), cards=digest(cards),
                execution=sha(__file__), schedule=schedule(rows,panel,cards), seed=SEED,
                study=dict(bootstrap=10000,unit="paper",metric="valid_exact_root_set",
                           all_published=True,primary="judge1",replication="judge2",
                           max_positive_drop=.03,noninferiority=.03,max_f1_gap=.015,max_gain_gap=.02,
                           contrasts=[["V","U"],["linked","rules"]]))


def verify(out):
    inputs=tuple(read(out/n) for n in ("labels.json","panel.json","cards.json"))
    require(read(out/"freeze.json")==plan(*inputs),"Different inputs or server contract")
    return inputs


def fallback(why):
    return dict(location_status="content_failure",reason=why,span=None,
                effective_decision=dict(disposition="unclear",root_ids=[],source_quote="",
                                        rationale="No usable first-round judgment."))


def grade(rows,panel,decisions):
    require(decisions.keys()==panel['jobs'].keys(),"Missing or extra ratings")
    details={a:[] for a in ARMS}
    counts={a:[] for a in ARMS}
    for g in panel["groups"]:
        row=rows[g['i']-1]
        keys=g['keys']
        ds=[decisions[k] for k in keys]
        record=dict(status=g['status'],failed=g['failed'],diagnostics=[])
        for k in keys:
            job=panel['jobs'][k]
            require(job['i']==g['i'],"Different submission")
            item=job['diagnosis']
            record['diagnostics'].append(dict(message=item['message'],evidence=dict(quote=item['quote'])))
        details[g['arm']].append(lines.original.score_row(row,record,[d["effective_decision"] for d in ds],
                                                         [d['span'] for d in ds]))
        counts[g['arm']].extend(ds)
    require(all([d["id"] for d in arr]==[r['id'] for r in rows] for arr in details.values()),"Lost paper")
    totals={a:step_match.summarize(arr) for a,arr in details.items()}
    report=step_judge_release.assess(dict(protocol=lines.VERSION,coverage=dict(
        evaluated_questions=len(rows),evaluated_active_roots=sum(len(r['gt']) for r in rows)),
        first_pass={a:backend.counts(v) for a,v in counts.items()},provisional_scores=totals,
        recorded_tasks={a:len(v) for a,v in details.items()}))
    return dict(totals=totals,release=report,details=details)


def complete(out,rows,panel,values):
    graded={a:grade(rows,panel,d) for a,d in values.items()}
    write(out/'values.json',values)
    write(out/'graded.json',graded)
    report=dict(freeze=sha(out/'freeze.json'),values=digest(values),graded=digest(graded),
                totals={a:v["totals"] for a,v in graded.items()})
    write(out/'readout.json',report)
    return report


def measure(out, inputs, endpoint, tokenizer=None, client=None):
    rows,panel,cards=inputs
    cfg=backend.contract()
    online=client is not None
    values={a:{} for a in METHODS}
    if online:
        sizes=[]
        for _,_,_,msg,_ in jobs(*inputs):
            text=tokenizer.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,reasoning_effort='medium')
            sizes.append(len(tokenizer.encode(text,add_special_tokens=False)))
        require(max(sizes)+cfg["max_tokens"]<=cfg['limits']['context_window'],"Input would truncate")
        write(out/'lengths.json',sizes)
    for j,(k,a,row,msg,h) in enumerate(jobs(*inputs),1):
        require(not (out/'STOP').exists(),"Execution stopped")
        folder=out/'judgments'/h
        if online:
            backend.request(out,h,row,msg,cfg,endpoint,client,tokenizer)
        route=read(folder/'transport.json')["api_base"]
        require(route in model.URLS,"Not an approved local endpoint")
        saved=model.receipt(folder,msg,partial(lines.validate,row),dict(cfg,api_base=route),cfg["max_tokens"])
        values[a][k]=saved["value"] if saved["status"]=="complete" else fallback(saved["reason"])
        if online:
            atomic(out/'progress.json',dict(completed=j,total=594,unix=time.time()))
            if j%10==0 or j in (1,594):
                print(j,"/ 594",flush=True)
    return complete(out,rows,panel,values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["verify","run","confirm","replay","score","confirm-score"])
    p.add_argument("--attempt",type=int,default=1)
    args=p.parse_args()
    parent,on13,check=model.host()
    out=parent.parent/NAME
    data=verify(out)
    if args.action=="verify":
        if on13:
            model.runner.node.launcher()
        print(sha(out/'freeze.json'))
    elif args.action in ('score','confirm-score'):
        from scripts import score_local_judge33 as calc
        folder=out/'comparison'
        folder.mkdir(exist_ok=True)
        signature=digest([sha(out/'freeze.json'),sha(out/'codex.json'),sha(out/'readout.json'),sha(calc.__file__)])
        model.runner.detached(folder,args.attempt,signature,lambda f:calc.run(out),args.action=='confirm-score',
                              check_host=check)
    else:
        model.runner.serve_batch(args,out,lambda *a:measure(out,data,*a),on13,check)


if __name__=="__main__":
    main()

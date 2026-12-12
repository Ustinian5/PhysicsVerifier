"""Publish completed solver shards and build the outcome-blind Codex grading batch."""
import argparse
import os
from pathlib import Path
import shutil
import socket
import time
from unittest.mock import patch

from scripts import rerun_same_question_solver as same
from scripts import run_paired_candidate_solver as matched

solver, trial, vr, require = matched.solver, matched.trial, matched.vr, matched.require
SHARED = Path("/slow_share2/huhengyuan/physicsverifier_results/solver_paired_candidates_1212/shard0")
PAIR_PLAN = "77992227af33691fddee39361632f577ef2186537557137640c9d50319697fdd"


def wait(root, condition):
    while not condition():
        require(not (root/"STOP").exists(), "Requested stop")
        time.sleep(20)


def finished(shard):
    return all((shard/n).is_file() for n in ("blind.json","mapping.json","plan.json")) and any(
               vr.read(p)["code"]==0 for p in (shard/"attempts").glob("*/exit.json"))


def copy_frozen(src, dst, fingerprint):
    require(vr.sha(src)==fingerprint,"Source shard file changed")
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        temp=dst.with_name(dst.name+".copy."+str(os.getpid()))
        try:
            shutil.copyfile(src,temp)
            require(vr.sha(temp)==fingerprint, "Incomplete transfer")
            os.replace(temp,dst)
        finally:
            temp.unlink(missing_ok=True)
    require(vr.sha(dst)==fingerprint,"Inconsistent existing shard file")


def export(root):
    shard=root/"shard0"
    wait(root,lambda:finished(shard))
    require(vr.sha(root/"plan.json")==PAIR_PLAN,"Wrong source plan")
    plan=vr.read(root/"plan.json")
    local=trial.shard_plan(plan,0)
    require(vr.read(shard/"plan.json")==local,"Wrong source shard")
    jobs=matched.old.jobs(local,matched.ARMS)
    keys=vr.read(shard/"mapping.json")
    require(set(keys.values())==set(jobs) and set(keys)=={b["id"] for b in vr.read(shard/"blind.json")},
            "Incomplete source shard")
    files={n:vr.sha(shard/n) for n in ("blind.json","mapping.json","plan.json")}
    for key,body in jobs.items():
        n="raw/"+key+".json"
        receipt=vr.read(shard/n)
        require(receipt["request"]==body and receipt["response"]["model"]==solver.MODEL,"Unbound source answer")
        files[n]=vr.sha(shard/n)
    for name,fingerprint in files.items():
        copy_frozen(shard/name,SHARED/name,fingerprint)
    matched.old.save(SHARED/"transfer.json",dict(plan=PAIR_PLAN,files=files,node="node13",
                     exit_receipts=[vr.sha(p) for p in sorted((shard/"attempts").glob("*/exit.json"))]))


def prepare_grading(root,plan):
    old=matched.tree.ROOT
    previous=vr.read(old/"plan.json")
    require(all(previous[k]==plan[k] for k in ("judge","rubric","seeds")),"Different historical grading terms")
    marks=matched.rag.first.replay(old,previous,matched.ARMS)
    labels=vr.read(root/"mapping.json")
    blind=vr.read(root/"blind.json")
    preserved={}
    fresh=[]
    for item in blind:
        key=labels[item["id"]]
        if key in plan["reuse"]:
            require(vr.sha(old/"raw"/(key+".json"))==vr.sha(root/"raw"/(key+".json"))==plan["reuse"][key]
                    and vr.read(root/"raw"/(key+".json"))["response"]["choices"][0]["message"]["content"]==item["answer"],
                    "Historical grade does not bind to this exact answer")
            preserved[item["id"]]=marks[key]
        else:
            fresh.append(item)
    require(len(preserved)==len(plan["reuse"]) and len(preserved)+len(fresh)==198,"Incomplete grading packet")
    matched.old.save(root/"judge_new_answers.json",fresh)
    matched.old.save(root/"reused_grades.json",dict(blind=vr.sha(root/"blind.json"),
        previous_blind=vr.sha(old/"blind.json"),previous_grades=vr.sha(old/"grades.json"),marks=preserved))


def collect(root, paired):
    if paired:
        require(vr.sha(root/"plan.json")==PAIR_PLAN,"Wrong destination plan")
        wait(root,lambda:(SHARED/"transfer.json").is_file() and finished(root/"shard1"))
        receipt=vr.read(SHARED/"transfer.json")
        require(receipt["plan"]==PAIR_PLAN and receipt["node"]=="node13","Cross-node plan changed")
        for n,sha in receipt["files"].items():
            require(n in {"plan.json","blind.json","mapping.json"} or
                    (Path(n).parts[:1]==("raw",) and len(Path(n).parts)==2
                     and Path(n).suffix==".json"),"Invalid shard file")
            copy_frozen(SHARED/n,root/"shard0"/n,sha)
        matched.old.save(root/"transfer_receipt.json",receipt)
    else:
        wait(root,lambda:all(finished(root/f"shard{s}") for s in (0,1)))
    plan=vr.read(root/"plan.json")
    arms,jobs=(matched.ARMS,matched.old.jobs) if paired else (same.ARMS,same.jobs)
    with patch.multiple(trial,OUT=root,ARMS=arms),patch.object(solver,"jobs",jobs):
        trial.collect(plan)
    if paired:
        prepare_grading(root,plan)


def merge_grades(root):
    local=vr.read(root/"judge_new_answers.json")
    new=vr.read(root/"new_grades.json")
    existing=vr.read(root/"reused_grades.json")
    plan=vr.read(root/"plan.json")
    require(vr.sha(root/"judge_new_answers.json")==new["blind"] and all(new[k]==plan[k] for k in ("judge","rubric"))
            and set(new["marks"])=={v["id"] for v in local} and all(type(m) is bool for m in new["marks"].values())
            and existing["blind"]==vr.sha(root/"blind.json") and not (existing["marks"].keys()&new["marks"].keys()),
            "Wrong Codex grading batch")
    marks=dict(existing["marks"],**new["marks"])
    require(len(marks)==198,"Incomplete final panel")
    matched.old.save(root/"grades.json",dict(blind=existing["blind"],judge=plan["judge"],rubric=plan["rubric"],marks=marks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("export33","collect33","collect9","merge33"))
    p.add_argument("--attempt",type=int,default=1)
    p.add_argument("--confirm",action="store_true")
    args=p.parse_args()
    root=matched.sources.OUT if args.stage!="collect9" else same.ROOT
    if args.stage=="export33":
        require(socket.gethostname().split(".")[0]=="node13","Only the node13 shard needs export")
        matched.rag.configure_node()
        root=matched.rag.ROOT.parent/root.name
    solver.check_host()
    signature=vr.digest([vr.sha(Path(__file__)),args.stage,vr.sha(root/"plan.json"),
                         vr.sha(root/"new_grades.json") if args.stage=="merge33" else None])
    def work(_folder):
        if args.stage=="export33":
            return export(root)
        if args.stage=="merge33":
            return merge_grades(root)
        collect(root,args.stage=="collect33")
    solver.detached(root/args.stage,args.attempt,signature,work,args.confirm,check_host=solver.check_host)

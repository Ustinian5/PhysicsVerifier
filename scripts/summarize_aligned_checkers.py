"""Compare the complete-delivery arms with paired resampling at the historical problem-family level."""
import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts import queue_aligned_historical_checks as queue
from scripts import timed_retrieval_cohort as registry
from scripts import run_final_exam_reference as source
from scripts.audit_final_answer_metrics import measure

h, run, vr, require = queue.h, queue.run, queue.vr, queue.require
OUT = run.materials.OUT
GROUPS = ("pure", *run.ARMS)
REPLICATES = 32768
SEED = 20261212


def freeze():
    release = registry.original.RESULTS / registry.FAMILIES
    require(vr.sha(release) == registry.FAMILIES_SHA, "Historical family registry changed")
    registered = {k:g["id"] for g in vr.read(release)["components"] for k in g["members"]}
    inventory = registry.original.RESULTS/"source_question_inventory.json"
    stems = defaultdict(set)
    for row in vr.read(inventory)["questions"]:
        if row["id"] in registered:
            stems[source.question_key(row["question"])].add(registered[row["id"]])
    groups = {}
    for task,root in (("step",h.OLD_STEP), ("final",h.OLD_FINAL)):
        inputs = run.rows(task, vr.read(root/"plan.json")["configuration"])[1][1]
        parent, guard = {}, run.materials.FamilyScreen(inputs)
        def root_of(x):
            while x != parent.setdefault(x,x):
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        rows = {r["id"]:r for r in inputs}
        for sid,r in rows.items():
            keys = {sid} | {"registry_"+g for g in stems.get(source.question_key(r["question"]), set())}
            if sid in registered:
                keys.add("registry_"+registered[sid])
            keys.update(g["heldout_id"] for g in guard.matches(dict(id=sid,question=r["question"]))
                        if g["heldout_id"] in rows)
            for key in sorted(keys):
                a, b = sorted([root_of(sid),root_of(key)])
                parent[b] = a
        members = defaultdict(list)
        for sid in rows:
            members[root_of(sid)].append(sid)
        groups[task] = {sid:vr.digest(sorted(f)) for f in members.values() for sid in f}
        require(len(groups[task]) == (99 if task == "step" else 467), "Missing question family")
    result = dict(family_registry=vr.sha(release), inventory=vr.sha(inventory),
        source_filter=vr.sha(OUT/"family.json"), families=groups, draws=REPLICATES, seed=SEED,
        contrasts="All six pairwise contrasts within each task, with Holm adjustment; all-published sensitivity for steps.",
        family_policy="Frozen source components, exact normalized stems, and registered within-panel stem screening.")
    run.save(OUT/"evaluation_families.json", result)
    return result


def family_totals(records, mapping):
    require(set(records) == set(mapping), "Registered evaluation rows differ")
    ordered = sorted(set(mapping.values()))
    buckets = {k:[0,0,0] for k in ordered}
    for sid,vals in records.items():
        for i,x in enumerate(vals):
            buckets[mapping[sid]][i] += x
    return np.array([buckets[k] for k in ordered], dtype=int)


def f1(total):
    hit, predicted, gold = np.moveaxis(total,-1,0)
    denom = predicted+gold
    return np.divide(2*hit,denom,out=np.zeros(np.shape(hit), dtype=float),where=denom!=0)


def paired(a,b):
    # Flip all rows of a family together. F1 is computed from micro counts after each flip.
    core, delta = a.sum(0), (b-a)
    diff = delta[np.any(delta!=0,axis=1)]
    observed = float(f1(b.sum(0))-f1(core))
    rng = np.random.default_rng(SEED)
    size = len(diff)
    extreme = draws = 0
    if size <= 15:
        masks = np.array(list(product([0,1],repeat=size)),dtype=int).reshape(2**size,size)
        blocks = [masks]
    else:
        blocks = (rng.integers(2,size=(512,size)) for _ in range(REPLICATES//512))
    for mask in blocks:
        swap = mask@diff
        values = f1(b.sum(0)-swap)-f1(core+swap)
        extreme += int((np.abs(values) >= abs(observed)-1e-12).sum())
        draws += len(values)
    p = extreme/draws if size<=15 else (extreme+1)/(draws+1)
    all_difference = []
    for _ in range(REPLICATES//256):
        samples = rng.integers(len(a),size=(256,len(a)))
        all_difference.extend(f1(b[samples].sum(1))-f1(a[samples].sum(1)))
    return dict(delta=observed,interval_95=np.quantile(all_difference,[.025,.975]).tolist(),
                two_sided_p=p,discordant_families=size,permutations=draws)


def summarize(task, families):
    records, scores, links = {}, {}, {}
    for arm in run.ARMS:
        out = h.BASE / f"aligned_{task}_{arm}_1212"
        file = out/"alignment_result.json"
        ack = vr.read(file)
        report = out/("paired_comparison.json" if task=="step" else "metrics.json")
        require(vr.sha(report) == ack["result"] and vr.sha(out/"plan.json") == ack["plan"], "Unreleased arm")
        links[arm] = vr.sha(file)
        if task=="step":
            new = h.pilot.amended.replay_step(out, include_details=True)
            details = new["details"]
            for group in ("pure",arm):
                current = {r["id"]:[r["hits"],r["locatable"],r["gt"],r["published"]] for r in details[group]}
                require(group not in records or records[group]==current, "Pure step predictions drift")
                records[group], scores[group] = current,new["scores"][group]
        else:
            labels = vr.read(h.OLD_FINAL/"labels_private.json")
            truth = {sid: labels[sid]["verdict"] for sid in families}
            for group in ("pure",arm):
                current = {}
                predictions = {}
                for sid in families:
                    raw = vr.read(out/"formal"/group/vr.digest(sid)[:24]/"result.json")
                    predictions[sid] = raw
                    is_positive = truth[sid] == "incorrect"
                    verdict = raw["value"]["verdict"] if raw["status"] == "complete" else None
                    called = verdict == "incorrect"
                    valid = verdict in ("correct", "incorrect")
                    current[sid] = [int(is_positive and called), int(called), int(is_positive),
                                    int(is_positive and valid)]
                require(group not in records or records[group]==current, "Pure final predictions drift")
                records[group], scores[group] = current,vr.read(report)["groups"][group]
                require(measure(truth, predictions) == scores[group], "Original final metrics changed")
    views = ("locatable","all_published") if task=="step" else ("original_binary_view","whole_cohort_view")
    comparisons = {}
    for view in views:
        totals = {}
        for group, row in records.items():
            predicted = 3 if view == "all_published" else 1
            positive = 3 if view == "original_binary_view" else 2
            totals[group] = family_totals({k:[v[0],v[predicted],v[positive]]
                                           for k,v in row.items()},families)
            expected = scores[group] if view=="locatable" else scores[group][view]
            require(abs(f1(totals[group].sum(0))-expected["f1"])<1e-12,"F1 differs from historical scorer")
        tests = {b+"__vs__"+a:paired(totals[a],totals[b]) for a,b in combinations(GROUPS,2)}
        floor = 0.0
        for i,k in enumerate(sorted(tests,key=lambda v:tests[v]["two_sided_p"])):
            floor = max(floor,min(1.0,tests[k]["two_sided_p"]*(len(tests)-i)))
            tests[k]["holm_p"] = floor
        comparisons[view] = tests
    result = dict(questions=len(families), independent_clusters=len(set(families.values())),
                  scores=scores, comparisons=comparisons, groups=links, families=vr.sha(OUT/"evaluation_families.json"))
    if task == "final":
        previous = OUT / "final_comparison.json"
        if previous.is_file():
            old = vr.read(previous)
            require(dict(result, comparisons={"whole_cohort_view": comparisons["whole_cohort_view"]}) == old,
                    "Previously published comparison changed")
            result["previous_release"] = vr.sha(previous)
        result["primary"] = "original_binary_view"
        run.save(OUT / "final_binary_comparison.json", result)
    else:
        run.save(OUT / "step_comparison.json", result)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","step","final"))
    p.add_argument("--attempt",type=int,default=1)
    p.add_argument("--confirm",action="store_true")
    args=p.parse_args()
    root=OUT/("comparison_final_binary" if args.stage == "final" else "comparison_"+args.stage)
    signature=vr.digest([args.stage,vr.sha(Path(__file__)),vr.sha(OUT/"family.json")])
    def work(_folder):
        spec=freeze()
        if args.stage!="freeze":
            ready=lambda:all((h.BASE/f"aligned_{args.stage}_{a}_1212"/"alignment_result.json").is_file() for a in run.ARMS)
            queue.wait_for(ready,root/"STOP",root/"progress.json","waiting_for_complete_scores")
            summarize(args.stage,spec["families"][args.stage])
    h.runtime.detached(root,args.attempt,signature,work,args.confirm)

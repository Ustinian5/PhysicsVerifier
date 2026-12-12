"""Run the fixed 33 questions with one native first-pass rule per matched source and author."""
import argparse
from functools import partial
from pathlib import Path
import shutil
import socket
import time
from unittest.mock import patch

from scripts import prepare_paired_tree_candidates as sources

tree, vr, require = sources.tree, sources.vr, sources.require
old, trial, solver, rag, ARMS = tree.old, tree.trial, tree.solver, tree.rag, tree.ARMS
SELECTION = Path("experiments/solver_transfer/paired_candidate_selection.json")


def prepare(out):
    source_file = out / "pairs.json"
    bank = vr.read(source_file)
    parent = vr.read(old.OUT / "plan.json")
    old_plan = vr.read(tree.ROOT / "plan.json")
    previous = vr.read(tree.ROOT / "review.json")
    require(vr.sha(old.OUT / "plan.json") == tree.PARENT and old_plan["prior"] == tree.PARENT
            and vr.sha(tree.ROOT / "review.json") == old_plan["review"]
            and bank["catalog"] == vr.sha(tree.current_catalog()), "Historical inputs changed")
    review = vr.read(SELECTION)
    rows = []
    for r, assignment in zip(parent["rows"], review, strict=True):
        sid = assignment["source"]
        require((r["index"], r["id"]) == (assignment["index"], assignment["target"])
                and sid != r["id"] and sid not in previous["excluded_examples"] and assignment["scope"],
                "Same-source selection or isolation failure")
        sample = bank["candidates"][sid]
        row = {k: r[k] for k in ("id", "index", "messages")}
        for arm in ARMS:
            row[arm] = sample[arm][assignment[arm]]
        rows.append(row)
    old.save(out / "review.json", dict(selection=review, bank=vr.sha(source_file),
             previous_exclusions=previous["excluded_examples"], original_file=vr.sha(SELECTION)))
    plan = dict(rows=rows, prior=tree.PARENT, review=vr.sha(out / "review.json"),
                **{k: parent[k] for k in ("seeds", "rubric", "judge")})
    jobs = old.jobs(plan, ARMS)
    prior_requests = old.jobs(old_plan, ARMS)
    previous_sources = {r["index"]: r for r in previous["rows"]}
    reuse = {}
    for key, body in jobs.items():
        idx, _, arm = key.split("-")
        if body != prior_requests[key] or previous_sources[int(idx)][arm]["sources"] != [review[int(idx)-1]["source"]]:
            continue
        file = tree.ROOT / "raw" / (key + ".json")
        raw = vr.read(file)
        require(raw["request"] == body and raw["response"]["model"] == solver.MODEL
                and raw["response"]["choices"][0]["finish_reason"] in ("stop", "length"), "Archived solver drift")
        reuse[key] = vr.sha(file)
    workload = {r["index"]: sum(k not in reuse for k in jobs if k.startswith(str(r["index"]) + "-"))
                for r in rows}
    order = sorted(rows, key=lambda r: (-workload[r["index"]], -len(r["messages"][-1]["content"])))
    plan.update(shards={str(i): [r["index"] for r in order[i::2]] for i in range(2)}, reuse=reuse)
    require(len(rows) == 33 and len(jobs) == 198 and old.jobs(plan, ("pure",)) == old.jobs(parent, ("pure",)),
            "Incorrect author panel")
    old.save(out / "plan.json", plan)
    for shard in (0, 1):
        raw_root = out / f"shard{shard}/raw"
        raw_root.mkdir(parents=True, exist_ok=True)
        for key in old.jobs(trial.shard_plan(plan, shard), ARMS).keys() & reuse.keys():
            dest = raw_root / (key + ".json")
            if not dest.exists():
                shutil.copyfile(tree.ROOT / "raw" / dest.name, dest)
            require(vr.sha(dest) == reuse[key], "Reuse digest changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "shard0", "shard1", "collect", "score"))
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--gpu", type=int, default=4)
    p.add_argument("--plan")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    out = sources.OUT
    if socket.gethostname().split(".")[0] == "node13":
        require(args.stage.startswith("shard"), "Only frozen solver generation supported on node13")
        rag.configure_node()
        out = rag.ROOT.parent / out.name
    solver.check_host()
    dest = out / args.stage
    fingerprint = vr.sha(SELECTION) if args.stage == "prepare" else vr.sha(out / "plan.json")
    require(args.stage == "prepare" or args.plan == fingerprint, "Wrong frozen solver plan")
    sig = vr.digest([fingerprint, args.stage, args.gpu, vr.sha(Path(__file__)),
                     vr.sha(out / "grades.json") if args.stage == "score" else None])

    def action(folder):
        if args.stage == "prepare":
            return prepare(out)
        plan = vr.read(out / "plan.json")
        if args.stage == "score":
            with patch.multiple(rag, ROOT=out, ARMS=ARMS):
                return rag.score(plan)
        with patch.multiple(trial, OUT=out, ARMS=ARMS), patch.object(solver, "jobs", old.jobs):
            if args.stage == "collect":
                return trial.collect(plan)
            shard = int(args.stage[-1])
            part = trial.shard_plan(plan, shard)
            old.save(dest / "plan.json", part)
            for key in old.jobs(part, ARMS).keys() & plan["reuse"].keys():
                require(vr.sha(dest / "raw" / (key + ".json")) == plan["reuse"][key], "Lost reusable response")
            port = 19371 + shard
            while True:
                require(not (dest / "STOP").exists(), "STOP requested")
                snapshot = solver.host.resources()
                card = [g for g in snapshot["gpus"] if int(g[0]) == args.gpu]
                require(len(card) == 1, "Assigned GPU is absent")
                if solver.host.idle_card(dict(snapshot, gpus=card)):
                    with patch.multiple(solver, PORT=port, URL=f"http://127.0.0.1:{port}",
                                        service=partial(solver.service, gpu_indices=[args.gpu])):
                        try:
                            solver.generate(folder, dest, ARMS, continuous=True)
                            return
                        except BlockingIOError:
                            if (folder / "deployment.json").exists():
                                raise
                vr.atomic(folder / "queue.json", dict(state="waiting_for_idle_gpu", gpu=args.gpu, unix=time.time()))
                time.sleep(30)

    solver.detached(dest, args.attempt, sig, action, args.confirm, check_host=solver.check_host)


if __name__ == "__main__":
    main()

"""Repeat only newly exposed treatment requests with the nine-question source note."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from scripts import rerun_same_question_solver as explicit
from scripts import run_original_expansion as previous

solver, trial, old = previous.solver, previous.trial, previous.old
vr, require, save = previous.vr, previous.require, previous.save
ROOT = previous.ROOT.parent / "solver_explicit_extension_1212"
CLOSURE = "83d22af1d324bb7aa9d024b58ea51a825fc22f6a254e43c34200226b818e3170"
FIRST_NINE = "f18e8f3f951f81340da09c7163e433d74d7f4f98ac3e89dc1c00ab4031ce1f26"
ARMS = explicit.ARMS


def jobs(plan, arms=ARMS):
    # Three questions lack a verified passage for both skill authors.
    requests = {}
    for row in plan["rows"]:
        available = [arm for arm in arms if arm in row]
        requests.update(explicit.jobs(dict(plan, rows=[row]), available))
    return requests


def prepare():
    base = previous.ROOT
    closure = vr.read(base / "closure.json")
    reg = vr.read(base / "registration.json")
    first = vr.read(explicit.ROOT / "result.json")
    parent = vr.read(explicit.ROOT / "plan.json")
    require(vr.sha(base / "closure.json") == CLOSURE
            and vr.sha(base / "registration.json") == closure["registration"]
            and vr.sha(base / "judge.json") == reg["judge"]
            and vr.sha(previous.RUBRIC) == reg["rubric"]
            and vr.sha(explicit.ROOT / "result.json") == FIRST_NINE
            and vr.sha(explicit.ROOT / "plan.json") == first["plan"]
            and parent["note"] == explicit.NOTE and parent["seeds"] == reg["seeds"]
            and [r["id"] for r in parent["rows"]] == reg["original"] == reg["ids"][:9],
            "Original treatments or judge changed")
    rows, routes = [], {}
    for batch, receipt in closure["batches"].items():
        folder = base / batch
        source = vr.read(folder / "plan.json")
        require(vr.sha(folder / "plan.json") == receipt["plan"]
                and vr.sha(folder / "grades.json") == receipt["grades"]
                and source["registration"] == closure["registration"]
                and all(source[k] == reg[k] for k in ("judge", "rubric", "seeds"))
                and vr.sha(folder / "skill_evidence.json") == source["skill_evidence"], batch)
        for row in source["rows"]:
            require(reg["ids"][row["index"] - 1] == row["id"], "Wrong question")
        rows.extend(source["rows"])
        routes[batch] = sorted(r["index"] for r in source["rows"])
    require(sorted(r["index"] for r in rows) == list(range(10, 38)), "Unpaired cohort")
    order = sorted(rows, key=lambda r: -sum(len(r.get(a, "")) for a in ARMS))
    plan = dict(rows=rows, note=explicit.NOTE, routes=routes, first_nine=FIRST_NINE,
                closure=CLOSURE, shards={str(i): [r["index"] for r in order[i::3]] for i in range(3)},
                **{k: reg[k] for k in ("seeds", "judge", "rubric")})
    before = old.jobs(plan, ARMS)
    after = jobs(plan)
    require(len(after) == 486 and before.keys() == after.keys(), "Treatment coverage drift")
    for key, req in before.items():
        prompt = req["messages"][-1]
        require(prompt["content"].count(explicit.OLD_NOTE) == 1, key)
        prompt["content"] = prompt["content"].replace(explicit.OLD_NOTE, explicit.NOTE)
        require(after[key] == req, "Only the source note may change")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "shard0", "shard1", "shard2", "collect"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    solver.check_host()
    directory = ROOT / args.stage
    signature = vr.digest([args.stage, CLOSURE, FIRST_NINE, vr.sha(Path(__file__)),
                           vr.sha(explicit.__file__), vr.sha(previous.__file__)])
    def action(folder):
        plan = prepare()
        if args.stage == "freeze":
            save(ROOT / "plan.json", plan)
            return
        require(vr.read(ROOT / "plan.json") == plan, "Changed extension")
        with patch.object(solver, "jobs", jobs), patch.multiple(trial, OUT=ROOT, ARMS=ARMS):
            if args.stage == "collect":
                trial.collect(plan)
                return
            shard = int(args.stage[-1])
            save(directory / "plan.json", trial.shard_plan(plan, shard))
            port = 19641 + shard

            def solve(gpu):
                with patch.multiple(solver, PORT=port, URL=f"http://127.0.0.1:{port}",
                                    service=partial(solver.service, gpu_indices=[gpu])):
                    solver.generate(folder, directory, ARMS, continuous=True)

            previous.run_on_idle_gpu(folder, directory, solve)

    solver.detached(directory, args.attempt, signature, action, args.confirm, check_host=solver.check_host)


if __name__ == "__main__":
    main()

"""Repeat the nine same-question solver treatments with the source identified explicitly."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import run_original_reference_rules as corrected

prior, solver, trial = corrected.prior, corrected.solver, corrected.trial
vr, require, old = corrected.vr, corrected.require, corrected.old
ROOT = corrected.ROOT.parent / "solver_original_explicit_1212"
ARMS = prior.ARMS[1:]
TREE_PLAN = "f377e160fa6b6e729b8799876638acfcf6d5e7b015598ec579b4ad3a816bd902"
NOTE = "The notes below were written earlier about this exact problem. Use them only if applicable."
OLD_NOTE = "Optional notes from a past problem. Use only if applicable."


def jobs(plan, arms=ARMS):
    requests = old.original_jobs(plan, arms)
    rows = {row["index"]: row for row in plan["rows"]}
    for key, request in requests.items():
        index, _, arm = key.split("-")
        if arm == "pure":
            continue
        row = rows[int(index)]
        question = row["messages"][-1]["content"]
        message = request["messages"][-1]
        require(message["content"] == question + "\n\n" + OLD_NOTE + "\n" + row[arm], key)
        message["content"] = question + "\n\n" + plan["note"] + "\n" + row[arm]
    return requests


def prepare():
    original = vr.read(prior.ROOT / "plan.json")
    trees = vr.read(corrected.ROOT / "plan.json")
    require(
        vr.sha(prior.ROOT / "plan.json") == trees["prior"] == corrected.PARENT
        and vr.sha(corrected.ROOT / "plan.json") == TREE_PLAN
        and vr.sha(corrected.ROOT / "sources.json") == trees["sources"]
        and vr.sha(prior.ROOT / "registration.json") == original["registration"]
        and vr.sha(Path("experiments/solver_transfer/original_rubric.md")) == original["rubric"]
        and all(trees[k] == original[k] for k in ("judge", "rubric", "seeds")),
        "Same-question source or rubric changed",
    )
    rows = []
    for row, updated in zip(original["rows"], trees["rows"], strict=True):
        require(all(row[k] == updated[k] for k in ("id", "index", "messages")), "Different question")
        rows.append(dict(row, **{arm: updated[arm] for arm in corrected.ARMS}))
    order = sorted(rows, key=lambda r: -sum(len(r[arm]) for arm in ARMS))
    plan = dict(rows=rows, note=NOTE, original=corrected.PARENT, full_reference=TREE_PLAN,
                sources=trees["sources"], judge=original["judge"], rubric=original["rubric"],
                seeds=original["seeds"], shards={str(i): [r["index"] for r in order[i::2]] for i in range(2)})
    require(len(jobs(plan)) == 162 and jobs(plan, ("pure",)) == old.jobs(original, ("pure",)),
            "Wrong treatment count or baseline")
    old.save(ROOT / "plan.json", plan)
    return plan


def score(plan):
    original = vr.read(prior.ROOT / "plan.json")
    controls = corrected.rag.first.replay(prior.ROOT, original, prior.ARMS)
    with patch.object(old, "jobs", jobs):
        treatments = corrected.rag.first.replay(ROOT, plan, ARMS)
    answers = {k: v for k, v in controls.items() if k.endswith("-pure")} | treatments
    require(len(answers) == 189 and len(treatments) == 162, "Missing scored answers")
    values = {a: [[answers[f"{r['index']}-{seed}-{a}"] for seed in plan["seeds"]]
                  for r in plan["rows"]] for a in prior.ARMS}
    stats = {a: trial.paired(values["pure"], values[a]) for a in ARMS}
    previous = 0
    for i, (p, arm) in enumerate(sorted((s["exact_two_sided_p"], a) for a, s in stats.items())):
        previous = max(previous, min(1, p * (len(stats) - i)))
        stats[arm]["holm_p"] = previous
    counts = {k: list(map(sum, v)) for k, v in values.items()}
    old.save(ROOT / "result.json", dict(correct={k: sum(c) for k, c in counts.items()}, counts=counts,
             total=27, vs_pure=stats, plan=vr.sha(ROOT / "plan.json"), grades=vr.sha(ROOT / "grades.json"),
             pure_grades=vr.sha(prior.ROOT / "grades.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "shard0", "shard1", "collect", "score"))
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    solver.check_host()
    root = ROOT / args.stage
    signature = vr.digest([args.stage, args.gpu, vr.sha(Path(__file__)), TREE_PLAN,
                           vr.sha(ROOT / "plan.json") if args.stage != "prepare" else None,
                           vr.sha(ROOT / "grades.json") if args.stage == "score" else None])

    def action(folder):
        plan = prepare()
        if args.stage == "prepare":
            return
        if args.stage == "score":
            score(plan)
            return
        with patch.multiple(trial, OUT=ROOT, ARMS=ARMS), patch.object(solver, "jobs", jobs):
            if args.stage == "collect":
                trial.collect(plan)
            else:
                trial.solve(folder, root, plan, int(args.stage[-1]), args.gpu)

    solver.detached(root, args.attempt, signature, action, args.confirm, check_host=solver.check_host)


if __name__ == "__main__":
    main()

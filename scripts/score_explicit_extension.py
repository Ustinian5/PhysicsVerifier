"""Bind the anonymous extension grades to original requests and both registered cohorts."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import extend_explicit_solver as runner
from scripts import score_original_expansion as scoring

vr, require, save = runner.vr, runner.require, runner.save
ROOT, prior, first = runner.ROOT, runner.previous, runner.explicit
LOCAL = Path("results") / ROOT.name
REVIEW = "074d5a74b1120cc3fa3aa5899cfbf8096797dd424dee12a76a7f818fc844606e"


def packets(root, judge, shard):
    plan = vr.read(root / "plan.json")
    require(vr.sha(judge) == plan["judge"], "Changed grading terms")
    questions = {q["index"]: q for q in vr.read(judge)}
    folder = root / ("shard" + shard)
    blind = vr.read(folder / "blind.json")
    expected = runner.trial.shard_plan(plan, int(shard))
    require(len(blind) == len(runner.jobs(expected)), "Missing anonymous responses")
    for row in expected["rows"]:
        n = row["index"]
        source = questions[n]
        answers = {r["id"]: r["answer"] for r in blind if r["index"] == n}
        require(source["id"] == row["id"] and len(answers) == 3 * sum(a in row for a in runner.ARMS),
                f"Unbound answers for question {n}")
        packet = {k: source[k] for k in ("question", "reference", "marking", "rubric")}
        save(root / "blind_judge" / str(n) / "request.json", dict(**packet, answers=answers))


def bind_grades(plan):
    for shard in plan["shards"]:
        packets(ROOT, prior.ROOT / "judge.json", shard)
    blind = {r["id"]: r["answer"] for r in vr.read(ROOT / "blind.json")}
    submitted = {}
    for n in range(10, 38):
        answers = vr.read(ROOT / "blind_judge" / str(n) / "request.json")["answers"]
        require(not answers.keys() & submitted.keys(), "Duplicate anonymous response")
        submitted.update(answers)
    require(submitted == blind and len(blind) == 486, "Blind answer mismatch")
    # This panel shares one directory for its blind packets and its answer set.
    with patch.object(prior, "LOCAL", ROOT):
        scoring.grade_file(".")


def original_controls(plan):
    replay = prior.prior.rag.first.replay
    parent = vr.read(first.ROOT / "plan.json")
    previous = vr.read(first.ROOT / "result.json")
    initial = first.prior.ROOT
    initial_plan = vr.read(initial / "plan.json")
    require(vr.sha(first.ROOT / "grades.json") == previous["grades"]
            and vr.sha(initial / "grades.json") == previous["pure_grades"]
            and runner.old.jobs(initial_plan, ("pure",)) == runner.old.jobs(parent, ("pure",)),
            "Original nine controls changed")
    base = replay(initial, initial_plan, scoring.ARMS)
    answers = {k: v for k, v in base.items() if k.endswith("-pure")}
    with patch.object(runner.old, "jobs", first.jobs):
        answers.update(replay(first.ROOT, parent, runner.ARMS))
    nine = scoring.tally(answers, list(range(1, 10)), plan["seeds"])
    require(nine["question_counts"] == previous["counts"], "Nine-question score changed")
    for batch in plan["routes"]:
        directory = prior.ROOT / batch
        original = vr.read(directory / "plan.json")
        marks = replay(directory, original, scoring.ARMS)
        answers.update({k: v for k, v in marks.items() if k.endswith("-pure")})
    require(len(answers) == 189 + 84, "Missing original controls")
    return answers


def sensitivity(answers):
    # Retain the frozen rubric in the main table. Recheck both control and
    # treatment answers for the known flatcar path-length erratum separately.
    old = prior.ROOT / "blind_judge/24"
    require(vr.sha(old / "physics_review.json") == REVIEW, "Prior sensitivity changed")
    old_review = vr.read(old / "physics_review.json")
    require(old_review["request_sha256"] == vr.sha(old / "request.json"), "Unbound prior review")
    old_keys = vr.read(prior.ROOT / "supplement/mapping.json")
    changed = {old_keys[i]: v for i, v in old_review["marks"].items() if old_keys[i].endswith("-pure")}
    new = ROOT / "blind_judge/24"
    review = vr.read(new / "physics_review.json")
    ids = vr.read(ROOT / "mapping.json")
    require(review["request_sha256"] == vr.sha(new / "request.json")
            and set(review["marks"]) == set(review["evidence"]) == set(vr.read(new / "request.json")["answers"]),
            "Incomplete sensitivity review")
    changed.update({ids[i]: v for i, v in review["marks"].items()})
    require(set(changed) == {k for k in answers if k.startswith("24-")}
            and all(type(v) is bool for v in changed.values()), "Wrong sensitivity sample")
    return answers | changed


def score():
    plan = runner.prepare()
    require(plan == vr.read(ROOT / "plan.json"), "Plan drift")
    bind_grades(plan)
    answers = original_controls(plan)
    with patch.object(runner.old, "jobs", runner.jobs):
        fresh = prior.prior.rag.first.replay(ROOT, plan, runner.ARMS)
    require(not answers.keys() & fresh.keys() and len(fresh) == 486, "Unexpected overlap")
    answers.update(fresh)
    extra = sorted(plan["routes"]["historical"] + plan["routes"]["authored"])
    original = sorted(list(range(1, 10)) + extra)
    supplement = plan["routes"]["supplement"]
    seeds = plan["seeds"]
    common = [i for i in supplement if all(f"{i}-{s}-{a}" in answers for s in seeds for a in scoring.ARMS)]
    require((len(original), len(supplement), len(common)) == (13, 24, 21), "Changed cohorts")
    result = dict(plan=vr.sha(ROOT / "plan.json"), grades=vr.sha(ROOT / "grades.json"),
                  original_nine=plan["first_nine"], source=plan["closure"], note=plan["note"],
                  new_answers=len(fresh), reused_answers=len(answers)-len(fresh),
                  populations=dict(original_route=scoring.tally(answers, original, seeds),
                                   new_original_route=scoring.tally(answers, extra, seeds),
                                   supplement_seven_available=scoring.tally(answers, common, seeds)),
                  supplemental_coverage=scoring.available_tally(answers, supplement, seeds),
                  physics_review=vr.sha(ROOT / "blind_judge/24/physics_review.json"),
                  physics_sensitivity=scoring.available_tally(sensitivity(answers), supplement, seeds))
    save(ROOT / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("packets", "score"))
    parser.add_argument("--shard", choices=("0", "1", "2"))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.stage == "packets":
        require(args.shard is not None, "Specify shard")
        packets(LOCAL, prior.LOCAL / "judge.json", args.shard)
    else:
        receipts = [vr.sha(ROOT / f"blind_judge/{i}/response.json") for i in range(10, 38)]
        signature = vr.digest([receipts, vr.sha(ROOT / "blind_judge/24/physics_review.json"),
                               vr.sha(ROOT / "plan.json"), vr.sha(ROOT / "blind.json"),
                               vr.sha(Path(__file__)), vr.sha(runner.__file__), vr.sha(scoring.__file__)])
        runner.solver.detached(ROOT / "score", args.attempt, signature, lambda _: score(), args.confirm,
                               check_host=runner.solver.check_host)

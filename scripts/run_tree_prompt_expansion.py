"""Freeze and run the independent, source-matched 30B solver comparison."""

import argparse
from pathlib import Path
from functools import partial
from unittest.mock import patch

from scripts import author_tree_prompt_comparison as author
from scripts import run_solver_transfer as solver
from scripts import score_solver_transfer as scoring
from scripts.rebuild_qwen30b_corpus import solver_messages
from scripts.run_corrected_pipeline import immutable

vr, require = solver.vr, solver.require
OUT = author.ROOT / "solver_tree_expanded_1208"
AUTHOR = author.STUDY / "expansion"
AUTHOR_FREEZE = "dd51aef51542e2f69d8703f37e0264d56796df1176612b0b60fce237b5bf3d0a"
AUTHOR_VERIFIED = "fdb6dbbdedc61cb329e18d0b7f2032eea4529fa1e3fd03640cdd2d90e323c28d"
FIELDS = ("title", "trigger", "check_logic")
SEEDS = [120701, 120702, 120703]
PORT = 18841


def render(fields):
    require(all(isinstance(fields[key], str) and fields[key].strip() for key in FIELDS),
            "Empty rule text")
    return "\n".join(fields[key] for key in FIELDS)


def prepare(review_path):
    require(vr.sha(AUTHOR / "freeze.json") == AUTHOR_FREEZE
            and vr.sha(AUTHOR / "verified.json") == AUTHOR_VERIFIED,
            "Author freeze changed")
    freeze = vr.read(AUTHOR / "freeze.json")
    verified = vr.read(AUTHOR / "verified.json")
    complete = vr.read(AUTHOR / "complete.json")
    require(vr.sha(AUTHOR / "complete.json") == verified["complete"], "Author records changed")
    pool = author.HISTORICAL / "corrected/source_screen"
    reserve = vr.read(pool / "split.json")["reserve"]
    references = {r["id"]: r["variants"] for r in
                  vr.read(pool / "references_private.json")["references"]}
    all_reviews = vr.read(review_path)
    require(len(all_reviews) == len(freeze["rows"]) == 26, "Missing candidate review")
    reviews = {r["index"]: r for r in all_reviews}
    require(set(reviews) == {r["index"] for r in freeze["rows"]}, "Wrong review indices")
    rows = []
    judge_rows = []
    for entry in freeze["rows"]:
        index, sid = entry["index"], entry["id"]
        review = reviews[index]
        require(review["status"] in ("include", "exclude")
                and review["reference_check"] and review["rule_check"],
                "Incomplete semantic or reference review")
        if review["status"] == "exclude":
            continue
        question = reserve[index]
        require(question["id"] == sid and vr.digest(question["question"]) == review["question"],
                "Review belongs to a different question")
        reference, = references[sid]
        require(vr.digest(reference["value"]) == review["reference"], "Reference changed")
        source = review["expert_source"]
        position = review["expert_position"]
        require(source in entry["sources"] and type(position) is int and position >= 0,
                "Expert rule is from a different source")
        result_path = AUTHOR / "rules" / f"{source}.json"
        require(vr.sha(result_path) == complete[source], "Expert rule changed")
        record = vr.read(result_path)
        normalized = AUTHOR / "normalized" / f"{source}.json"
        if normalized.exists():
            fallback = vr.read(normalized)
            require(fallback["receipt"] == record["receipt"], "Normalized receipt mismatch")
            record = fallback
        rules = record["value"]["experience_rules"]
        require(len(rules) == verified["sources"][source]["rules"], "Rule count changed")
        experience, expert = render(entry["tree_fields"]), render(rules[position])
        require(vr.digest(experience) == review["tree_text"]
                and vr.digest(expert) == review["expert_text"], "Reviewed text changed")
        rows.append(dict(index=index, id=sid, family=entry["family"],
                         messages=solver_messages(question), experience=experience, expert=expert))
        judge_rows.append(dict(index=index, question=question["question"],
                               reference=reference["value"], rubric=review["rubric"]))
    require(rows and len({r["family"] for r in rows}) == len(rows), "No independent cohort")
    immutable(OUT / "screening.json", all_reviews)
    immutable(OUT / "judge_questions.json", judge_rows)
    immutable(OUT / "plan.json", dict(
        seeds=SEEDS, rows=rows, review=vr.sha(OUT / "screening.json"),
        judge_questions=vr.sha(OUT / "judge_questions.json"),
        author_freeze=AUTHOR_FREEZE, author_verified=AUTHOR_VERIFIED,
    ))
    print(len(rows), vr.sha(OUT / "plan.json"), flush=True)


def generate(folder):
    with patch.multiple(solver, PORT=PORT, URL=f"http://127.0.0.1:{PORT}"):
        solver.generate(folder, OUT)


def score(folder, plan_hash):
    judge = vr.read(OUT / "grades.json")
    plan = vr.read(OUT / "plan.json")
    require(judge["judge_questions"] == plan["judge_questions"]
            and all(v["reason"] for v in judge["marks"].values()),
            "Incomplete blind judgment")
    scoring.score(folder, OUT, signature=plan_hash)
    result = vr.read(OUT / "result.json")
    result["expert_vs_tree"] = scoring.paired(result["by_arm"]["experience"],
                                              result["by_arm"]["expert"])
    result["screened"] = len(vr.read(OUT / "screening.json"))
    vr.atomic(OUT / "result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "solve", "score"))
    parser.add_argument("--review", type=Path)
    parser.add_argument("--plan")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    solver.check_host()
    if args.stage == "prepare":
        require(args.review is not None, "Missing completed review")
        prepare(args.review)
        return
    require(args.plan == vr.sha(OUT / "plan.json"), "Frozen plan drift")
    plan = vr.read(OUT / "plan.json")
    require(plan["review"] == vr.sha(OUT / "screening.json")
            and plan["judge_questions"] == vr.sha(OUT / "judge_questions.json"),
            "Review or rubric drift")
    files = [__file__, solver.__file__, scoring.__file__]
    signature = vr.digest([
        args.stage, args.plan, *map(vr.sha, files),
        vr.sha(OUT / "grades.json") if args.stage == "score" else None,
    ])
    action = generate if args.stage == "solve" else partial(score, plan_hash=args.plan)
    solver.detached(OUT, args.attempt, signature, action, args.confirm, check_host=solver.check_host)


if __name__ == "__main__":
    main()

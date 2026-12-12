"""Blind question packets and receipt-bound scoring for the same-question extension."""

import sys
from pathlib import Path

from scripts import run_original_expansion as run

vr, require, save = run.vr, run.require, run.save
ARMS = run.ARMS
ERRATUM = "aff386f6b4f10631"


def blind_packets(batch, shard=None):
    root = run.LOCAL / batch
    if shard is not None:
        require(shard.startswith("shard") and shard[5:].isdigit(), "Invalid shard")
    blind = vr.read((root / shard if shard else root) / "blind.json")
    plan = vr.read(root / "plan.json")
    expected = {r["index"]: 3 * (1 + sum(k in r for k in ARMS[1:])) for r in plan["rows"]}
    judge = {v["index"]: v for v in vr.read(run.LOCAL / "judge.json")}
    indices = sorted({v["index"] for v in blind})
    for n in indices:
        answers = {v["id"]: v["answer"] for v in blind if v["index"] == n}
        require(len(answers) == expected[n], f"Incomplete blind packet {n}")
        source = judge[n]
        packet = {k: source[k] for k in ("question", "reference", "marking", "rubric")}
        save(run.LOCAL / "blind_judge" / str(n) / "request.json",
             dict(**packet, answers=answers))
    print(indices, len(blind))


def grade_file(batch):
    root = run.LOCAL / batch
    plan = vr.read(root / "plan.json")
    blind = vr.read(root / "blind.json")
    marks, receipts = {}, {}
    for n in sorted({v["index"] for v in blind}):
        directory = run.LOCAL / "blind_judge" / str(n)
        request = vr.read(directory / "request.json")
        grade = vr.read(directory / "response.json")
        require(grade["request_sha256"] == vr.sha(directory / "request.json")
                and grade["model_requested"] == "gpt-6.2-astra" and grade["reasoning_effort"] == "medium"
                and grade["route"] == "conversation_subagent"
                and set(grade["marks"]) == set(request["answers"])
                and set(grade["evidence"]) == set(grade["marks"])
                and all(type(v) is bool for v in grade["marks"].values())
                and not (marks.keys() & grade["marks"].keys()), f"Invalid blind grades {n}")
        marks.update(grade["marks"])
        receipts[str(n)] = vr.sha(directory / "response.json")
    require(set(marks) == {row["id"] for row in blind}, "Incomplete grades")
    save(root / "grades.json", dict(blind=vr.sha(root / "blind.json"), marks=marks, receipts=receipts,
                                   judge=plan["judge"], rubric=plan["rubric"]))


def tally(answers, indices, seeds):
    vectors = {a: [[answers[f"{i}-{s}-{a}"] for s in seeds] for i in indices] for a in ARMS}
    stats = {a: run.trial.paired(vectors["pure"], vectors[a]) for a in ARMS[1:]}
    adjusted = 0
    for j, (pv, arm) in enumerate(sorted((v["exact_two_sided_p"], k) for k, v in stats.items())):
        adjusted = max(adjusted, min(1, (len(stats) - j) * pv))
        stats[arm]["holm_p"] = adjusted
    counts = {k: list(map(sum, v)) for k, v in vectors.items()}
    return dict(indices=indices, full_questions=len(indices), total=len(indices) * len(seeds),
                correct={k: sum(v) for k, v in counts.items()}, question_counts=counts, vs_pure=stats)


def available_tally(answers, indices, seeds):
    by_arm = {}
    for arm in ARMS:
        matched = [i for i in indices if all(f"{i}-{s}-{arm}" in answers for s in seeds)]
        if not matched:
            continue
        control = [[answers[f"{i}-{s}-pure"] for s in seeds] for i in matched]
        active = [[answers[f"{i}-{s}-{arm}"] for s in seeds] for i in matched]
        by_arm[arm] = dict(indices=matched, total=len(matched) * len(seeds), correct=sum(map(sum, active)),
                           control_correct=sum(map(sum, control)))
        if arm != "pure":
            by_arm[arm]["vs_pure"] = run.trial.paired(control, active)
    comparisons = [(v["vs_pure"]["exact_two_sided_p"], k) for k, v in by_arm.items() if k != "pure"]
    adjusted = 0
    for j, (pv, name) in enumerate(sorted(comparisons)):
        adjusted = max(adjusted, min(1, (len(comparisons) - j) * pv))
        by_arm[name]["vs_pure"]["holm_p"] = adjusted
    return dict(indices=indices, eligible_questions=len(indices), by_arm=by_arm)


def close():
    root = run.LOCAL
    registration = vr.read(root / "registration.json")
    included = set(registration["original"])
    batches, unavailable = {}, {}
    for batch in ("historical", "authored", "supplement"):
        folder = root / batch
        plan = vr.read(folder / "plan.json")
        require(plan["registration"] == vr.sha(root / "registration.json"), batch)
        batches[batch] = dict(plan=vr.sha(folder / "plan.json"), grades=vr.sha(folder / "grades.json"))
        for row in plan["rows"]:
            sid = row["id"]
            require(sid not in included, "Repeated source across routes")
            included.add(sid)
            missing = [a for a in ARMS[1:] if a not in row]
            if missing:
                require(batch == "supplement" and set(missing) <= {"skillexpert", "skill120b"}, sid)
                unavailable[sid] = missing
    require(included == set(registration["ids"]), "Unaccounted registered problem")
    save(root / "closure.json", dict(registration=vr.sha(root / "registration.json"),
                                     included=registration["ids"], excluded=[], unavailable=unavailable,
                                     original_route_batches=["historical", "authored"], batches=batches))
    print(vr.sha(root / "closure.json"))


def analyze(root, registration, closure):
    orig = run.sources.original
    old_path = run.prior.ROOT
    corrected_path = orig.ROOT
    require(vr.sha(old_path / "plan.json") == registration["parent"]
            and vr.sha(corrected_path / "plan.json") == registration["corrected_parent"]
            and vr.sha(root / "registration.json") == closure["registration"]
            and vr.sha(root / "judge.json") == registration["judge"]
            and vr.sha(run.RUBRIC) == registration["rubric"], "Parent study drift")
    old_plan = vr.read(old_path / "plan.json")
    corrected_plan = vr.read(corrected_path / "plan.json")
    replay = run.prior.rag.first.replay
    answers = replay(old_path, old_plan, ARMS)
    answers.update(replay(corrected_path, corrected_plan, orig.ARMS))
    spring = vr.read(corrected_path / "mapping.json")[ERRATUM]
    require(spring == "5-120812-treeexpert" and answers[spring] is False, "Original erratum drift")
    answers[spring] = True
    ids = registration["ids"]
    seen = set(registration["original"])
    parent_count = len(seen)
    require(len(answers) == parent_count * 3 * len(ARMS) and
            [r["id"] for r in old_plan["rows"]] == ids[:parent_count], "Original cohort drift")
    strata = {}
    for batch, expected in closure["batches"].items():
        directory = root / batch
        path = directory / "plan.json"
        plan = vr.read(path)
        require(vr.sha(path) == expected["plan"] and vr.sha(directory / "grades.json") == expected["grades"]
                and plan["registration"] == closure["registration"]
                and plan["judge"] == registration["judge"] and plan["seeds"] == registration["seeds"]
                and plan["rubric"] == registration["rubric"]
                and vr.sha(directory / "skill_evidence.json") == plan["skill_evidence"], batch)
        fresh = replay(directory, plan, ARMS)
        require(not (answers.keys() & fresh.keys()), "Repeated answer")
        answers.update(fresh)
        indices = sorted(r["index"] for r in plan["rows"])
        for row in plan["rows"]:
            require(row["id"] == ids[row["index"] - 1] and row["id"] not in seen, "Repeated source")
            seen.add(row["id"])
        strata[batch] = indices
    require(seen == set(closure["included"]) and seen.isdisjoint(closure["excluded"])
            and set(ids) == seen | set(closure["excluded"]), "Missing disposition")
    strict = list(range(1, parent_count + 1))
    strict.extend(i for b, seq in strata.items() if b in closure["original_route_batches"] for i in seq)
    new_strict = sorted(i for i in strict if i > parent_count)
    additional = sorted(i for b, seq in strata.items() if b not in closure["original_route_batches"] for i in seq)
    subsets = dict(original_route=sorted(strict), new_original_route=new_strict)
    seeds = registration["seeds"]
    if additional:
        subsets["supplement_seven_available"] = [
            i for i in additional if all(f"{i}-{s}-{a}" in answers for s in seeds for a in ARMS)
        ]
    return dict(registration=closure["registration"], closure=vr.sha(root / "closure.json"),
                parent_grades=vr.sha(old_path / "grades.json"), corrected_parent_grades=vr.sha(corrected_path / "grades.json"),
                erratum=dict(id=ERRATUM, from_correct=False, to_correct=True),
                populations={k: tally(answers, v, seeds) for k, v in subsets.items() if v},
                supplemental_coverage=available_tally(answers, additional, seeds) if additional else {},
                frozen_parent_sensitivity="Subtract one correct expert-rule answer from each population containing the original nine.")


def server_score(fp, attempt, mode):
    root = run.ROOT
    run.solver.check_host()
    path = root / "closure.json"
    require(vr.sha(path) == fp and mode in {"run", "confirm"}, "Invalid scoring freeze")
    sig = vr.digest([fp, attempt, vr.sha(Path(__file__))])

    def score(_folder):
        result = analyze(root, vr.read(root / "registration.json"), vr.read(path))
        save(root / "result.json", result)

    run.solver.detached(root / "score", int(attempt), sig, score, mode == "confirm", check_host=run.solver.check_host)


def physics_sensitivity(review_hash, attempt, mode):
    root = run.ROOT
    run.solver.check_host()
    folder = root / "supplement"
    packet = root / "blind_judge/24/request.json"
    review = packet.with_name("physics_review.json")
    result = root / "result.json"
    require(vr.sha(review) == review_hash and mode in ("run", "confirm"), "Review drift")
    signature = vr.digest([review_hash, vr.sha(result), attempt, vr.sha(Path(__file__))])

    def action(_folder):
        checked = vr.read(review)
        keys = vr.read(folder / "mapping.json")
        plan = vr.read(folder / "plan.json")
        marks = checked["marks"]
        answers = run.prior.rag.first.replay(folder, plan, ARMS)
        require(checked["request_sha256"] == vr.sha(packet)
                and set(marks) == set(checked["evidence"]) == set(vr.read(packet)["answers"])
                and {keys[i] for i in marks} == {k for k in answers if k.startswith("24-")}
                and all(type(v) is bool for v in marks.values()), "Review membership drift")
        indices = sorted(r["index"] for r in plan["rows"])
        require(available_tally(answers, indices, plan["seeds"]) == vr.read(result)["supplemental_coverage"],
                "Frozen result mismatch")
        answers.update({keys[i]: mark for i, mark in marks.items()})
        save(root / "physics_sensitivity.json", dict(
            question=24, primary=vr.sha(result), review=review_hash,
            supplemental_coverage=available_tally(answers, indices, plan["seeds"])))

    run.solver.detached(root / "physics_score", int(attempt), signature, action,
                        mode == "confirm", check_host=run.solver.check_host)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "blind":
        blind_packets(*args)
    elif cmd == "grades":
        grade_file(*args)
    elif cmd == "close":
        close()
    elif cmd == "physics":
        physics_sensitivity(*args)
    elif cmd == "score":
        server_score(*args)
    else:
        raise SystemExit("Use blind, grades or score")

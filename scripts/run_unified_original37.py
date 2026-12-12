"""Unify skill sources on the 37 registered construction problems."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import author_original_supplement as author
from scripts import score_explicit_extension as previous

vr, save, require = author.vr, author.save, author.require
source = previous.prior
runner = previous.runner
solver = runner.solver
trial = runner.trial
scoring = previous.scoring
ROOT = previous.ROOT.parent / "solver_unified37_1212"
LOCAL = Path("results") / ROOT.name
SKILLS = source.SKILL


def register():
    study = source.LOCAL
    reg = vr.read(study / "registration.json")
    closure = vr.read(study / "closure.json")
    require(vr.sha(study / "closure.json") == runner.CLOSURE
            and closure["registration"] == vr.sha(study / "registration.json")
            and vr.sha(study / "source_pool.json") == reg["source_pool"], "Source drift")
    pool = vr.read(study / "source_pool.json")["sources"]
    old = vr.read(author.LOCAL / "registration.json")
    require(vr.sha(author.SUPPLEMENT) == old["supplement_prompt"]
            and old["cohort"] == closure["registration"], "Different passage selection")
    missing = set(closure["unavailable"])
    reuse = set(old["sources"]) - missing
    require(len(reuse) == 21 and len(missing) == 3, "Different coverage")
    requests = {}
    for n, sid in enumerate(reg["ids"], 1):
        if sid in reuse:
            continue
        entry = pool[sid]
        field = "rag120b" if sid in missing else "ragexpert"
        review = json.loads(entry[field])["historical_library_case"]["historical_review"]
        sub = {k: v for k, v in entry["submission"].items()
               if k not in {"sample_id", "max_rules_per_sample", "topics"}}
        history = dict(historical_submission=sub, historical_audit=review)
        body = dict(instructions=author.SUPPLEMENT.read_text().strip() +
                    "\nThere is no existing skill for this historical source.",
                    input=dict(historical_record=history, existing_skill=None))
        path = LOCAL / "selection" / sid / "request.json"
        save(path, body)
        requests[sid] = dict(index=n, request=vr.sha(path), audit=field)
    save(LOCAL / "registration.json", dict(
        closure=runner.CLOSURE, sources=requests, retained=sorted(reuse),
        supplement_prompt=old["supplement_prompt"], source_passage=old["source_passage"],
        prior_result=vr.sha(previous.LOCAL / "result.json"),
        fallback="If no verified expert passage, review the same 120B audit for both writers.",
        note=previous.first.NOTE, seeds=reg["seeds"], judge=reg["judge"], rubric=reg["rubric"]))
    print([(v["index"], k[:6]) for k, v in requests.items()])


def fallback():
    reg = vr.read(LOCAL / "registration.json")
    pool = vr.read(source.LOCAL / "source_pool.json")["sources"]
    for sid, spec in reg["sources"].items():
        folder = LOCAL / "selection" / sid
        review = vr.read(folder / "review.json")
        require(vr.sha(folder / "request.json") == spec["request"] == review["request_sha256"]
                and vr.sha(folder / "response.json") == review["response_sha256"], sid)
        if review["approved"]:
            continue
        require(spec["audit"] == "ragexpert" and not vr.read(folder / "response.json")["skills"], sid)
        packet = vr.read(folder / "request.json")
        packet["input"]["historical_record"]["historical_audit"] = json.loads(
            pool[sid]["rag120b"])["historical_library_case"]["historical_review"]
        path = LOCAL / "fallback" / sid / "request.json"
        save(path, packet)
        spec.update(audit="rag120b", request=vr.sha(path), rejected_expert=vr.sha(folder / "review.json"))
        print(sid, spec["index"])
    save(LOCAL / "selected/registration.json", reg)


def prepare():
    selected = LOCAL / "selected"
    for sid, spec in vr.read(selected / "registration.json")["sources"].items():
        origin = "fallback" if "rejected_expert" in spec else "selection"
        dest = selected / "selection" / sid
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(Path("../..") / origin / sid)
    with patch.object(author, "LOCAL", selected):
        author.prepare()
    save(LOCAL / "writer_jobs.json", vr.read(selected / "writer_jobs.json"))
    if not (LOCAL / "expert_inputs").exists():
        (LOCAL / "expert_inputs").symlink_to("selected/expert_inputs")
    data = vr.read(LOCAL / "writer_jobs.json")
    pending = [k for k, v in data["evidence"].items() if not v["jobs"]]
    print("No verified source error", pending)
    prior_requests = vr.read(author.prior.fixed.OUT / "original/authors.json")
    tree = author.prior.full.LOCAL.parent
    cached = vr.read(tree / "authors.json")["jobs"]
    reused = {}
    for job, spec in data["jobs"].items():
        require(spec["expert"]["input"] == spec["chat"]["messages"][1:]
                and spec["expert"]["instructions"] == spec["chat"]["messages"][0]["content"],
                "Authors received different passages")
        for code, old in prior_requests.items():
            if spec["expert"] != old["response"] or spec["chat"] != cached[code]["chat"]:
                continue
            name = code + ".json"
            raw = tree / "author/raw" / name
            card = tree / "author/cards" / name
            require(vr.read(raw)["request"] == spec["chat"]
                    and vr.read(card)["receipt"] == vr.sha(raw)
                    and vr.read(card)["request"] == vr.digest(spec["chat"]), "Invalid cached card")
            reused[job] = code
            for directory, path in (("raw", raw), ("cards", card)):
                target = LOCAL / "production" / directory / (job + ".json")
                target.parent.mkdir(exist_ok=True, parents=True)
                if not target.exists():
                    target.write_bytes(path.read_bytes())
                require(vr.sha(target) == vr.sha(path), "Changed cached receipt")
    save(LOCAL / "reused.json", reused)
    print("cached", reused)
    print(vr.sha(LOCAL / "writer_jobs.json"))


def production(*args):
    with patch.object(author.writer, "ROOT", ROOT):
        author.writer.production(*args)


def expert_card(directory, job, spec, reused):
    if job in reused:
        code = reused[job]
        archive = author.prior.fixed.OUT / "original"
        path = archive / "cards" / (code + ".json")
        record = vr.read(path)
        require(record["request"] == vr.digest(spec["expert"])
                and any(vr.sha(p) == record["receipt"] for p in (archive / "raw" / code).glob("*.json")),
                "Cached expert input changed")
    else:
        path = directory / "expert" / job / "response.json"
        receipt = vr.read(path.with_name("receipt.json"))
        packet = directory / "expert_inputs" / (job + ".json")
        require(vr.read(packet) == spec["expert"] and receipt["request_sha256"] == vr.sha(packet)
                and receipt["response_sha256"] == vr.sha(path)
                and receipt["model_requested"] == spec["expert"]["model"] == "gpt-6.2-astra"
                and receipt["reasoning_effort"] == "medium" and receipt["route"] == "conversation_subagent",
                "Changed expert input")
    return path


def assemble(directory):
    jobs = vr.read(directory / "writer_jobs.json")["jobs"]
    reused = vr.read(directory / "reused.json") if (directory / "reused.json").exists() else {}
    materials, proofs = {}, {}
    for job, spec in sorted(jobs.items()):
        sid = spec["source"]
        packets = materials.setdefault(sid, {a: [] for a in SKILLS})
        card = directory / "production/cards" / (job + ".json")
        raw = directory / "production/raw" / card.name
        record = vr.read(card)
        require(record["receipt"] == vr.sha(raw) and record["request"] == vr.digest(spec["chat"])
                and vr.read(raw)["request"] == spec["chat"] and "failure" not in record,
                "Changed or invalid 120B output " + job)
        expert = expert_card(directory, job, spec, reused)
        proofs[job] = dict(source=sid, production=vr.sha(card), expert=vr.sha(expert))
        for arm, path in zip(SKILLS, [card, expert]):
            cards = vr.read(path)["skills"]
            require(len(cards) <= 1, job)
            if not cards:
                proofs[job][arm] = "empty"
                continue
            item = cards[0]
            require(item["title"].strip() and item["text"].strip(), job)
            packets[arm].append(item["title"] + "\n" + item["text"])
    result = {sid: {a: "\n\n".join(texts) for a, texts in pair.items()} for sid, pair in materials.items()}
    require(all(text for pair in result.values() for text in pair.values()), "Missing author material")
    return result, proofs


def plans(directory, prior_root, initial):
    reg = vr.read(directory / "registration.json")
    base = vr.read(prior_root / "plan.json")
    parent = vr.read(initial / "plan.json")
    require(vr.sha(prior_root / "result.json") == reg["prior_result"]
            and base["note"] == parent["note"] == reg["note"] == previous.first.NOTE
            and reg["closure"] == base["closure"] == runner.CLOSURE
            and all(base[k] == reg[k] for k in ("seeds", "judge", "rubric")), "Previous run changed")
    rows = sorted(parent["rows"] + base["rows"], key=lambda r: r["index"])
    require([r["index"] for r in rows] == list(range(1, 38))
            and len({r["id"] for r in rows}) == 37, "Changed question set")
    return dict(base, rows=rows)


def requests(plan):
    return runner.jobs(plan) | runner.old.jobs(plan, ("pure",))


def delta(old, new):
    before = requests(old)
    after = requests(new)
    changed = {key: req for key, req in after.items() if before.get(key) != req}
    require(all(k.split("-")[-1] in SKILLS for k in changed), "Changed non-skill input")
    return changed


def prepare_plan(directory, old, material, proofs):
    rows = []
    for row in old["rows"]:
        sid = row["id"]
        if row["index"] == 22 and sid not in material:
            row = {k: v for k, v in row.items() if k not in SKILLS}
        rows.append(dict(row, **material.get(sid, {})))
    final = {k: old[k] for k in ("note", "seeds", "judge", "rubric")}
    final["rows"] = rows
    changed = delta(old, final)
    fresh = []
    for row in rows:
        active = [a for a in SKILLS if f"{row['index']}-{final['seeds'][0]}-{a}" in changed]
        if active:
            fresh.append({k: row[k] for k in ("index", "id", "messages", *active)})
    order = [r["index"] for r in sorted(fresh, key=lambda x: -len(str(x)))]
    plan = dict(rows=fresh, shards={str(i): order[i::4] for i in range(4)},
                **{k: final[k] for k in ("seeds", "judge", "rubric", "note")},
                registration=vr.sha(directory / "registration.json"), evidence=vr.digest(proofs),
                complete=vr.digest(final))
    require(runner.jobs(plan, SKILLS) == changed, "New request mismatch")
    save(directory / "evidence.json", proofs)
    save(directory / "complete.json", final)
    save(directory / "plan.json", plan)
    print(len(requests(final)), len(changed), plan["shards"], vr.sha(directory / "plan.json"))


def freeze():
    old = plans(LOCAL, previous.LOCAL, Path("results") / previous.first.ROOT.name)
    material, proofs = assemble(LOCAL)
    retained, retained_proofs = assemble(author.LOCAL)
    require(set(retained) == set(vr.read(LOCAL / "registration.json")["retained"])
            and not retained.keys() & material.keys()
            and all(retained[r["id"]][a] == r[a] for r in old["rows"] if r["id"] in retained for a in SKILLS),
            "Retained cards changed")
    proofs.update(retained_proofs)
    omitted = [r["index"] for r in old["rows"] if r["id"] not in material and r["id"] not in retained]
    require(len(material) == 15 and len(retained) == 21 and omitted == [22], "Incorrect cohort")
    prepare_plan(LOCAL, old, material, proofs)


def verified_plan(fp):
    root = ROOT
    plan = vr.read(root / "plan.json")
    require(vr.sha(root / "plan.json") == fp and vr.sha(root / "registration.json") == plan["registration"]
            and vr.digest(vr.read(root / "evidence.json")) == plan["evidence"], "Changed study inputs")
    old = plans(root, previous.ROOT, previous.first.ROOT)
    final = vr.read(root / "complete.json")
    require(vr.digest(final) == plan["complete"] and runner.jobs(plan, SKILLS) == delta(old, final),
            "Unbound solver requests")
    return plan


def score(plan):
    old = plans(ROOT, previous.ROOT, previous.first.ROOT)
    frozen = vr.read(previous.ROOT / "result.json")
    base = runner.prepare()
    require(base == vr.read(previous.ROOT / "plan.json") and frozen["grades"] == vr.sha(previous.ROOT / "grades.json")
            and frozen["plan"] == vr.sha(previous.ROOT / "plan.json"), "Prior score drift")
    previous.bind_grades(base)
    answers = previous.original_controls(base)
    replay = source.prior.rag.first.replay
    with patch.object(runner.old, "jobs", runner.jobs):
        answers.update(replay(previous.ROOT, base, runner.ARMS))
        fresh = replay(ROOT, plan, SKILLS)
    require(set(answers) == set(requests(old)), "Invalid prior coverage")
    for batch in base["routes"]:
        earlier = vr.read(source.ROOT / batch / "plan.json")
        require(runner.old.jobs(earlier, ("pure",)).items() <= requests(old).items(), "Control drift")
    corrected = previous.sensitivity(answers)
    final = vr.read(ROOT / "complete.json")
    require(set(fresh) == set(delta(old, final)), "Unexpected scores")
    requests_final = requests(final)
    combined = {k: v for k, v in answers.items() if k in requests_final} | fresh
    require(set(combined) == set(requests_final) and len(combined) == 771, "Incomplete merge")
    seeds = plan["seeds"]
    indices = list(range(1, 38))
    complete = [i for i in indices if i != 22]
    coverage = vr.read(source.ROOT / "closure.json")["unavailable"]
    fallback_ids = [r["index"] for r in final["rows"] if r["id"] in coverage]
    require(fallback_ids == [12, 21, 36], "Different fallback sources")
    expert_only = [i for i in complete if i not in fallback_ids]
    revised = {k: v for k, v in corrected.items() if k in requests_final} | fresh
    result = dict(plan=vr.sha(ROOT / "plan.json"), prior=vr.sha(previous.ROOT / "result.json"),
                  complete=vr.sha(ROOT / "complete.json"), grades=vr.sha(ROOT / "grades.json"),
                  fresh=len(fresh), reused=len(combined)-len(fresh), note=plan["note"],
                  no_verified_passage=[22], fallback_120b=fallback_ids,
                  without_22=scoring.tally(combined, complete, seeds),
                  expert_source_only=scoring.tally(combined, expert_only, seeds),
                  by_arm=scoring.available_tally(combined, indices, seeds),
                  physics_sensitivity=scoring.available_tally(revised, indices, seeds),
                  physics_common=scoring.tally(revised, complete, seeds))
    save(ROOT / "result.json", result)


def execute(stage, fp, attempt, mode):
    solver.check_host()
    plan = verified_plan(fp)
    require(mode in ("run", "confirm"), mode)
    destination = ROOT / stage
    sig = vr.digest([stage, fp, attempt, vr.sha(Path(__file__)),
                     vr.sha(ROOT / "grades.json") if stage == "score" else None])

    def action(folder):
        if stage == "score":
            packets(ROOT, source.ROOT)
            with patch.object(source, "LOCAL", ROOT):
                scoring.grade_file(".")
            return score(plan)
        with patch.multiple(trial, OUT=ROOT, ARMS=SKILLS), patch.object(solver, "jobs", runner.jobs):
            if stage == "collect":
                return trial.collect(plan)
            require(stage in {"shard" + i for i in plan["shards"]}, stage)
            shard = int(stage[5:])
            save(destination / "plan.json", trial.shard_plan(plan, shard))
            port = 19731 + shard

            def solve(gpu):
                service = runner.partial(solver.service, gpu_indices=[gpu])
                with patch.multiple(solver, PORT=port, URL=f"http://127.0.0.1:{port}", service=service):
                    solver.generate(folder, destination, SKILLS, continuous=True)

            source.run_on_idle_gpu(folder, destination, solve)

    solver.detached(destination, int(attempt), sig, action, mode == "confirm", check_host=solver.check_host)


def packets(root=LOCAL, study=source.LOCAL):
    plan = vr.read(root / "plan.json")
    blind = vr.read(root / "blind.json")
    judge = {r["index"]: r for r in vr.read(study / "judge.json")}
    require(vr.sha(study / "judge.json") == plan["judge"]
            and len(blind) == len(runner.jobs(plan, SKILLS)), "Changed judge or answer count")
    for row in plan["rows"]:
        n = row["index"]
        answers = {v["id"]: v["answer"] for v in blind if v["index"] == n}
        require(len(answers) == 3 * sum(a in row for a in SKILLS)
                and judge[n]["question"] == row["messages"][1]["content"], str(n))
        if n <= 9:
            require(vr.sha(source.RUBRIC) == plan["rubric"], "Nine-question rubric drift")
            question = dict(judge[n], rubric=source.RUBRIC.read_text())
        else:
            require(judge[n]["id"] == row["id"], str(n))
            question = {k: judge[n][k] for k in ("question", "reference", "marking", "rubric")}
        save(root / "blind_judge" / str(n) / "request.json", dict(**question, answers=answers))
    print([r["index"] for r in plan["rows"]], len(blind))


def grades():
    with patch.object(source, "LOCAL", LOCAL):
        scoring.grade_file(".")


if __name__ == "__main__":
    commands = dict(register=register, fallback=fallback, prepare=prepare, production=production,
                    freeze=freeze, execute=execute, packets=packets, grades=grades)
    commands[sys.argv[1]](*sys.argv[2:])

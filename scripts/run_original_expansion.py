"""Freeze and run complete seven-arm batches of additional construction questions."""

import fcntl
import sys
import time
from functools import partial
from random import SystemRandom
from pathlib import Path
from unittest.mock import patch

from rule_framework.organization_followup import FamilyScreen
from scripts import prepare_original_expansion as sources

vr, require, prior = sources.vr, sources.require, sources.prior
old, solver, trial = prior.old, prior.s, prior.t
LOCAL, ROOT, ARMS = sources.LOCAL, sources.ROOT, prior.ARMS
save = old.save
RUBRIC = Path("experiments/solver_transfer/original_rubric.md")
CORE = ("pure", *sources.tree.rag.ARMS, *sources.original.ARMS)
SKILL = ("skill120b", "skillexpert")


def register(screening, criteria):
    provenance = vr.read(LOCAL / "source_pool.json")
    pool = provenance["sources"]
    assessments = vr.read(screening)["records"]
    judgements = {r["id"]: r for r in vr.read(criteria)["records"]}
    parent = vr.read(prior.LOCAL / "plan.json")
    original_ids = [r["id"] for r in parent["rows"]]
    require(vr.sha(prior.LOCAL / "plan.json") == provenance["parent"]
            and vr.sha(RUBRIC) == parent["rubric"]
            and parent["seeds"] == list(trial.SEEDS), "Changed nine-question baseline")
    additions, exclusions = [], {}
    for r in assessments:
        sid = r["source_id"]
        if r["status"] == "original":
            require(sid in original_ids, sid)
        elif r["status"] != "eligible":
            exclusions[sid] = r["reason"]
        elif sid not in pool:
            exclusions[sid] = "120B 建库记录含第二次修复调用，不能确认全部文字均出自首审。"
        elif judgements[sid]["status"] != "ready":
            exclusions[sid] = judgements[sid]["rubric"]
        else:
            source = pool[sid]["submission"]
            rubric = judgements[sid]
            require(rubric["question"] == source["question"]
                    and rubric["reference"] == source[sources.original.OFFICIAL[0]]
                    and rubric["marking"] == source[sources.original.OFFICIAL[1]], sid)
            additions.append(sid)
    ids = [*original_ids, *sorted(additions)]
    texts = [dict(id=sid, question=pool[sid]["submission"]["question"]) for sid in ids]
    for item in texts:
        require(not FamilyScreen([r for r in texts if r != item]).matches(item), item["id"])
    prior_ids = {r["source_id"] for r in assessments if r["status"] == "original"}
    require(prior_ids == set(original_ids) and len(ids) == len(set(ids)), "Cohort changed")
    for path in (screening, criteria):
        save(LOCAL / path.name, vr.read(path))
    judge = vr.read(prior.LOCAL / "judge.json") + [
        dict(index=i, **judgements[sid]) for i, sid in enumerate(ids[9:], 10)
    ]
    save(LOCAL / "judge.json", judge)
    save(LOCAL / "registration.json", dict(
        ids=ids, original=original_ids, exclusions=exclusions,
        screening=vr.sha(screening), criteria=vr.sha(criteria),
        rubric=vr.sha(RUBRIC), judge=vr.sha(LOCAL / "judge.json"),
        source_pool=vr.sha(LOCAL / "source_pool.json"), seeds=parent["seeds"],
        qualification="All six nonempty, bound materials. Record every missing author or auxiliary match before unblinding.",
        arms=list(ARMS), parent=provenance["parent"], corrected_parent=provenance["corrected_parent"],
    ))


def ready_batch(batch, skills_path):
    reg = vr.read(LOCAL / "registration.json")
    pool_path = LOCAL / "source_pool.json"
    require(vr.sha(pool_path) == reg["source_pool"] and vr.sha(LOCAL / "judge.json") == reg["judge"], "Source drift")
    pool = vr.read(pool_path)["sources"]
    if skills_path is None:
        routes = vr.read(prior.fixed.BLIND / "expert_skill_trial/routes.json")
        old_sources = {v["source"] for v in routes.values()}
        supplements = vr.read(prior.fixed.OUT / "original/authors.json")
        old_sources.update(r["source"] for r in supplements.values())
        skills = {}
        for sid in sorted(old_sources.intersection(reg["ids"][9:])):
            a, b, jobs = prior.skills(sid, pool[sid]["submission"]["question"], Path("results"))
            skills[sid] = dict(skill120b=a, skillexpert=b, jobs=jobs)
    else:
        skills = vr.read(skills_path)
    rows = []
    require(skills and set(skills) <= set(reg["ids"][9:]), "Unexpected sources")
    supplemental = batch == "supplement"
    if supplemental:
        approved = vr.read(LOCAL / "authoring_supplement/registration.json")["sources"]
        focus = vr.read(LOCAL / "authoring_supplement/writer_jobs.json")["evidence"]
        require(set(skills) == {sid for sid, spec in focus.items() if spec["jobs"]}
                and set(approved) == set(focus) and len(approved) == 24, "Incomplete supplemental cohort")
        for sid in set(approved) - set(skills):
            skills[sid] = {"jobs": [], "missing": "No verified whole source-error passage", "review": focus[sid]["review"]}
    for sid in sorted(skills):
        packet, both = pool[sid], skills[sid]
        row = dict(index=reg["ids"].index(sid) + 1, id=sid,
                   messages=trial.solver_messages(packet["submission"]),
                   **{name: packet[name] for name in (*sources.tree.rag.ARMS, *sources.original.ARMS)},
                   **{name: both[name] for name in ("skill120b", "skillexpert") if name in both})
        required = (*sources.tree.rag.ARMS, *sources.original.ARMS) if supplemental else ARMS[1:]
        require(all(row[k].strip() for k in required) and all(row[k].strip() for k in ARMS[1:] if k in row), sid)
        rows.append(row)
    out = LOCAL / batch
    save(out / "skill_evidence.json", skills)
    cnt = min(6 if supplemental else 3, len(rows))
    order = [r["index"] for r in sorted(rows, key=lambda r: -sum(len(str(v)) for v in r.values()))]
    plan = dict(rows=rows, shards={str(i): order[i::cnt] for i in range(cnt)},
                registration=vr.sha(LOCAL / "registration.json"), skill_evidence=vr.sha(out / "skill_evidence.json"),
                **{k: reg[k] for k in ("seeds", "judge", "rubric")})
    expected = sum(3 * (1 + sum(k in r for k in ARMS[1:])) for r in rows)
    require(len(old.jobs(plan, ARMS)) == expected, "Missing treatment")
    save(out / "plan.json", plan)
    print(batch, len(rows), vr.sha(out / "plan.json"))


def wave(name):
    """Run independent, final-identical prompts as soon as their inputs are sealed."""
    reg = vr.read(LOCAL / "registration.json")
    root = LOCAL / name
    if name == "supplement_core":
        registered = vr.read(LOCAL / "authoring_supplement/registration.json")
        require(registered["cohort"] == vr.sha(LOCAL / "registration.json"), "Different question registry")
        path = LOCAL / "source_pool.json"
        require(vr.sha(path) == reg["source_pool"], "Changed historical material")
        pool = vr.read(path)["sources"]
        arms = CORE
        rows = [dict(index=reg["ids"].index(sid) + 1, id=sid, messages=trial.solver_messages(pool[sid]["submission"]),
                     **{a: pool[sid][a] for a in arms if a != "pure"}) for sid in sorted(registered["sources"])]
        evidence = dict(pool=reg["source_pool"], supplemental=vr.sha(LOCAL / "authoring_supplement/registration.json"))
    else:
        require(name == "supplement_skills", "Unexpected wave")
        final = vr.read(LOCAL / "supplement/plan.json")
        arms = SKILL
        rows = [{k: v for k, v in r.items() if k in ("index", "id", "messages", *arms)}
                for r in final["rows"] if any(a in r for a in arms)]
        evidence = dict(plan=vr.sha(LOCAL / "supplement/plan.json"), skill_evidence=final["skill_evidence"])
    order = [r["index"] for r in sorted(rows, key=lambda r: -len(str(r)))]
    count = min(6, len(order))
    require(count and len(order) == len(set(order)), "Empty or duplicate supplemental wave")
    save(root / "skill_evidence.json", evidence)
    plan = dict(rows=rows, shards={str(i): order[i::count] for i in range(count)}, active_arms=list(arms),
                registration=vr.sha(LOCAL / "registration.json"), skill_evidence=vr.sha(root / "skill_evidence.json"),
                **{k: reg[k] for k in ("seeds", "judge", "rubric")})
    save(root / "plan.json", plan)
    print(name, len(old.jobs(plan, arms)), vr.sha(root / "plan.json"))


def join_waves(root, plan):
    expected = old.jobs(plan, ARMS)
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    mapping, blind, seen = {}, [], set()
    for wave_name, wave_arms in (("supplement_core", CORE), ("supplement_skills", SKILL)):
        directory = root.parent / wave_name
        sub = vr.read(directory / "plan.json")
        require(sub["active_arms"] == list(wave_arms) and all(sub[k] == plan[k] for k in
                ("registration", "judge", "rubric", "seeds")), "Changed supplemental inputs")
        jobs = old.jobs(sub, wave_arms)
        items = vr.read(directory / "mapping.json")
        packets = vr.read(directory / "blind.json")
        require(set(items) == {p["id"] for p in packets} and set(items.values()) == set(jobs)
                and not (set(items) & mapping.keys()) and not (jobs.keys() & seen), "Overlapping or missing answers")
        mapping.update(items)
        blind.extend(packets)
        seen.update(jobs)
        for key, req in jobs.items():
            path = directory / "raw" / (key + ".json")
            require(req == expected[key] and vr.read(path)["request"] == req, "Unexpected actual prompt: " + key)
            link = raw / path.name
            if not link.exists():
                link.symlink_to(path)
            require(link.resolve() == path.resolve(), key)
    require(seen == set(expected), "Final joined panel is incomplete")
    save(root / "mapping.json", mapping)
    if not (root / "blind.json").exists():
        SystemRandom().shuffle(blind)
        save(root / "blind.json", blind)
    require({p["id"]: p for p in vr.read(root / "blind.json")} == {p["id"]: p for p in blind}, "Blind packet drift")


def run_on_idle_gpu(folder, destination, solve, writer_attempt=None):
    """A detached CPU worker starts its real shard only after finding an unused card."""
    while True:
        require(not (destination / "STOP").exists(), "Queue cancelled")
        snapshot = solver.host.resources()
        require(snapshot["disk_free_bytes"] > 10**10, "Insufficient space")
        writer_card = None
        if (writer_attempt and (writer_attempt / "queue.json").exists()
                and not any((writer_attempt / f).exists() for f in ("deployment.json", "exit.json"))):
            writer_slot = solver.host.idle_card(dict(snapshot, gpus=[r for r in snapshot["gpus"] if int(r[0]) in (4, 5, 6, 7)]))
            writer_card = int(writer_slot[0]) if writer_slot else None
        for row in snapshot["gpus"]:
            if int(row[0]) == writer_card or not solver.host.idle_card(dict(snapshot, gpus=[row])):
                continue
            gpu = int(row[0])
            with (solver.host.HOT / "locks" / f"original_expansion_dispatch_{gpu}.lock").open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                current = solver.host.resources()
                if not solver.host.idle_card(dict(current, gpus=[v for v in current["gpus"] if int(v[0]) == gpu])):
                    continue
                try:
                    return solve(gpu)
                except (BlockingIOError, ValueError) as exc:
                    if (folder / "deployment.json").exists() or (
                        not isinstance(exc, BlockingIOError) and str(exc) not in {"GPU changed", "No idle GPU or space"}
                    ):
                        raise
        vr.atomic(folder / "queue.json", dict(state="waiting_for_idle_card", time=time.time()))
        time.sleep(15)


def execute(batch, stage, digest, attempt, mode, gpu):
    require(batch.isidentifier(), "Invalid batch")
    with patch.multiple(prior.rag, LOCAL=LOCAL, ROOT=ROOT):
        prior.rag.configure_node()
        base = prior.rag.ROOT
    solver.check_host()
    root = base / batch
    path = root / "plan.json"
    plan = vr.read(path)
    require(mode in ("run", "confirm") and vr.sha(path) == digest
            and vr.sha(base / "registration.json") == plan["registration"]
            and vr.sha(base / "judge.json") == plan["judge"]
            and vr.sha(root / "skill_evidence.json") == plan["skill_evidence"], "Inputs changed")
    signature = vr.digest([batch, stage, digest, attempt, gpu, vr.sha(Path(__file__))])
    destination = root / stage

    def action(folder):
        arms = tuple(plan.get("active_arms", ARMS))
        with patch.multiple(trial, OUT=root, ARMS=arms), patch.object(solver, "jobs", old.jobs):
            if stage == "collect":
                trial.collect(plan)
            elif stage == "join":
                require(batch == "supplement", batch)
                join_waves(root, plan)
            else:
                require(stage in {"shard" + k for k in plan["shards"]}, "Unexpected stage")
                shard = int(stage[5:])
                save(destination / "plan.json", trial.shard_plan(plan, shard))
                port = {"historical": 19311, "authored": 19321, "supplement_core": 19331,
                        "supplement_skills": 19341}[batch] + shard

                def solve(index):
                    with patch.multiple(solver, PORT=port, URL=f"http://127.0.0.1:{port}",
                                        service=partial(solver.service, gpu_indices=[index])):
                        solver.generate(folder, destination, arms, continuous=True)

                if gpu == "auto":
                    writer_attempt = base / "authoring_supplement/production/attempts/1" if base == ROOT else None
                    run_on_idle_gpu(folder, destination, solve, writer_attempt)
                else:
                    solve(int(gpu))

    solver.detached(destination, int(attempt), signature, action, mode == "confirm", check_host=solver.check_host)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "register":
        register(*map(Path, args))
    elif cmd == "freeze":
        ready_batch(args[0], Path(args[1]) if len(args) > 1 else None)
    elif cmd == "wave":
        wave(*args)
    elif cmd == "execute":
        execute(*args)
    else:
        raise SystemExit("Use register, freeze or execute")

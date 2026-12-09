"""Paired original-author trial. Never substitute missing rule material."""
from pathlib import Path
from unittest.mock import patch
import sys
import shutil

from scripts import run_solver_five_way as t

s, vr, require = t.solver, t.vr, t.require
save = t.sources.previous.immutable
OUT = t.author.ROOT / "solver_fixed33_1209"
LOCAL = Path("results") / OUT.name
ARMS = ("pure", "skillexpert", "ruleexpert")
original_jobs = s.jobs


def jobs(plan, arms=ARMS):
    requests = {}
    for row in plan["rows"]:
        selected = [a for a in arms if a == "pure" or row.get(a)]
        requests.update(original_jobs(dict(plan, rows=[row]), selected))
    return requests


def prepare(early=False):
    from scripts import prepare_fixed33_solver as f
    from scripts.match_fixed33_rules import MATCHES
    root = f.OUT / "original"
    pending = {x["original"] for x in vr.read(root / "authors.json").values()}
    ready = {a["index"] for a in vr.read(f.OUT / "audit.json")["rows"] if not pending.intersection(a["skills"])}
    require(len(ready) == 22, "Initial group changed")
    skills = vr.read(f.OUT / "draft.json" if early else root / "skill_candidates.json")
    if early:
        skills["rows"] = [r for r in skills["rows"] if r["index"] in ready]
    rules = {r["index"]: r for r in vr.read(root / "rule_candidates.json")["rows"]}
    rows = skills["rows"]
    require(len(rows) == (22 if early else 33) and len(rules) == 29 and skills["seeds"] == list(t.SEEDS), "Coverage")
    for row in rows:
        n = row["index"]
        row["grade"] = MATCHES[n][1]
        if n in rules:
            other = rules[n]
            require(row["id"] == other["id"] and row["messages"] == other["messages"], "Binding")
            row["ruleexpert"] = other["ruleexpert"]
    reuse = vr.read(f.OUT / "raw_reuse.json")
    ordered = sorted(rows, key=lambda r: -len(r["messages"][1]["content"]))
    initial = [r["index"] for r in ordered if r["index"] in ready]
    later = [r["index"] for r in ordered if r["index"] not in ready]
    shards = {str(i): initial[i::3] for i in range(3)}
    if not early:
        shards["3"] = later
    plan = dict(skills, shards=shards, reuse=reuse, rubric=vr.sha(Path("experiments/solver_transfer/rubric.md")),
                judge=vr.sha(f.OUT / "judge_questions.json"))
    require(len(reuse) == 12 and set(reuse) <= set(jobs(plan)), "Reused answers drift")
    if early:
        save(LOCAL / "early.json", plan)
        print(vr.sha(LOCAL / "early.json"))
        return
    first = vr.read(LOCAL / "early.json")
    require(len(jobs(plan)) == 285 and all(jobs(plan)[k] == v for k,v in jobs(first).items())
            and all(plan["shards"][k] == v for k,v in first["shards"].items())
            and all(plan[k] == first[k] for k in ("judge","rubric","reuse")), "Initial requests changed")
    save(LOCAL / "plan.json", plan)
    print(vr.sha(LOCAL / "plan.json"))


def solve(folder, plan, shard, gpu):
    directory = OUT / f"shard{shard}"
    requests = jobs(t.shard_plan(plan, shard))
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    for key in requests.keys() & plan["reuse"].keys():
        item = plan["reuse"][key]
        path = Path(item["file"])
        require(key.endswith("-pure") and vr.sha(path) == item["sha256"]
                and vr.read(path)["request"] == requests[key], "Reuse mismatch")
        dest = raw / (key + ".json")
        if not dest.exists():
            shutil.copyfile(path, dest)
        require(vr.sha(dest) == item["sha256"], "Reused raw changed")
    with patch.object(t, "ARMS", ARMS), patch.object(s, "jobs", jobs):
        t.solve(folder, directory, plan, shard, gpu)


def collect(plan):
    with patch.object(t, "OUT", OUT), patch.object(t, "ARMS", ARMS), patch.object(s, "jobs", jobs):
        t.collect(plan)


def score(plan):
    grades = vr.read(OUT / "grades.json")
    keys = vr.read(OUT / "mapping.json")
    blind = vr.read(OUT / "blind.json")
    require(vr.sha(OUT / "blind.json") == grades["blind"] and grades["rubric"] == plan["rubric"]
            and grades["judge"] == plan["judge"], "Grade binding")
    requests = jobs(plan)
    require(set(grades["marks"]) == set(keys) == {b["id"] for b in blind}
            and set(keys.values()) == set(requests) and len(blind) == len(keys) == 285, "Incomplete")
    answers = {}
    for b in blind:
        key = keys[b["id"]]
        rec = vr.read(OUT / "raw" / f"{key}.json")
        mark = grades["marks"][b["id"]]
        require(rec["request"] == requests[key] and b["index"] == int(key.split("-")[0])
                and rec["response"]["choices"][0]["message"]["content"] == b["answer"]
                and type(mark) is bool, "Replay mismatch")
        answers[key] = mark
    result = {}
    for name, arm, group in [("skills", "skillexpert", "直辅缺"), ("rules", "ruleexpert", "直辅"),
                             ("direct", "ruleexpert", "直"), ("partial", "ruleexpert", "辅"),
                             ("skills_matched", "skillexpert", "直辅")]:
        ids = [r["index"] for r in plan["rows"] if r["grade"] in group]
        a, b = [[[answers[f"{i}-{seed}-{k}"] for seed in plan["seeds"]] for i in ids]
                for k in ("pure", arm)]
        result[name] = dict(indices=ids, pure=sum(map(sum, a)), aided=sum(map(sum, b)),
                            total=3*len(ids), paired=t.paired(a, b), counts=list(zip(map(sum,a),map(sum,b))))
    save(OUT / "result.json", dict(plan=vr.sha(OUT / "plan.json"), grades=vr.sha(OUT / "grades.json"),
                                   results=result))


if __name__ == "__main__":
    if sys.argv[1:] in (["prepare"], ["early"]):
        prepare(sys.argv[1] == "early")
    else:
        stage, sha, attempt, mode, gpu = sys.argv[1:]
        s.check_host()
        release = OUT / ("early.json" if stage in ("shard0","shard1","shard2") else "plan.json")
        require(vr.sha(release) == sha and mode in ("run", "confirm"), "Plan drift")
        plan = vr.read(release)
        directory = OUT / stage
        if stage.startswith("shard"):
            action = lambda folder: solve(folder, plan, int(stage[-1]), int(gpu))
        else:
            action = lambda folder: {"collect": collect, "score": score}[stage](plan)
        signature = vr.digest([stage, sha, gpu, vr.sha(Path(__file__)),
                               vr.sha(OUT / "grades.json") if stage == "score" else ""])
        s.detached(directory, int(attempt), signature, action, mode == "confirm", check_host=s.check_host)

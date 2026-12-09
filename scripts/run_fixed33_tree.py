"""Run additional arms against the unchanged fixed-33 primary answers."""
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import run_fixed33_solver as old

t, s, vr, require = old.t, old.s, old.vr, old.require
OUT = t.author.ROOT / "fixed33_tree"
ARMS = ("skill120b", "rule120b", "treeexpert")


def replay(root, plan, arms):
    grades = vr.read(root / "grades.json")
    blind = vr.read(root / "blind.json")
    mapping = vr.read(root / "mapping.json")
    requests = old.jobs(plan, arms)
    require(grades["blind"] == vr.sha(root / "blind.json")
            and all(grades[k] == plan[k] for k in ("judge", "rubric")), "Grade binding changed")
    require(len(mapping) == len(requests) == len(blind)
            and set(mapping.values()) == set(requests)
            and set(mapping) == set(grades["marks"]) == {b["id"] for b in blind}, "Incomplete panel")
    answers = {}
    for response in blind:
        ident = response["id"]
        key = mapping[ident]
        item = vr.read(root / "raw" / (key + ".json"))
        mark = grades["marks"][ident]
        require(item["request"] == requests[key] and item["response"]["model"] == s.MODEL
                and response["index"] == int(key.split("-")[0])
                and response["answer"] == item["response"]["choices"][0]["message"]["content"]
                and type(mark) is bool, "Receipt mismatch")
        answers[key] = mark
    return answers


def summarize(plan, answers, same_source):
    result = {}
    for label, arms, subset in [
        ("all_skills", ("skill120b", "skillexpert"), None),
        ("tree120b", ("rule120b",), None),
        ("common", ARMS + ("skillexpert",), None),
        ("same_history", ("rule120b", "treeexpert"), same_source),
    ]:
        ids = [q["index"] for q in plan["rows"]
               if all(k in q for k in arms if k in ARMS) and (subset is None or q["index"] in subset)]
        require(ids, "Missing comparison")
        values = {arm: [[answers[f"{i}-{seed}-{arm}"] for seed in plan["seeds"]] for i in ids]
                  for arm in ("pure", *arms)}
        counts = {arm: list(map(sum, rows)) for arm, rows in values.items()}
        stats = {arm: t.paired(values["pure"], values[arm]) for arm in arms}
        if "treeexpert" in arms:
            stats["treeexpert_vs_rule120b"] = t.paired(values["rule120b"], values["treeexpert"])
        result[label] = dict(indices=ids, counts=counts, correct={k:sum(v) for k,v in counts.items()},
                             total=len(ids)*len(plan["seeds"]), paired=stats)
    return result


def score(plan):
    prior = vr.read(old.OUT / "plan.json")
    review = vr.read(OUT / "review.json")
    require(plan["prior"] == vr.sha(old.OUT / "plan.json")
            and plan["review"] == vr.sha(OUT / "review.json")
            and all(prior[k] == plan[k] for k in ("judge", "rubric", "seeds"))
            and old.jobs(prior, ("pure",)) == old.jobs(plan, ("pure",))
            and vr.sha(old.OUT / "grades.json") == vr.read(old.OUT / "result.json")["grades"],
            "Baseline or review changed")
    answers = replay(old.OUT, prior, old.ARMS)
    answers.update(replay(OUT, plan, ARMS))
    same = {r["index"] for r in review["rows"] if "treeexpert" in r and
            r["treeexpert"]["source"] == r["rule120b"]["source"]}
    old.save(OUT / "result.json", dict(plan=vr.sha(OUT/"plan.json"), grades=vr.sha(OUT/"grades.json"),
             prior=plan["prior"], prior_grades=vr.sha(old.OUT/"grades.json"),
             results=summarize(plan, answers, same)))


def main():
    stage, sha, attempt, mode, gpu = sys.argv[1:]
    s.check_host()
    path = OUT / ("authors.json" if stage == "author" else "plan.json")
    require(vr.sha(path) == sha and mode in ("run", "confirm"), "Frozen input changed")
    plan = vr.read(path)
    sig = vr.digest([stage, sha, gpu, vr.sha(Path(__file__)),
                     vr.sha(OUT / "grades.json") if stage == "score" else ""])
    directory = OUT / stage

    def run(folder):
        if stage == "author":
            t.sources.production(folder, directory, plan["jobs"], sig)
        elif stage.startswith("shard"):
            with patch.object(t, "ARMS", ARMS), patch.object(s, "jobs", old.jobs):
                t.solve(folder, directory, plan, int(stage[-1]), int(gpu))
        elif stage == "collect":
            with patch.object(t, "OUT", OUT), patch.object(t, "ARMS", ARMS), patch.object(s, "jobs", old.jobs):
                t.collect(plan)
        elif stage == "score":
            score(plan)
        else:
            raise ValueError(stage)

    s.detached(directory, int(attempt), sig, run, mode == "confirm", check_host=s.check_host)


if __name__ == "__main__":
    main()

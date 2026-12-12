"""Score the two completed local checkers on their common 15-question, six-repeat panel."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts import run_reference_rag_priority as pilot
from scripts import timed_retrieval_runtime as runtime

vr, require = pilot.vr, pilot.require
SOURCE = pilot.BASE / "matched_materials_20261208"
OUT = pilot.BASE / "aligned_local_models_1212"
MODELS = ("qwen30b", "oss120b")


def replay(_folder):
    manifest = vr.read(SOURCE / "generation_manifest.json")
    plan = vr.read(SOURCE / "plan.json")
    require(vr.sha(SOURCE / "generation_manifest.json") == plan["inputs"]["generation_manifest.json"]
            and vr.read(SOURCE / "same_source_binding_audit.json")["passed"], "Unbound templates")
    totals, proof = {}, {}
    previous = vr.read(SOURCE / "analysis/local_models_completed.json")
    previous_rows = {(x["model_key"], x["arm"]): x["pooled"] for x in previous["rows"]}
    for model in MODELS:
        totals[model] = {arm: Counter() for arm in manifest["arms"]}
        jobs = sorted((j for j in manifest["jobs"] if j["model_key"] == model and j["track"] == "primary16k"),
                      key=lambda j: j["replica"])
        require(len(jobs) == 6 and {j["replica"] for j in jobs} == set(range(6)), "Wrong repetitions")
        for job in jobs:
            report_path = SOURCE / "reports" / (job["name"] + ".json")
            report = vr.read(report_path)
            require(report["job"] == job and job["ids"] == manifest["ids"] and len(job["ids"]) == 15,
                    "Different cohort")
            proof[job["name"]] = dict(report=vr.sha(report_path), receipts={})
            for arm in manifest["arms"]:
                records = {r["id"]: r for r in report["details"][arm]}
                require(set(records) == set(job["ids"]), "Missing graded question")
                for sid, rec in records.items():
                    folder = SOURCE / "samples" / job["name"] / sid
                    rawdir = folder / "requests" / arm
                    request, raw = vr.read(rawdir / "request.json"), vr.read(rawdir / "raw.json")
                    publications = vr.read(folder / "publications.json")[arm]
                    require(request["messages"] == manifest["templates"][sid][arm]
                            and request["model"] == raw["model"] == job["model"]
                            and request["max_tokens"] == 16384 and request["temperature"] == 0
                            and request["top_p"] == 1 and len(publications) == rec["published"],
                            f"{job['name']} {sid} {arm}")
                    totals[model][arm].update({k: rec[k] for k in ("hits", "published", "gt")})
                    proof[job["name"]]["receipts"][sid + "/" + arm] = [
                        vr.sha(rawdir / "request.json"), vr.sha(rawdir / "raw.json")]
    for model, arms in totals.items():
        for arm, counts in arms.items():
            h, p, g = (counts[k] for k in ("hits", "published", "gt"))
            require(g == 330 and p > 0, "Changed denominator")
            counts.update(dict(precision=h/p, recall=h/g, f1=2*h/(p+g)))
            original = previous_rows[model, arm]
            require(original["hits"] == h and original["published"] == p and original["gold"] == g
                    and abs(original["f1"] - counts["f1"]) < 1e-12, "Published F1 did not replay")
    pilot.write(OUT / "receipt.json", proof)
    pilot.write(OUT / "result.json", dict(questions=15, repeats=6, source_matched_questions=15,
                accepted_requests=sum(len(v["receipts"]) for v in proof.values()), new_generation_calls=0,
                denominator="all_published", groups=totals, pairs=previous["comparisons"],
                receipts_sha256=vr.sha(OUT / "receipt.json"), parent_plan=vr.sha(SOURCE / "plan.json")))


def contrasts(_folder):
    import numpy as np
    from scripts import summarize_aligned_checkers as stats

    release = vr.read(OUT/"result.json")
    proof = vr.read(OUT/"receipt.json")
    require(release["receipts_sha256"] == vr.sha(OUT/"receipt.json"), "Changed input receipt")
    manifest = vr.read(SOURCE/"generation_manifest.json")
    arms = ["pure", *(a for a in manifest["arms"] if a!="pure")]
    ids = manifest["ids"]
    idx = {s:i for i,s in enumerate(ids)}
    tests = {}
    for model in MODELS:
        counts = {arm:np.zeros((len(ids),3), dtype=int) for arm in arms}
        for job in manifest["jobs"]:
            if job["model_key"] != model or job["track"] != "primary16k":
                continue
            file = SOURCE/"reports"/(job["name"]+".json")
            require(proof[job["name"]]["report"] == vr.sha(file), "Changed published judge report")
            details = vr.read(file)["details"]
            for arm in arms:
                require(len(details[arm]) == len(ids) == len({r["id"] for r in details[arm]}), "Unpaired rows")
                for row in details[arm]:
                    counts[arm][idx[row["id"]]] += [row["hits"],row["published"],row["gt"]]
        require(all(abs(stats.f1(v.sum(0))-release["groups"][model][a]["f1"])<1e-12
                    for a,v in counts.items()), "Published micro-F1 differs")
        for left,right in combinations(arms,2):
            tests[model+"/"+right+"__vs__"+left] = stats.paired(counts[left],counts[right])
    order = sorted(tests,key=lambda k:tests[k]["two_sided_p"])
    floor=0.0
    for i,k in enumerate(order):
        floor=max(floor,min(1.0,tests[k]["two_sided_p"]*(len(order)-i)))
        tests[k]["holm_p"]=floor
    pilot.write(OUT/"contrasts.json",dict(result=vr.sha(OUT/"result.json"), independent_questions=len(ids),
                repeats_per_question=6, tests=tests, adjustment="Holm across 30 paired local-model contrasts",
                interpretation="Exploratory on exposed questions. Materials, models and prompts follow the signed reports."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--contrasts", action="store_true")
    args = parser.parse_args()
    sig = vr.digest([vr.sha(Path(__file__)), vr.sha(SOURCE / "plan.json"),args.contrasts])
    runtime.detached(OUT/"contrasts" if args.contrasts else OUT, args.attempt, sig,
                     contrasts if args.contrasts else replay, args.confirm)

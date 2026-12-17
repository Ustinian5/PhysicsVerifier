"""Score sealed terminal decisions only. Primary comparison is joint minus checks."""
from collections import Counter

import numpy as np

from rule_framework.verified_resume import digest, read, sha
from scripts import isolated33, judge33_review as review, score_local_judge33 as stats

base, require = review.base, review.require
SPEC = review.attribution.run.read_plan_rules()
EFFECTS = (("joint", "checks"), ("prior", "independent"), ("checks", "independent"),
           ("joint", "prior"), ("joint", "masked"), ("masked", "checks"), ("joint", "detailed"))
# Exact agreements with judge1 by paper in original panel order. This is sufficient
# for paired paper resampling without deploying the historic prediction archives.
# tests/test_score_review33.py reconstructs the counts from those archives.
HISTORY = {
    "consensus": [5, 3, 8, 5, 1, 3, 3, 9, 22, 5, 5, 13, 1, 5, 5, 2, 4, 5, 6, 8, 18, 4, 19, 4, 5, 6, 2, 7, 9, 8, 10, 7, 2],
    "attribution": [2, 4, 9, 7, 1, 3, 2, 9, 26, 5, 6, 10, 1, 4, 12, 1, 3, 5, 5, 7, 21, 4, 17, 4, 5, 2, 5, 5, 9, 8, 9, 7, 2],
    "calibrated": [5, 3, 8, 7, 1, 3, 2, 10, 22, 5, 6, 11, 1, 5, 12, 1, 4, 5, 5, 8, 20, 4, 17, 4, 5, 2, 5, 5, 9, 8, 10, 7, 2],
}
CONSENSUS_LIMITS = dict(max_error=0.048484848484848464, max_contrast_error=0.05662631154156572)
REFERENCE_HASH = "e3fa48b332739438f848f088a045250cf7b6b04d112e07e614ec5b14473c6370"


def load_references(rows, panel):
    """Prepare the separate scoring input from the sealed local archives."""
    path = isolated33.SOURCE / "codex.json"
    require(sha(path) == isolated33.BOUND["codex"], "Bundled ratings changed")
    references = {j: {k: base.lines.validate(rows[panel["jobs"][k]["i"] - 1], raw)
                      for k, raw in decisions.items()} for j, decisions in read(path).items()}
    references["isolated"] = read(isolated33.ROOT / "complete_ratings.json")
    require(digest(references) == REFERENCE_HASH, "Changed references")
    return references


def transitions(keys, detailed, terminal, reference):
    """Separate recovery with no usable draft from changes to an actual judgment."""
    groups = {g: Counter() for g in ("exact", "remove", "add", "swap", "no_draft")}
    for k in keys:
        old, target = stats.targets(detailed[k]), stats.targets(reference[k])
        group = ("no_draft" if review.draft(detailed[k]) is None else
                 "exact" if old == target else "remove" if old > target else "add" if old < target else "swap")
        result = stats.outcome(reference[k], terminal[k])
        groups[group]["total"] += 1
        groups[group]["correct"] += int(result.startswith("exact_"))
        groups[group]["unusable"] += int(result == "unusable")
    for g in groups.values():
        g["rate"] = g["correct"] / g["total"] if g["total"] else None
    gains = sum(groups[g]["correct"] for g in ("remove", "add", "swap"))
    retained = groups["exact"]["correct"]
    return dict(by_need=groups, improved=gains, worsened=groups["exact"]["total"] - retained,
                retained=retained, still_wrong=sum(groups[g]["total"] for g in ("remove", "add", "swap")) - gains)


def paper_delta(tallies, sizes, draws):
    # Resample whole papers. The number of diagnoses per draw varies.
    differences = tallies[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(delta=float(tallies.sum() / sizes.sum()), ci=stats.interval(differences),
                by_paper=tallies.tolist())


def comparison(panel, ratings, grades, reader, peer, *, omit_23=False):
    papers = [i for i in range(1, 34) if not (omit_23 and i == 23)]
    keys = sorted(k for k, j in panel["jobs"].items() if j["i"] in papers)
    indices = np.array([papers.index(panel["jobs"][k]["i"]) for k in keys])
    sizes = np.bincount(indices, minlength=len(papers))
    draws = np.random.default_rng(base.SEED).integers(len(papers), size=(SPEC["bootstrap"], len(papers)))
    weights = np.array([np.bincount(d, minlength=len(papers)) for d in draws])
    ref = {k: dict(ratings[reader][k], sid=panel["jobs"][k]["i"]) for k in keys}
    exact, methods = {}, {}
    for name, decisions in ratings.items():
        if name == reader:
            continue
        good = [stats.outcome(ref[k], decisions[k]).startswith("exact_") for k in keys]
        exact[name] = np.array(good, dtype=int)
        rel = stats.rel_scores(SPEC, grades[name], grades[reader], weights)
        for item in rel["contrasts"].values():
            item["same_direction"] = bool(np.sign(item["gain"]) == np.sign(item["reference"]))
        methods[name] = dict(scores=stats.panel_counts(keys, decisions, ref), relative=rel)
        if name in review.CONDITIONS:
            methods[name]["changes"] = transitions(keys, ratings["detailed"], decisions, ref)

    def per_paper(values):
        return np.bincount(indices, weights=values, minlength=len(papers)).astype(int)

    effects = {}
    for left, right in (*EFFECTS, ("joint", peer)):
        delta = exact[left] - exact[right]
        effects[left + "-" + right] = dict(paper_delta(per_paper(delta), sizes, draws),
                                          improved=int((delta > 0).sum()), worse=int((delta < 0).sum()))
    interaction = exact["joint"] - exact["checks"] - exact["prior"] + exact["independent"]
    effects["interaction"] = paper_delta(per_paper(interaction), sizes, draws)
    if reader == "judge1" and not omit_23:
        for name, historical in HISTORY.items():
            effects["joint-" + name] = paper_delta(per_paper(exact["joint"]) - historical, sizes, draws)
    positive_delta = (methods["joint"]["scores"]["positive_agreement"] -
                      methods["checks"]["scores"]["positive_agreement"])
    return dict(peer=peer, methods=methods, effects=effects, positive_delta=positive_delta,
                papers=len(papers), diagnoses=len(keys))


def gates(main, accepted):
    joint, effects = main["methods"]["joint"], main["effects"]
    rel, changes = joint["relative"], joint["changes"]
    primary = dict(improves=effects["joint-checks"]["ci"][0] > 0,
                   retains=main["positive_delta"] >= -SPEC["max_positive_drop"],
                   acceptance=accepted["joint"] and accepted["checks"])
    expansion = dict(primary=all(primary.values()), net_repairs=changes["improved"] > changes["worsened"],
                     beats_calibrated=joint["scores"]["strict"] > sum(HISTORY["calibrated"]),
                     **{k: rel[k] <= limit for k, limit in CONSENSUS_LIMITS.items()})
    replication = dict(acceptance=all(accepted[k] for k in ("joint", "judge1", "judge2")),
                       noninferior=effects["joint-judge2"]["ci"][0] > -SPEC["noninferiority"],
                       f1=rel["max_error"] <= SPEC["max_f1_gap"],
                       gains=rel["max_contrast_error"] <= SPEC["max_gain_gap"])
    return dict(primary=primary, expansion=expansion, replication=replication,
                supports_review=all(primary.values()), expand=all(expansion.values()),
                reproduces_on_dev=all(replication.values()))


def score(rows, panel, answers, detailed, references):
    require(digest(rows) == "107d6427a79cb5e03d0f4989bf0a94eaea9df016b5c986ce89975eaf51444585"
            and digest(panel) == "7b0f668b2f79b864479342fb4e7d13b7e8bdb0a50ce725e29b9d92b3b6ab4aa9",
            "Different fixed panel")
    require(digest(references) == REFERENCE_HASH and digest(detailed) ==
            "497fd3b6bb8fb806c230bcc2ddd3e8dfc9969bbda93ad6056d1bde26b88f8b93", "Changed controls")
    require(answers.keys() == review.CONDITIONS.keys() and
            all(ds.keys() == panel["jobs"].keys() for ds in answers.values()), "Incomplete terminal decisions")
    for k, old in detailed.items():
        if review.draft(old) is None:
            require(answers["prior"][k] == answers["independent"][k] and
                    answers["joint"][k] == answers["checks"][k] == answers["masked"][k],
                    "Different responses for identical requests")
    ratings = dict(answers, detailed=detailed, **references)
    grades = {m: base.grade(rows, panel, d) for m, d in ratings.items()}
    accepted = {m: g["release"]["formal_metrics_released"] for m, g in grades.items()}
    comparisons = {ref: comparison(panel, ratings, grades, ref, peer) for ref, peer in
                   (("judge1", "judge2"), ("judge2", "judge1"), ("isolated", "judge1"))}
    main = comparisons["judge1"]
    require([main["methods"][m]["scores"]["strict"] for m in ("judge2", "isolated", "detailed")]
            == [290, 279, 181], "Changed control agreements")
    reduced = {}
    for m, grade in grades.items():
        details = {a: items[:22] + items[23:] for a, items in grade["details"].items()}
        reduced[m] = dict(details=details, totals={a: base.step_match.summarize(d) for a, d in details.items()})
    sensitivity = comparison(panel, ratings, reduced, "judge1", "judge2", omit_23=True)
    return dict(study=SPEC, seed=base.SEED, human_gold=False, primary="joint-checks",
                papers=len(rows), roots=sum(len(r["gt"]) for r in rows), diagnoses=len(panel["jobs"]),
                submissions=len(panel["groups"]), published=sum(len(g["keys"]) for g in panel["groups"]),
                references=digest(references), answers=digest(answers), grades=digest(grades),
                release={m: g["release"] for m, g in grades.items()}, accepted=accepted,
                totals={m: g["totals"] for m, g in grades.items()}, comparisons=comparisons,
                without_paper_23=sensitivity, gates=gates(main, accepted))


def after_inference():
    """Run the CPU stage as a detached dependency of a single inference attempt."""
    import argparse
    import time
    from scripts import run_review33 as job

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("wait", "confirm"))
    parser.add_argument("--inference", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    parent, _, guard = job.run.model.host()
    out = parent.parent / job.NAME
    packet, _ = job.verify(out)
    source = out / "attempts" / str(args.inference)
    request = read(source / "disconnect_acceptance.json")
    sig = sha(out / "freeze.json")
    require(request["configuration_sha256"] == sig and request["passed"], "Unverified dependency")
    binding = digest([sig, sha(__file__), REFERENCE_HASH, request])

    def finish(folder):
        runtime = job.run.server.host.final.base.runtime
        while not (source / "exit.json").exists():
            require(not (out / "STOP").exists(), "Execution stopped")
            require(runtime.process_identity(request["pid"]) == request["process_start"],
                    "Inference supervisor stopped without a receipt")
            time.sleep(30)
        require(read(source / "exit.json")["code"] == 0 and
                read(source / "replay.json") == read(out / "sealed.json"), "Unsealed batch")
        job.score(out, folder, packet)

    job.run.runner.detached(out/"scoring", args.attempt, binding, finish, args.action == "confirm",
                            check_host=guard)


if __name__ == "__main__":
    after_inference()

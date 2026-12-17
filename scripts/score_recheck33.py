"""Score the sealed, fixed-nomination recheck against the original 33-paper panel."""
import numpy as np

from rule_framework.verified_resume import digest
from scripts import score_context33 as context, score_review33 as old

base, stats, require, SPEC = old.base, old.stats, old.require, old.SPEC
PRIOR = "a85e71a4fef5e6101df1909559d54c832a5065351884698660cb62c5de49d47e"
PRIOR_GRADE = "835a9c92a74e21ef27356f0820e2dede389646922702d74a3da60967c8ef65f4"
ARMS = ("main", "control")


def adjustments(prior, final, reference):
    """Count partial repairs at pair level, but award agreement only for complete sets."""
    pairs = {a: dict(corrected=0, harmed=0) for a in ("add", "remove")}
    actions = {a: dict(improved=0, worse=0, still_wrong=0) for a in ("add", "remove", "swap")}
    for key, expected in reference.items():
        before, after = prior[key], final[key]
        added = stats.targets(after) - stats.targets(before)
        removed = stats.targets(before) - stats.targets(after)
        if not (added or removed):
            continue
        wanted = stats.targets(expected)
        pairs["add"]["corrected"] += len(added & wanted)
        pairs["add"]["harmed"] += len(added - wanted)
        pairs["remove"]["corrected"] += len(removed - wanted)
        pairs["remove"]["harmed"] += len(removed & wanted)
        action = "swap" if added and removed else ("add" if added else "remove")
        correct = stats.outcome(expected, after).startswith("exact_")
        lost = stats.outcome(expected, before).startswith("exact_")
        actions[action]["improved" if correct else "worse" if lost else "still_wrong"] += 1
    return dict(pairs=pairs, diagnoses=actions)


def paired(delta, indices, sizes, draws):
    """Leave one paper out at a time. Denominators count unique diagnoses."""
    tallies = np.bincount(indices, weights=delta, minlength=len(sizes)).astype(int)
    omitted = tallies.sum() - tallies
    return dict(old.paper_delta(tallies, sizes, draws), improved=int((delta > 0).sum()),
                worse=int((delta < 0).sum()), net=int(delta.sum()),
                leave_one_out_net=omitted.tolist(),
                leave_one_out_delta=(omitted / (sizes.sum() - sizes)).tolist())


def comparison(panel, ratings, grades, reader, peer, draws, weights):
    keys = sorted(panel["jobs"])
    ref = {k: dict(ratings[reader][k], sid=panel["jobs"][k]["i"]) for k in keys}
    indices = np.array([ref[k]["sid"] - 1 for k in keys])
    sizes = np.bincount(indices, minlength=draws.shape[1])
    methods, exact = {}, {}
    for name, answers in ratings.items():
        if name == reader:
            continue
        exact[name] = np.array([int(stats.outcome(ref[k], answers[k]).startswith("exact_")) for k in keys])
        relative = stats.rel_scores(SPEC, grades[name], grades[reader], weights)
        for item in relative["contrasts"].values():
            item["same_direction"] = bool(np.sign(item["gain"]) == np.sign(item["reference"]))
        methods[name] = dict(scores=stats.panel_counts(keys, answers, ref),
                             pairs=context.pair_counts(ref, answers), relative=relative)
        if name in ARMS:
            methods[name]["adjustments"] = adjustments(ratings["prior"], answers, ref)

    effects = {}
    for left in ("main", "control", "main_strict", "control_strict"):
        for right in ("prior", peer):
            effects[left + "-" + right] = paired(exact[left] - exact[right], indices, sizes, draws)
        methods[left]["positive_delta"] = (methods[left]["scores"]["positive_agreement"] -
                                            methods["prior"]["scores"]["positive_agreement"])
    effects["main-control"] = paired(exact["main"] - exact["control"], indices, sizes, draws)
    return dict(peer=peer, methods=methods, effects=effects)


def gates(comparison, accepted):
    """Apply the predeclared gates to main only. Control cannot replace main."""
    methods, effects = comparison["methods"], comparison["effects"]
    relative = methods["main"]["relative"]
    primary = dict(improves=effects["main-prior"]["ci"][0] > 0,
                   retains=methods["main"]["positive_delta"] >= -SPEC["max_positive_drop"],
                   acceptance=accepted["main"] and accepted["prior"])
    replication = dict(acceptance=all(accepted[k] for k in ("main", "judge1", "judge2")),
                       noninferior=effects["main-judge2"]["ci"][0] > -SPEC["noninferiority"],
                       f1=relative["max_error"] <= SPEC["max_f1_gap"],
                       gains=relative["max_contrast_error"] <= SPEC["max_gain_gap"])
    return dict(primary=primary, replication=replication, supports_review=all(primary.values()),
                reproduces_on_dev=all(replication.values()), passes=all(primary.values()) and all(replication.values()))


def score(rows, panel, prior, arms, refs, failures):
    """Failures are sets of diagnosis keys with at least one failed new call per arm."""
    require(digest(rows) == "107d6427a79cb5e03d0f4989bf0a94eaea9df016b5c986ce89975eaf51444585"
            and digest(panel) == "7b0f668b2f79b864479342fb4e7d13b7e8bdb0a50ce725e29b9d92b3b6ab4aa9",
            "Different fixed panel")
    require(digest(prior) == PRIOR and digest(refs) == old.REFERENCE_HASH, "Changed prior or references")
    require(set(arms) == set(failures) == set(ARMS) and
            all(arms[a].keys() == prior.keys() and set(failures[a]) <= prior.keys() for a in ARMS),
            "Invalid recheck arms or failure keys")
    ratings = dict(prior=prior, **arms, **refs)
    affected = {}
    for a in ARMS:
        # Uncertain readings are valid. A failed request disqualifies the entire
        # diagnosis in this sensitivity view, even if another pair was corrected.
        failed = set(failures[a])
        ratings[a + "_strict"] = {k: base.fallback("Local recheck failed") if k in failed else v
                                    for k, v in arms[a].items()}
        affected[a] = dict(diagnoses=len(failed), by_group={})
        for group in base.ARMS:
            keys = [k for g in panel["groups"] if g["arm"] == group for k in g["keys"]]
            count = sum(k in failed for k in keys)
            affected[a]["by_group"][group] = dict(published=len(keys), affected=count, rate=count / len(keys))

    grades = {m: base.grade(rows, panel, d) for m, d in ratings.items()}
    require(digest(grades["prior"]) == PRIOR_GRADE, "Different baseline grade or publication order")
    accepted = {m: g["release"]["formal_metrics_released"] for m, g in grades.items()}
    for a in ARMS:
        # The strict release counts both inherited and new failures at each
        # publication, including repeated diagnoses across different groups.
        accepted[a] = accepted[a] and accepted[a + "_strict"]
    n = len(rows)
    draws = np.random.default_rng(base.SEED).integers(n, size=(SPEC["bootstrap"], n))
    weights = np.array([np.bincount(d, minlength=n) for d in draws])
    comparisons = {j: comparison(panel, ratings, grades, j, peer, draws, weights) for j, peer in
                   (("judge1", "judge2"), ("judge2", "judge1"), ("isolated", "judge1"))}
    primary = comparisons["judge1"]
    require([primary["methods"][m]["scores"]["strict"] for m in ("prior", "judge2", "isolated")]
            == [220, 290, 279], "Changed control agreements")
    return dict(study=SPEC, seed=base.SEED, human_gold=False, primary="main-prior", papers=n,
                roots=sum(len(r["gt"]) for r in rows), diagnoses=len(panel["jobs"]),
                submissions=len(panel["groups"]), published=sum(len(g["keys"]) for g in panel["groups"]),
                references=digest(refs), prior=digest(prior), answers=digest(arms), grades=digest(grades),
                failures=digest({a: sorted(failures[a]) for a in ARMS}), affected=affected,
                release={m: g["release"] for m, g in grades.items()}, accepted=accepted,
                totals={m: g["totals"] for m, g in grades.items()}, comparisons=comparisons,
                gates=gates(primary, accepted))

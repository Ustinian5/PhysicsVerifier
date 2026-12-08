"""Replay all raw answers and unblind locked final-answer grades on the server."""

import itertools
import random
import sys
from pathlib import Path

from scripts.run_solver_transfer import (
    ARMS,
    OUT,
    PLAN,
    check_host,
    detached,
    jobs,
    require,
    vr,
)


def paired(a, b):
    pairs = [(x, y) for left, right in zip(a, b) for x, y in zip(left, right)]
    differences = [sum(right) - sum(left) for left, right in zip(a, b)]
    rng = random.Random(1207)
    scale = 100 / len(pairs)
    draws = sorted(
        sum(rng.choices(differences, k=len(a))) * scale for _ in range(20000)
    )
    tests = [
        sum(s * d for s, d in zip(signs, differences))
        for signs in itertools.product((-1, 1), repeat=len(a))
    ]
    return {
        "delta_pp": sum(differences) * scale,
        "gains": pairs.count((False, True)),
        "losses": pairs.count((True, False)),
        "family_bootstrap95_pp": [draws[499], draws[19499]],
        "exact_two_sided_p": sum(abs(t) >= abs(sum(differences)) for t in tests)
        / len(tests),
    }


def score(folder, output=OUT, arms=ARMS, signature=PLAN):
    plan = vr.read(output / "plan.json")
    blind = vr.read(output / "blind.json")
    grades = vr.read(output / "grades.json")
    require(
        vr.sha(output / "blind.json") == grades["blind"], "Changed blinded responses"
    )
    keys = vr.read(output / "mapping.json")
    requests = jobs(plan, arms)
    require(
        set(keys) == set(grades["marks"]) == {r["id"] for r in blind}
        and set(keys.values()) == set(requests)
        and len(blind) == len(keys) == len(requests),
        "Incomplete",
    )
    answers = {}
    for r in blind:
        key = keys[r["id"]]
        saved = vr.read(output / "raw" / (key + ".json"))
        require(
            saved["request"] == requests[key]
            and int(key.split("-")[0]) == r["index"]
            and r["answer"] == saved["response"]["choices"][0]["message"]["content"],
            "Replay mismatch",
        )
        answers[key] = grades["marks"][r["id"]]["correct"]
        require(type(answers[key]) is bool, "Invalid grade")
    indices = [r["index"] for r in plan["rows"]]
    require(len({r["family"] for r in plan["rows"]}) == len(indices), "Repeated family")
    by_arm = {
        arm: [[answers[f"{i}-{s}-{arm}"] for s in plan["seeds"]] for i in indices]
        for arm in arms
    }
    scores = {arm: sum(map(sum, v)) for arm, v in by_arm.items()}
    result = {
        "plan": signature,
        "grades": vr.sha(output / "grades.json"),
        "indices": indices,
        "seeds": plan["seeds"],
        "by_arm": by_arm,
        "correct": scores,
        "per_arm": len(indices) * len(plan["seeds"]),
        "vs_pure": {arm: paired(by_arm["pure"], by_arm[arm]) for arm in arms[1:]},
    }
    vr.atomic(output / "result.json", result)
    print(scores, result["vs_pure"])


if __name__ == "__main__":
    mode, attempt = sys.argv[1:]
    require(vr.sha(OUT / "plan.json") == PLAN, "Plan drift")
    signature = vr.digest(
        [
            PLAN,
            vr.sha(Path(__file__)),
            vr.sha(OUT / "grades.json"),
            vr.sha(OUT / "blind.json"),
        ]
    )
    detached(
        OUT, int(attempt), signature, score, mode == "confirm", check_host=check_host
    )

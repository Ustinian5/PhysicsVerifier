"""Freeze equal-budget mixtures of two stem-only source rankings, with no audit inputs."""
from pathlib import Path

from rule_framework.verified_resume import atomic, digest, read, sha

FIRST = Path("experiments/source_selection33/selection.json")
PIN = "4711ebd382064cd7f23cd8f2328bf31fc66512ab3f57f86fa82185e0280cd225"
OUT = Path("experiments/source_mix33")
BUDGETS = (6, 12, 24)
ORDER = ("near", "joint")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def interleave(lists, families, order, count):
    """The scheduled list keeps its turn through duplicates. Never refill by outcome."""
    check(len(order) == 2 and set(order) == set(lists), "Expected two rankings")
    for ranking in lists.values():
        check(len(ranking) >= count and len({families[s] for s in ranking}) == len(ranking),
              "Each original ranking must cover the budget with distinct families")
    positions = dict.fromkeys(order, 0)
    selected, trace, used = [], [], set()
    for slot in range(count):
        turn = order[slot % 2]
        ranking = lists[turn]
        while families[ranking[positions[turn]]] in used:
            positions[turn] += 1
        s = ranking[positions[turn]]
        used.add(families[s])
        positions[turn] += 1
        selected.append(s)
        trace.append([turn, positions[turn]])
    return selected, trace


def build():
    check(sha(FIRST) == PIN, "Ranking release mismatch")
    previous = read(FIRST)
    rankings = {k: previous["arms"][k] for k in ORDER}
    family = {s: previous["families"][s] for ranking in rankings.values() for s in ranking}
    n = max(BUDGETS)
    check(all(len(v) == n for v in rankings.values()), "Changed baseline length")
    arms, traces = {}, {}
    for name, order in (("mix", ORDER), ("reverse", ORDER[::-1])):
        picks, trace = interleave(rankings, family, order, n)
        for k in BUDGETS:
            check(len({family[s] for s in picks[:k]}) == k and
                  sum(source == ORDER[0] for source, _ in trace[:k]) == k // 2, "Wrong quota")
        arms[name], traces[name] = picks, trace
    return dict(input_sha256=PIN, projected=digest([rankings, family]), budgets=list(BUDGETS),
                primary="mix", control="reverse", arms=arms, trace=traces,
                prefix_sha256={k: {str(n): digest(row[:n]) for n in BUDGETS} for k, row in arms.items()},
                rule="Per budget compare unique roots with the stronger single list. Positive at all "
                     "three budgets for a consistent advantage; require both starts for order robustness. "
                     "Count papers and pure misses separately. No ranking or weight search.")


def freeze():
    record = build()
    path = OUT/"frozen.json"
    if not path.exists():
        atomic(path, record)
    check(read(path) == record, "Existing mixed source lock differs")
    print("selection SHA-256", sha(path))
    print(record["prefix_sha256"])


if __name__ == "__main__":
    freeze()

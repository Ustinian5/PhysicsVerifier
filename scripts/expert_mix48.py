"""Build the 48-source mixed prefix. No model calls, no outcome-dependent ranking."""
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import expert_sources33 as base, mix_sources33 as mix, select_sources33 as pick
from scripts import score_expert_sources33 as grade
from scripts.select_sources33 import require, save

ROOT = Path("experiments/expert_mix48")
WORK = Path("results/expert_mix48_20261219")
SIZES = (6, 12, 24, 48)
PREVIOUS = "87894cb2999c5b6a51df9be304f42ea1502d517b2b4fc90868af64e6e22368a5"


def sequence():
    """Run the old two rankings on the exact same frozen public-stem ratings."""
    a = base.old.locked()
    population, targets = pick.stems()
    guard = read(pick.WORK / "family_mask.json")
    require(digest(guard) == read(pick.RELEASE / "design.json")["mask"], "Different family screen")
    original = guard["kept"]
    family = {s: a["merged_components"].get(f, f) for s, f in original.items() if s not in a["blocked"]}
    scores = pick.rank(population, targets, original)
    require(pick.shortlist(scores, original) == a["candidates"] and len(family) == a["source_count"]
            and len(set(family.values())) == a["family_count"], "Candidate drift")
    keys = {t: [f"{t}.{j+1}" for j in range(len(v))] for t,v in a["needs"].items()}
    grades = {sid: a["ratings"][c]["hits"] for c,sid in a["candidates"].items() if sid in family}
    # Only near needs a second pass. The weights/scores in choose are dicts keyed by
    # relation or target, so repeating the order assigns no extra weight to any paper.
    n = max(SIZES)
    rounds = (n + len(targets) - 1) // len(targets)
    near, joint = pick.choose(family, keys, grades, scores, a["order"] * rounds, n)
    require(near[:24] == a["near_trace"] and joint[:24] == a["joint_trace"], "Rank prefix changed")
    trace = {"near": near, "joint": joint}
    lists = {k: [x["source"] for x in v] for k,v in trace.items()}
    mapping = {s: family[s] for v in lists.values() for s in v}
    ids, slots = mix.interleave(lists, mapping, mix.ORDER, n)
    old = read(base.MIX)
    require(sha(base.MIX) == base.MIX_HASH and ids[:24] == old["arms"]["mix"]
            and slots[:24] == old["trace"]["mix"] and len({family[s] for s in ids}) == n
            and all(digest(ids[:j]) == old["prefix_sha256"]["mix"][str(j)] for j in base.BUDGETS),
            "Changed mixed prefix or repeated family")
    return dict(ranking=trace, families=mapping, slots=slots, ids=ids, budgets=list(SIZES),
                selection=sha(mix.FIRST), mixed=base.MIX_HASH, rounds=rounds, mask=digest(guard))


def aliases(ids):
    old, arms = base.lists()
    names = {sid:k for k,sid in old.items()}
    new = sorted(set(ids) - set(names), key=lambda s:digest(["expand48",s]))
    names.update({sid:f"N{i:02}" for i,sid in enumerate(new,1)})
    order = [names[s] for s in ids]
    require(order[:24] == arms["mix"] and set(old) <= set(order)
            and len(set(order)) == len(order) == 48, "Old authors or prefix mismatch")
    return order


def prepare():
    selected = sequence()
    save(ROOT / "selection.json", selected)
    order = aliases(selected["ids"])
    old = read(base.ROOT / "lock.json")
    require(sha(base.ROOT / "lock.json") == grade.LOCK
            and sha(base.ROOT / "results.json") == PREVIOUS, "Prior release drift")
    rows, taxonomy = base.material()
    require(digest(taxonomy) == old["taxonomy"] and old["prompt"] == base.PROMPT
            and old["source_inputs"] == base.SOURCE_HASH, "Changed extraction profile")
    jobs = {}
    for code, sid in zip(order, selected["ids"], strict=True):
        visible = base.packet(rows[sid], taxonomy)
        data = base.distribution(visible)
        reused = code in old["jobs"]
        file = (base.WORK if reused else WORK) / "author" / code / "input.json"
        if not reused:
            save(file, data)
        require(read(file) == data, f"Different author input {code}")
        spec = dict(source=sid, visible=digest(visible), file=sha(file),
                    characters=len(visible["instructions"])+len(visible["input"][0]["content"]))
        if reused:
            require(dict(spec, origin="new_agent") == old["jobs"][code], f"Cannot reuse {code}")
        jobs[code] = dict(spec, origin="expert_sources33" if reused else "new_agent")
    lock = dict(selection=sha(ROOT / "selection.json"), protocol=sha(ROOT / "protocol.md"),
                order=order, jobs=jobs, parent=PREVIOUS, guide=sha(base.ROOT / "reading.md"),
                **{k:old[k] for k in ("source_inputs","author","effort","taxonomy","prompt","gold")})
    save(ROOT / "lock.json", lock)
    return lock


def seal():
    lock = prepare()
    require(base.pack() == read(base.ROOT / "readers.json")
            and grade.score() == read(base.ROOT / "results.json"), "Archived ballots changed")
    jobs = {k:v for k,v in lock["jobs"].items() if v["origin"] == "new_agent"}
    states, entries = base.collect(jobs, WORK, "X")
    save(ROOT / "rules.json", dict(lock=sha(ROOT / "lock.json"), states=states, entries=entries))
    return base.distribute(entries, ROOT, WORK)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","seal"])
    if parser.parse_args().action == "prepare":
        record = prepare()
        print(sha(ROOT / "lock.json"), record["order"])
    else:
        print(seal()["rules"])

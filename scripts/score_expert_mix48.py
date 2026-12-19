"""Replay the nested mixed libraries and report measured subagent usage."""
import argparse

from rule_framework.verified_resume import read, sha
from scripts import expert_mix48 as wave, expert_sources33 as base
from scripts import score_expert_sources33 as grade, mix_sources33 as mix
from scripts.expert_mix48 import ROOT, SIZES, require, save

LOCK = "1bc704c46a136f9b9bde10ae264fa2cdb2471b046fed0769fea0905d6e48a77c"
MATCH = ("stems_only", "match0", "match1", "match2")
SCREEN = ("isolation",)


def bound():
    """Verify enrollment and inheritance using only repository files."""
    lock, sel = read(ROOT / "lock.json"), read(ROOT / "selection.json")
    require(sha(ROOT / "lock.json") == LOCK and lock["protocol"] == sha(ROOT / "protocol.md")
            and sha(ROOT / "selection.json") == lock["selection"] and sel["budgets"] == list(SIZES)
            and sha(mix.FIRST) == sel["selection"] and sha(base.MIX) == sel["mixed"],
            "Wrong enrollment")
    ranks = {k: [r["source"] for r in v] for k,v in sel["ranking"].items()}
    ids, slots = mix.interleave(ranks, sel["families"], mix.ORDER, max(SIZES))
    require(ids == sel["ids"] and slots == sel["slots"] and wave.aliases(ids) == lock["order"]
            and ids == [lock["jobs"][k]["source"] for k in lock["order"]], "Invalid prefix")
    _, bank, valid, guide = grade.bound()
    require(sha(base.ROOT / "results.json") == wave.PREVIOUS == lock["parent"]
            and grade.score() == read(base.ROOT / "results.json"), "Prior ballots drifted")
    fresh = read(ROOT / "rules.json")
    readers = read(ROOT / "readers.json")
    require(fresh["lock"] == LOCK and sha(ROOT / "rules.json") == readers["rules"]
            and readers["guide"] == guide["guide"] == lock["guide"]
            and readers["targets"] == guide["targets"], "Different blind protocol")
    inherited = {k for k,v in lock["jobs"].items() if v["origin"] == "expert_sources33"}
    require(set(bank["states"]) == inherited and set(fresh["states"]) == set(lock["jobs"])-inherited
            and set(bank["entries"]).isdisjoint(fresh["entries"]), "Incorrect reuse")
    recorded = []
    for k, state in fresh["states"].items():
        require(state["status"] in ("no_error_found","error_found","uncertain","invalid_output")
                and (not state["rules"] or state["status"] == "error_found")
                and len(state["rules"]) <= 2, f"Invalid state {k}")
        for r in state["rules"]:
            entry = fresh["entries"][r]
            require(entry["source"] == k and entry["text"].strip(), f"Unbound {r}")
            recorded.append(r)
    require(len(recorded) == len(set(recorded)) == len(fresh["entries"]), "Missing rule")
    return lock, bank, guide, fresh, readers, valid


def summary(receipts, keys):
    """Inputs include cache hits. Output includes any reported reasoning tokens."""
    require(len(keys) == len(set(keys)), "Double counting")
    columns = ("input", "cached", "output", "ms")
    for k in keys:
        row = receipts[k]
        require(row["model"] == "gpt-6.3-astra"
                and row["effort"] == ("max" if k in MATCH + SCREEN else "medium")
                and all(type(row[c]) is int and row[c] >= 0 for c in columns)
                and row["input"] >= row["cached"] and min(row["input"], row["output"], row["ms"]) > 0,
                f"Invalid usage: {k}")
    sums = {c: sum(receipts[k][c] for k in keys) for c in columns}
    return dict(tasks=len(keys), **sums, total=sums["input"]+sums["output"],
                uncached_input=sums["input"]-sums["cached"])


def costs(lock, receipts):
    order = tuple(lock["order"])
    common = SCREEN + MATCH
    readers = tuple(f"{wave_id}_{panel}{n}" for wave_id in ("old","new") for panel in "abc" for n in range(3))
    require(set(receipts) == set(common + order + readers), "Incomplete usage")
    new = tuple(k for k in order if lock["jobs"][k]["origin"] == "new_agent")
    stages = {"author_only": (), "selection_and_author": MATCH, "including_isolation": common}
    totals = {}
    for stage, fixed in stages.items():
        rows = {str(n): summary(receipts, fixed + order[:n]) for n in SIZES}
        ref = rows[str(max(SIZES))]
        for row in rows.values():
            row["saved_percent"] = {k:round(100*(1-row[k]/v),3) if v else None for k,v in ref.items()
                                    if k in ("total","ms","uncached_input","output","input","cached")}
        totals[stage] = rows
    return dict(prefixes=totals, isolation=summary(receipts, SCREEN), selection=summary(receipts, MATCH),
                new_authors=summary(receipts, new), research_only_old=summary(receipts, readers[:9]),
                research_only_new=summary(receipts, readers[9:]))


def ratio(count, reference):
    return round(100*count/reference, 3) if reference else None


def retention(rows):
    full = rows[str(max(SIZES))]
    ref = set(full["roots_reached"])
    out = {}
    for n, row in rows.items():
        seen = set(row["roots_reached"])
        require(seen <= ref, "Non-nested coverage")
        changes = {}
        for k, loss in full["lost_if_removed"].items():
            num = row["roots"] - row["lost_if_removed"].get(k,0)
            den = full["roots"] - loss
            changes[k] = ratio(num, den)
        out[n] = dict(common=len(seen & ref), lost=sorted(ref-seen),
                      lost_papers=sorted({t.split(".")[0] for t in ref}-{t.split(".")[0] for t in seen}),
                      roots_pct=ratio(len(seen & ref),len(ref)), papers_pct=ratio(row["papers"],full["papers"]),
                      missed_pct=ratio(row["missed"],full["missed"]), drop_one_pct=changes)
    return out


def score():
    lock, inherited, oldguide, fresh, readers, valid = bound()
    previous, _ = grade.votes(inherited["entries"], valid, oldguide)
    additions, files = grade.votes(fresh["entries"], valid, readers, ROOT)
    votes = {**previous, **additions}
    bank = {k: {**inherited[k], **fresh[k]} for k in ("entries","states")}
    misses = set(read(base.pick.RELEASE / "coverage.json")["pure_misses"])
    order = lock["order"]
    def compute(test):
        hits = {p for p,v in votes.items() if test(v)}
        rows = grade.summarize({"mix":order}, bank, hits, misses, SIZES)["mix"]
        return rows, hits
    runs, main = compute(lambda v:sum(v)>=2)
    before = read(base.ROOT / "results.json")["runs"]["mix"]
    require(all(runs[k] == row for k,row in before.items()), "Old results changed")
    strict = {}
    for k,test in [("first_two",lambda v:all(v[:2])), ("unanimous",all)]:
        rows,_ = compute(test)
        strict[k] = {n:dict(roots=r["roots"],papers=r["papers"],missed=r["missed"],
                            roots_pct=ratio(r["roots"],rows["48"]["roots"])) for n,r in rows.items()}
    return dict(lock=LOCK, files={k:sha(ROOT/f"{k}.json") for k in ("rules","readers","third","usage")},
                ballots=files, previous=wave.PREVIOUS, inherited_rules=len(inherited["entries"]),
                new_rules=len(fresh["entries"]), new_pairs=len(fresh["entries"])*len(valid),
                new_third=len(additions), new_supported=len(main & additions.keys()),
                confirmed=[dict(rule=r, target=t, votes=votes[r,t]) for r,t in sorted(main)],
                runs=runs, retention=retention(runs), strict=strict, costs=costs(lock,read(ROOT/"usage.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("resolve","report","recount"))
    step = parser.parse_args().step
    if step == "resolve":
        _, _, _, fresh, readers, valid = bound()
        grade.distribute_third(fresh, valid, readers, ROOT, wave.WORK)
        return
    result = score()
    file = ROOT / "results.json"
    if step == "report":
        save(file, result)
    require(read(file) == result, "Score drift")
    for n, row in result["runs"].items():
        print(n, "sources,", row["roots"], "roots,", row["papers"], "papers, retained %",
              result["retention"][n]["roots_pct"], "token savings % incl. selection",
              result["costs"]["prefixes"]["selection_and_author"][n]["saved_percent"]["total"])


if __name__ == "__main__":
    main()

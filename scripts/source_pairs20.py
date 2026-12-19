"""Enroll unseen source families using only original matching and public question stems."""
import argparse
from collections import defaultdict
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import expert_sources33 as base, select_sources33 as pick, source_signal48 as signal
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_pairs20")
WORK = Path("results/source_pairs20_20261219")
OLD = Path("experiments/expert_mix48/selection.json")
FAMILIES = signal.ROOT / "signals.json"
OLD_SHA = "eb48ab1d12fa42d78e7ef50a6a4a58e32933086eedea3987a6c2724e52ab4b1a"
FAMILY_SHA = "f81195a33029718964d189138fe5807a5c351be2ec9bb68f380ed537760aa40c"
PLAN = "115e18f44672ff1eeff989687557f22bfe6d3728058cc77e425bb69df47e446f"


def roster():
    require(sha(ROOT / "protocol.md") == PLAN and sha(OLD) == OLD_SHA
            and sha(FAMILIES) == FAMILY_SHA, "Selection reference drift")
    original = base.old.locked()
    family = read(FAMILIES)["families"]
    candidates = {c:s for c,s in original["candidates"].items() if s not in original["blocked"]}
    used = read(OLD)["ids"]
    past = {family[c] for c,s in candidates.items() if s in used}
    require(len(candidates) == 162 and candidates.keys() == family.keys()
            and len(set(family.values())) == 147 and len(past) == len(used) == 48, "Family mismatch")
    remaining = {c for c in family if family[c] not in past}
    strong = sorted(c for c in remaining if len({t.split(".")[0]
                    for t,v in original["ratings"][c]["hits"].items() if v == 2}) >= 2)
    excluded = past | {family[c] for c in strong}
    controls = defaultdict(list)
    for c in sorted(family):
        if family[c] not in excluded:
            controls[family[c]].append(c)
    require((len(remaining), len(strong), len(excluded), len(controls)) == (106,10,58,89),
            "Unseen family pool changed")
    return candidates, family, strong, controls


def closest(strong, controls, cost):
    """One pass over families. Each mask keeps the optimal partial assignment."""
    states = {0:(0, ("",)*len(strong))}
    for family in sorted(controls):
        edges = [min((cost(s,c),c) for c in controls[family]) for s in strong]
        nxt = states.copy()
        for mask, (value, ids) in states.items():
            for i,(penalty,c) in enumerate(edges):
                if mask & (1 << i):
                    continue
                target = mask | (1 << i)
                proposal = value + penalty, ids[:i] + (c,) + ids[i+1:]
                if target not in nxt or proposal < nxt[target]:
                    nxt[target] = proposal
        states = nxt
    return states[(1 << len(strong))-1]


def match(features):
    candidates, family, strong, controls = roster()
    ranks, lengths = features["bm25"], features["characters"]
    require(len(ranks)==33 and lengths.keys()==family.keys() and all(
        row.keys()==family.keys() and all(0 <= v < 324 for v in row.values()) for row in ranks.values()),
        "Wrong matching inputs")
    anchor = {c:min(ranks, key=lambda t:(-ranks[t][c],t)) for c in family}
    size = signal.midranks(lengths)
    big = 2*len(strong)*2*len(family)+1

    def differences(s,c):
        t = anchor[s]
        return int(t != anchor[c]), abs(ranks[t][s]-ranks[t][c]), abs(size[s]-size[c])

    def cost(s,c):
        different, lexical, length = differences(s,c)
        return big*different + lexical + length

    total, chosen = closest(strong, controls, cost)
    selected = sorted(strong+list(chosen), key=lambda c:digest(["independent-pairs",candidates[c]]))
    require(len({family[c] for c in selected})==20, "Repeated family")
    aliases = {c:f"W{i:02}" for i,c in enumerate(selected,1)}
    pairs = []
    for s,c in zip(strong,chosen,strict=True):
        diff,lex,n = differences(s,c)
        pairs.append(dict(strong=aliases[s], control=aliases[c], anchor=anchor[s],
                          control_anchor=anchor[c], bm25_gap=lex, size_gap=n, different=diff))
    return dict(protocol=PLAN, selection=sha(pick.RELEASE/"selection.json"), old=OLD_SHA,
                family_table=FAMILY_SHA, features=digest(features), scale=324, penalty=big,
                objective=total, pairs=pairs, codes={alias:c for c,alias in aliases.items()})


def select():
    candidates, family, _, _ = roster()
    src,tgt = pick.stems()
    mask = pick.screen(src,tgt)
    require(digest(mask)==read(pick.RELEASE/"design.json")["mask"] and
            mask==read(pick.WORK/"family_mask.json"), "Isolation changed")
    raw = pick.rank(src,tgt,mask["kept"])
    plan = base.old.locked()
    require(pick.shortlist(raw,mask["kept"])==plan["candidates"], "Candidate drift")
    merged = plan["merged_components"]
    require(all(merged.get(mask["kept"][s],mask["kept"][s])==family[c]
                for c,s in candidates.items()), "Merged family drift")
    features = dict(mask=digest(mask), characters={c:len(src[s]) for c,s in candidates.items()},
                    bm25={t:signal.midranks({c:r[s] for c,s in candidates.items()}) for t,r in raw.items()})
    save(ROOT/"features.json",features)
    selection = match(features)
    save(ROOT/"selection.json",selection)
    save(WORK/"isolation.json",dict(new={k:src[candidates[c]] for k,c in selection["codes"].items()},
         previous={f"A{i:02}":src[s] for i,s in enumerate(read(OLD)["ids"],1)}, development=tgt))
    print("Matched pairs",len(selection["pairs"]),"same anchor",sum(
        not p["different"] for p in selection["pairs"]))


SELECTION = "26c4259d53a4fe4fc135dc27c0d4a4ea8e3f5a2e5871283db646833298ffa7ae"


def frozen():
    selection = read(ROOT/"selection.json")
    require(sha(ROOT/"selection.json")==SELECTION and match(read(ROOT/"features.json"))==selection,
            "Pairing changed")
    return selection


def prepare():
    selection = frozen()
    candidates = roster()[0]
    # The signed decision, not subsequent wording edits to the private note, governs enrollment.
    snapshot = ROOT/"isolation.json"
    audit = read(snapshot)["assessment"] if snapshot.exists() else read(WORK/"isolation_review.json")
    require(audit["counts"]==[20,48,33] and audit["checks"].keys()==selection["codes"].keys()
            and not audit["conflicts"], "Check variant risk before review")
    review = dict(visible=sha(WORK/"isolation.json"), assessment=audit)
    save(ROOT/"isolation.json", review)
    rows,taxonomy = base.material()
    jobs = {}
    for code,c in selection["codes"].items():
        sid = candidates[c]
        visible = base.packet(rows[sid], taxonomy)
        path = WORK/"author"/code/"input.json"
        save(path, base.distribution(visible))
        jobs[code] = dict(source=sid, visible=digest(visible), file=sha(path),
                          origin="new_agent", characters=len(visible["instructions"])+len(visible["input"][0]["content"]))
    original = read(base.ROOT/"lock.json")
    config = dict(author="gpt-6.3-astra", effort="medium", prompt=base.PROMPT, source_inputs=base.SOURCE_HASH,
                  taxonomy=digest(taxonomy), gold=sha(Path("experiments/local_judge33/annotations.json")))
    require(all(original[k]==v for k,v in config.items()), "Source protocol drift")
    lock = dict(**config, jobs=jobs, selection=SELECTION, protocol=PLAN,
                isolation=sha(ROOT/"isolation.json"), guide=sha(base.ROOT/"reading.md"))
    save(ROOT/"lock.json",lock)
    return lock


def pack():
    lock = prepare()
    states, entries = base.collect(lock["jobs"], WORK, "Y")
    save(ROOT/"rules.json",dict(lock=sha(ROOT/"lock.json"), states=states, entries=entries))
    (ROOT/"reviews").mkdir(exist_ok=True)
    base.distribute(entries, ROOT, WORK)
    print("Rules",len(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("select","prepare","pack"))
    {"select":select,"prepare":prepare,"pack":pack}[parser.parse_args().stage]()

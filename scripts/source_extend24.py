"""Replay the frozen 12 + 12 extension comparison. No model client."""
import argparse
from itertools import combinations
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import expert_mix48 as mixed, extend_source_mix, mix_sources33, source_pairs20 as pairs
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_extend24")
PLAN = "2296f57e3cf75c70f63302efdbcb63e9bea395e704a14836b80c2112bced7181"
RANKER = "bf78d59f0c3430a1188871f6c4f07a77c22e588b193531d2e44cb46d31e236f2"
MERGE = "25248ee774410245dde60194f36223df0c69c8ba1aee55a0f5b6008ac1697867"
ARMS = ("original","breadth","alternate","reverse")


def enroll():
    """Read only candidate and ranking data. No author records or votes here."""
    require(sha(ROOT/"protocol.md")==PLAN and sha(Path(extend_source_mix.__file__))==RANKER
            and sha(Path(mix_sources33.__file__))==MERGE, "Protocol or ranking code changed")
    old = pairs.base.old.locked()
    candidates, family, _, _ = pairs.roster()
    ids = {s:c for c,s in candidates.items()}
    first = [ids[s] for s in read(pairs.OLD)["ids"]]
    hits = {c:old["ratings"][c]["hits"] for c in candidates}
    plan = extend_source_mix.extensions(first,family,hits)
    extra = plan["additions"]
    chosen = sorted(set(plan["base"]).union(*extra.values()))
    require("C131" not in chosen, "Resolve the C131 variant risk before enrolling")
    require(len({family[c] for c in chosen})==len(chosen), "Review cross-arm variants")
    overlap = {a+"_"+b:sorted(set(extra[a]) & set(extra[b])) for a,b in combinations(ARMS,2)}
    return dict(protocol=PLAN, ranker=RANKER, merge=MERGE, original=pairs.OLD_SHA,
                matching=sha(pairs.pick.RELEASE/"selection.json"), families=pairs.FAMILY_SHA,
                inputs=digest([first,family,hits]), overlap=overlap, chosen=chosen, **plan)


def preflight():
    p = pairs.pick
    src,tgt = p.stems()
    mask = p.screen(src,tgt)
    require(mask == read(p.WORK/"family_mask.json") and
            digest(mask) == read(p.RELEASE/"design.json")["mask"], "Screen changed")
    candidates, family, _, _ = pairs.roster()
    merged = pairs.base.old.locked()["merged_components"]
    require({c:merged.get(mask["kept"][s],mask["kept"][s]) for c,s in candidates.items()}==family
            and mixed.sequence()==read(pairs.OLD),"Source family or order changed")
    save(ROOT/"selection.json",enroll())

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


SELECTION = "f08b4c2f5084c38cebfecb27db3793987c8df15324b9c276cdd27e2cd2a53252"


def frozen():
    plan = read(ROOT/"selection.json")
    require(sha(ROOT/"selection.json") == SELECTION and plan == enroll(), "Different source list")
    return plan


def check_originals():
    """Use the controlled artifacts to verify author requests, raw answers and reader packets."""
    frozen()
    base = pairs.base
    rows,taxonomy = base.material()
    claims = base.claims()
    for part,prefix in ((base,"R"),(mixed,"X"),(pairs,"Y")):
        lock = read(part.ROOT/"lock.json")
        bank = read(part.ROOT/"rules.json")
        jobs = {k:lock["jobs"][k] for k in bank["states"]}
        for code,spec in jobs.items():
            path = part.WORK/"author"/code/"input.json"
            request = base.packet(rows[spec["source"]],taxonomy)
            require(sha(path) == spec["file"] and digest(request) == spec["visible"] and
                    read(path) == base.distribution(request), f"Input mismatch {code}")
        states,entries = base.collect(jobs,part.WORK,prefix)
        require(states == bank["states"] and entries == bank["entries"], f"First answer drift in {prefix}")
        readers = read(part.ROOT/"readers.json")
        require(readers["targets"] == digest(claims), "Target evidence drift")
        for k,v in readers["assignments"].items():
            require(read(part.WORK/"blind"/f"{k}.json") == {r:entries[r]["text"] for r in v["ids"]},
                    f"Reader input drift {prefix}/{k}")
        third = read(part.ROOT/"third.json")
        for k,ids in third["groups"].items():
            data = {}
            for pair in ids:
                r,t = third["pairs"][pair]
                data[pair] = dict(rule=entries[r]["text"],target=t,evidence=claims[t])
            require(read(part.WORK/"blind"/f"{k}.json") == data, f"Third review input drift {prefix}/{k}")


def sources(plan):
    """Published pointers instead of copying prior responses or charging reused jobs twice."""
    candidates,families,_,_ = pairs.roster()
    aliases = {candidates[c]:c for c in plan["chosen"]}
    out = {}
    for part in (pairs.base,mixed,pairs):
        lock = read(part.ROOT/"lock.json")
        states = read(part.ROOT/"rules.json")["states"]
        require(lock["author"]=="gpt-6.3-astra" and lock["effort"]=="medium", "Author version")
        for s,state in states.items():
            job = lock["jobs"][s]
            if job["source"] not in aliases:
                continue
            c = aliases[job["source"]]
            require(c not in out, "Multiple first answers")
            out[c] = dict(batch=part.ROOT.name, alias=s, family=families[c], source=job["source"],
                          request=job["visible"], answer=state["sha256"], status=state["status"],
                          rules=state["rules"])
    require(set(out) == set(plan["chosen"]), "First reviews missing")
    return out


def coverage(links, members):
    return set().union(*(links[c] for c in members))


def papers(roots):
    return {t.split(".",1)[0] for t in roots}


def measure(base, additions, links):
    prior = coverage(links,base)
    rows = {}
    for arm,more in additions.items():
        reached = coverage(links,more)
        novel = reached-prior
        helpful = sum(bool(links[c]) for c in more)
        rows[arm] = dict(sources=len(more), effective=helpful,
                         total_effective=helpful+sum(bool(links[c]) for c in base),
                         contribute=sum(bool(links[c]-prior) for c in more),
                         covered=len(reached), repeated=len(reached & prior),
                         added=len(novel), new_roots=sorted(novel), total=len(prior | reached),
                         new_papers=sorted(papers(reached)-papers(prior)),
                         papers=len(papers(reached | prior)))
    return rows


def differences(rows):
    result = {}
    for a,b in (("alternate","original"),("alternate","breadth"),("breadth","original")):
        result[f"{a}_minus_{b}"] = {key:rows[a][key]-rows[b][key]
                                   for key in ("effective","added","papers")}
    return result


def evaluate(plan, links):
    base, additions = plan["base"], plan["additions"]
    prior = coverage(links,base)
    rows = measure(base,additions,links)
    removal = {}
    for c in plan["chosen"]:
        # Remove the same source on all sides. A common source also leaves the reference.
        prior_ids = [s for s in base if s != c]
        arms = {a:[s for s in members if s != c] for a,members in additions.items()}
        removal[c] = differences(measure(prior_ids,arms,links))
    front = {}
    for name in ("original","breadth"):
        kept = set(additions[name]) & set(additions["alternate"])
        all_new = set(rows[name]["new_roots"])
        front[name] = dict(selected=sorted(kept), gained=sorted(coverage(links,kept)-prior),
                           lost=sorted(all_new-coverage(links,kept)))
    return dict(base=dict(effective=sum(bool(links[c]) for c in base),roots=sorted(prior),
                          papers=len(papers(prior))),
                arms=rows, retained=front, differences=differences(rows), drop_one=removal)


def score():
    plan = frozen()
    from scripts import source_increment as inc, score_expert_mix48 as old
    links,cost = inc.assess()  # Verifies the frozen votes and matching judge profiles.
    records = sources(plan)
    for c,record in records.items():
        record["tokens"] = cost[c]
        record["supports"] = sorted(links["majority"][c])
    fixed = old.summary(read(mixed.ROOT/"usage.json"),old.MATCH)["total"]
    amounts = {}
    for a,members in plan["additions"].items():
        all_ids = plan["base"] + members
        amounts[a] = dict(extra_tokens=sum(cost[c] for c in members),
                          review_tokens=sum(cost[c] for c in all_ids),
                          selection_and_review=fixed+sum(cost[c] for c in all_ids),
                          rules=sum(len(records[c]["rules"]) for c in all_ids))
    policies = {name:evaluate(plan,by_source) for name,by_source in links.items()}
    prior = read(mixed.ROOT/"results.json")["runs"]
    current = policies["majority"]
    require(current["base"]["roots"] == prior["12"]["roots_reached"] and
            sorted(coverage(links["majority"], plan["base"]+plan["additions"]["original"])) ==
            prior["24"]["roots_reached"], "Original comparison changed")
    return dict(selection=SELECTION, references=dict(mixed=pairs.signal.RESULT, paired=inc.PAIRED),
                common_selection_tokens=fixed, sources=records, amounts=amounts, policies=policies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("preflight","verify","save","recount"))
    action = parser.parse_args().stage
    if action == "preflight":
        return preflight()
    if action in ("verify","save"):
        check_originals()
    result = score()
    if action == "save":
        save(ROOT/"results.json",result)
    require(read(ROOT/"results.json")==result, "Published results changed")
    for name,table in result["policies"].items():
        print(name, "extra effective / new roots / new papers",
              {a:(r["effective"],r["added"],len(r["new_papers"])) for a,r in table["arms"].items()})


if __name__ == "__main__":
    main()

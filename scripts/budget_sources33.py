"""Charge actual isolated author work in ranking order. No coverage inputs decide a stop."""
from rule_framework.verified_resume import digest, read, sha
from scripts import expert_sources33 as base, expert_mix48 as old, source_pairs20 as pair
from scripts import score_expert_mix48 as cost, budget_order33 as order
from scripts.budget_order33 import ROOT, WORK, LIMITS, FIXED, require, save


def history(ids):
    codes = {s:c for c,s in ids.items()}
    jobs,fees = {},{}
    for batch in (old,pair):
        lock = read(batch.ROOT/"lock.json")
        usage = read(batch.ROOT/"usage.json")
        for alias,spec in lock["jobs"].items():
            c = codes[spec["source"]]
            require(c not in jobs and usage[alias]["model"]=="gpt-6.3-astra" and
                    usage[alias]["effort"]=="medium", "Bad author record")
            jobs[c] = alias
            fees[c] = usage[alias]
    require(len(jobs)==68, "Reuse boundary")
    return jobs, fees


def prepare():
    ranks, ids = order.frozen()
    past,_ = history(ids)
    candidates = sorted(set(ids)-set(past),key=lambda c:digest(["budget33",ids[c]]))
    aliases = {c:f"U{i:02}" for i,c in enumerate(candidates,1)}
    rows, taxonomy = base.material()
    reference = read(base.ROOT/"lock.json")
    require(digest(taxonomy)==reference["taxonomy"] and base.PROMPT==reference["prompt"] and
            base.SOURCE_HASH==reference["source_inputs"],"Changed profile")
    jobs = {}
    for c,alias in aliases.items():
        visible = base.packet(rows[ids[c]],taxonomy)
        path = WORK/"author"/alias/"input.json"
        save(path,base.distribution(visible))
        jobs[c] = dict(alias=alias, source=ids[c], visible=digest(visible), file=sha(path))
    save(WORK/"author_inputs.json",jobs)
    save(ROOT/"roster.json",dict(selection=order.LOCK, historical=past, aliases=aliases,
         inputs=digest(jobs), prompt=base.PROMPT, profile="gpt-6.3-astra", effort="medium"))
    return ranks,aliases


def total(receipt):
    return receipt["input"]+receipt["output"]


def frontier():
    ranks,ids = order.frozen()
    _,fees=history(ids)
    roster=read(ROOT/"roster.json")
    aliases = roster["aliases"]
    for c,a in aliases.items():
        file=WORK/"author"/a/"usage.json"
        if file.exists():
            fees[c]=read(file)
    todo = {}
    for k in ("B","C"):
        known=0
        unknown=[]
        for i,c in enumerate(ranks[k],1):
            if c in fees:
                known += total(fees[c])
                if known>LIMITS[1]:
                    break
            else:
                unknown.append((i,aliases[c],c,known))
                todo[c]=min(i,todo.get(c,999))
        print(k,"unresolved",unknown[:4],"known spend excluding open calls",known)
    print("next",[(aliases[c],c) for c in sorted(todo,key=lambda c:(todo[c],c))[:15]])


ROSTER = "84944257e98a46cc717368a1344956ed0df060397263bb3d6e9aa3844487749d"


def prefix(sequence, fees, limit, selection=0):
    require(0<=selection<=limit, "Selection cost outside cap")
    spent = selection
    for i,c in enumerate(sequence):
        t = total(fees[c])
        require(t > 0, "Missing receipt")
        if spent + t > limit:
            return dict(n=i, spent=spent, remaining=limit-spent, next_code=c, next_tokens=t)
        spent += t
    raise ValueError("Need next complete source to establish stopping point")


def settle(ranks, fees):
    plans = {}
    for mode in ("total","authors"):
        plans[mode] = {}
        for cap in LIMITS:
            upper = cap if mode=="total" else cap-FIXED
            arms = {k:prefix(v,fees,upper,FIXED if k=="A" and mode=="total" else 0)
                    for k,v in ranks.items()}
            require(arms["A"]["n"] == (12 if cap==LIMITS[0] else 24) and
                    arms["A"]["remaining"] == 0,"Budget anchor drift")
            plans[mode][str(cap)] = dict(cap=upper, arms=arms)
    return plans


def inclusion(ranks, plans):
    furthest = plans["total"][str(LIMITS[-1])]["arms"]
    return {c for k,row in furthest.items() for c in ranks[k][:row["n"]]}


def receipts():
    ranks,ids = order.frozen()
    past,fees = history(ids)
    aliases = read(ROOT/"roster.json")["aliases"]
    made = {}
    for c,a in aliases.items():
        path = WORK/"author"/a/"usage.json"
        if path.exists():
            made[c] = read(path)
            fees[c] = made[c]
    return ranks,fees,made


def freeze_costs():
    require(sha(ROOT/"roster.json")==ROSTER, "Wrong reuse manifest")
    ranks,fees,made = receipts()
    plans = settle(ranks,fees)
    used = inclusion(ranks,plans)
    gates = {p["next_code"] for p in plans["total"][str(LIMITS[-1])]["arms"].values()}
    require(set(made) <= used | gates, "Unnecessary author tasks")
    require("C131" not in used | gates, "Check variant before using C131")
    amounts = {c:r for c,r in fees.items() if c in made}
    save(ROOT/"authors.json",amounts)
    record = dict(selection=order.LOCK, roster=ROSTER, costs=sha(ROOT/"authors.json"),
                  plans=plans, used=sorted(used), extra=sorted(made.keys()-used),
                  new=sorted(made.keys() & used), timing=read(WORK/"timing.json"))
    save(ROOT/"stops.json",record)
    return record


def seal():
    ranks,aliases = prepare()
    frozen = freeze_costs()
    jobs = read(WORK/"author_inputs.json")
    require(digest(jobs) == read(ROOT/"roster.json")["inputs"], "Author packets drifted")
    active = {aliases[c]:jobs[c] for c in frozen["new"]}
    states,entries = base.collect(active,WORK,"D")
    save(ROOT/"rules.json",dict(stops=sha(ROOT/"stops.json"),states=states,entries=entries))
    (ROOT/"reviews").mkdir(exist_ok=True)
    base.distribute(entries,ROOT,WORK)
    print(len(active),"new sources",len(entries),"blind rules")

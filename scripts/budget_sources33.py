"""Charge actual isolated author work in ranking order. No coverage inputs decide a stop."""
from pathlib import Path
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

"""Recount blind judgments and decompose the matched-budget comparisons."""
import argparse
from collections import Counter

from rule_framework.verified_resume import read, sha
from scripts import budget_sources33 as exp, budget_order33 as selection
from scripts import score_expert_sources33 as grade, source_increment as previous
from scripts.budget_sources33 import ROOT, WORK, require, save, total, LIMITS, FIXED

COMPARISONS = (("B","A"),("C","A"),("C","B"))
STOPS = "174fcfd2e4a21c97e0f295839c3fbe2d21557c04f02090464021340f2e44b388"
READERS = "a477745605d9f595bede75f18c2b1d3c1f38bb2ded7c7b8e1a6c7c3d1ff68d60"
THIRD = "5efcdb0bdf814d72f0b2ae00fed2564f7fb21e2e9585f70009e77436651c224d"


def budget():
    ranks, ids = selection.frozen()
    old,fees = exp.history(ids)
    roster = read(ROOT/"roster.json")
    require(sha(ROOT/"roster.json")==exp.ROSTER and roster["historical"]==old and
            roster["selection"]==selection.LOCK, "Historical roster changed")
    aliases = {**old,**roster["aliases"]}
    amounts = read(ROOT/"authors.json")
    require(set(amounts)<=roster["aliases"].keys() and len(set(aliases.values()))==len(ids),
            "Mismatched new tasks")
    fees.update(amounts)
    exp.cost.summary(fees,list(fees))
    record = read(ROOT/"stops.json")
    plans = exp.settle(ranks,fees)
    used = exp.inclusion(ranks,plans)
    require(sha(ROOT/"stops.json")==STOPS and record["selection"]==selection.LOCK and
            record["plans"]==plans and record["roster"]==exp.ROSTER and
            record["costs"]==sha(ROOT/"authors.json") and record["used"]==sorted(used) and
            record["new"]==sorted(used & amounts.keys()) and record["extra"]==sorted(amounts.keys()-used),
            "Changed stops")
    return ranks, aliases, record, fees


def bound():
    _, aliases, record, _ = budget()
    bank = read(ROOT/"rules.json")
    readers = read(ROOT/"readers.json")
    _,_,valid,ref = grade.bound()
    require(sha(ROOT/"readers.json")==READERS and bank["stops"] == STOPS
            and readers["rules"] == sha(ROOT/"rules.json")
            and readers["guide"] == ref["guide"] and readers["targets"] == ref["targets"],
            "Different material or reader profile")
    require(set(bank["states"])=={aliases[c] for c in record["new"]}, "Missing first answers")
    recorded = []
    for name,row in bank["states"].items():
        require(row["status"] in ("no_error_found","error_found","uncertain","invalid_output")
                and len(row["rules"])<=2 and (not row["rules"] or row["status"]=="error_found"),
                "Bad source status")
        for r in row["rules"]:
            require(bank["entries"][r]["source"]==name and bank["entries"][r]["text"].strip(),
                    "Unbound rule")
            recorded.append(r)
    require(len(recorded)==len(set(recorded))==len(bank["entries"]), "Unmatched rule")
    return bank,valid,readers


def third():
    bank,valid,readers = bound()
    grade.distribute_third(bank,valid,readers,ROOT,WORK)


def coverage(codes,links):
    return set().union(*(links[c] for c in codes))


def describe(codes,links,material,missed):
    covered, categories = set(), Counter()
    new = {}
    for c in codes:
        hit = links[c]
        gain = sorted(hit-covered)
        category = ("no_rules" if not material[c]["rules"] else
                    "unmatched" if not hit else "novel" if gain else "repeat")
        categories[category] += 1
        new[c] = gain
        covered.update(hit)
    return dict(n=len(codes), effective=sum(bool(links[c]) for c in codes),
                categories=dict(categories), first_support=new,
                pairs=sum(len(links[c]) for c in codes), roots=len(covered),
                missed=len(covered & missed), papers=len({previous.paper(t) for t in covered}),
                rules=sum(len(material[c]["rules"]) for c in codes),
                characters=sum(material[c]["characters"] for c in codes),
                covered=sorted(covered))


def compare(x,y,links):
    n = min(len(x),len(y))
    first, second = coverage(x,links), coverage(y,links)
    same = len(coverage(x[:n],links))-len(coverage(y[:n],links))
    difference = len(first)-len(second)
    return dict(delta=difference, common_n=n, same_n_delta=same, more_n_delta=difference-same,
                first_only=sorted(first-second),second_only=sorted(second-first))


def records(aliases,record,fees):
    """Preserve old judgments including all misses. A vote belongs to one rule and root."""
    require(sha(ROOT/"third.json")==THIRD,"Third assignments changed")
    links,oldcost = previous.assess()
    require(all(total(fees[c])==v for c,v in oldcost.items()),"Prior task cost drift")
    bank,valid,guide = bound()
    votes,files = grade.votes(bank["entries"],valid,guide,ROOT)
    reverse = {v:k for k,v in aliases.items()}
    material = {}
    for path in (exp.base.ROOT,exp.old.ROOT,exp.pair.ROOT,ROOT):
        data = read(path/"rules.json")
        for source,state in data["states"].items():
            c = reverse[source]
            if c not in record["used"]:
                continue
            require(c not in material,"Repeated source")
            chars = sum(len(data["entries"][r]["text"]) for r in state["rules"])
            material[c] = dict(batch=path.name,alias=source,characters=chars,**state)
    require(set(material)==set(record["used"]),"Missing source")
    for name,accept in previous.grade.POLICIES.items():
        for c in record["new"]:
            links[name][c] = set()
        for (r,t),v in votes.items():
            if accept(v):
                links[name][reverse[bank["entries"][r]["source"]]].add(t)
    confirmed = [dict(rule=r,target=t,votes=v) for (r,t),v in sorted(votes.items()) if sum(v)>=2]
    return material,links,dict(files=files,confirmed=confirmed,rules=len(bank["entries"]),
                               pairs=len(votes),targets=len(valid))


def interval(arms,fees,links,lo,hi,base_cost):
    """Integrate right-continuous coverage steps, weighting spans by integer token width."""
    events = {lo:[],hi:[]}
    for k,seq in arms.items():
        amount = base_cost.get(k,0)
        for c in seq:
            amount += total(fees[c])
            require(amount<=hi,"Outside interval")
            events.setdefault(max(lo,amount),[]).append((k,c))
    points = sorted(events)
    hits = {k:set() for k in arms}
    area = Counter()
    curve = []
    for i,at in enumerate(points):
        for k,c in events[at]:
            hits[k].update(links[c])
        counts = {k:len(s) for k,s in hits.items()}
        curve.append(dict(at=at,roots=counts))
        if at<hi:
            for k,v in counts.items():
                area[k] += v*(points[i+1]-at)
    return dict(mean={k:area[k]/(hi-lo) for k in arms},area=dict(area),curve=curve)


def selected(ranks,plan):
    return {k:ranks[k][:row["n"]] for k,row in plan["arms"].items()}


def analyze(record,ranks,fees,links,material,missed):
    def comparison(arms):
        return dict(arms={k:describe(row,links,material,missed) for k,row in arms.items()},
                    contrasts={a+b:compare(arms[a],arms[b],links) for a,b in COMPARISONS})
    result = {mode:{str(plan["cap"]):comparison(selected(ranks,plan)) for plan in rows.values()}
              for mode,rows in record["plans"].items()}
    result["same_n"] = {str(n):comparison({k:seq[:n] for k,seq in ranks.items()}) for n in (12,24)}
    high = selected(ranks,record["plans"]["total"][str(LIMITS[1])])
    result["interval"] = interval(high,fees,links,*LIMITS,{"A":FIXED})
    for at in (0,-1):
        check = result["interval"]["curve"][at]
        require(check["roots"]=={k:v["roots"] for k,v in result["total"][str(check["at"])]["arms"].items()},
                "Breakpoint mismatch")
    return result


def robustness(policies,ranks,record,links):
    lo,hi = map(str,LIMITS)
    arms = selected(ranks,record["plans"]["total"][lo])
    main = policies["majority"]
    area = main["interval"]["area"]
    out = {}
    for a,b in COMPARISONS:
        x,y = arms[a],arms[b]
        drop = {}
        for c in sorted(set(x+y)):
            lhs = coverage([s for s in x if s!=c],links)
            rhs = coverage([s for s in y if s!=c],links)
            drop[c] = len(lhs)-len(rhs)
        gap = [main["total"][s]["contrasts"][a+b]["delta"] for s in (lo,hi)]
        gap.extend([area[a]-area[b],policies["first_two"]["total"][lo]["contrasts"][a+b]["delta"]])
        limits = [min(drop.values()),max(drop.values())]
        prefer = a if min(gap+limits)>0 else b if max(gap+limits)<0 else None
        out[a+b] = dict(remove=drop,range=limits,preferred=prefer)
    return out


def accounting(ranks,record,fees,ballots):
    receipts = read(exp.old.ROOT/"usage.json")
    summary = exp.cost.summary
    require(summary(receipts,exp.cost.MATCH)["total"]==FIXED,"Selection charge mismatch")
    isolation = summary(receipts,exp.cost.SCREEN)
    require(isolation["total"]==2158379,"Isolation charge mismatch")
    tasks = {**fees,**{k:receipts[k] for k in exp.cost.MATCH+exp.cost.SCREEN}}
    costs = {}
    for mode,settings in record["plans"].items():
        costs[mode] = {}
        for plan in settings.values():
            charges = {}
            for k,codes in selected(ranks,plan).items():
                keys = tuple(codes)+(exp.cost.MATCH if k=="A" and mode=="total" else ())
                charge = summary(tasks,keys)
                require(charge["total"]==plan["arms"][k]["spent"],"Spent mismatch")
                charge["including_isolation"] = charge["total"]+isolation["total"]
                charges[k] = charge
            costs[mode][str(plan["cap"])] = charges
    readers = read(ROOT/"reader_usage.json")
    require(set(readers)==set(ballots["files"]),"Reader billing mismatch")
    return dict(caps=costs,isolation=isolation,selection=summary(receipts,exp.cost.MATCH),
                reused=summary(fees,sorted(set(record["used"])-set(record["new"]))),
                new=summary(fees,record["new"]),crossed=summary(fees,record["extra"]),
                blind=summary(readers,list(readers)))


def reader_costs():
    _,_,guide = bound()
    jobs = set(guide["assignments"])|set(read(ROOT/"third.json")["groups"])
    receipts = {k:read(WORK/"review"/k/"usage.json") for k in sorted(jobs)}
    exp.cost.summary(receipts,sorted(jobs))
    save(ROOT/"reader_usage.json",receipts)


def score():
    ranks,aliases,record,fees = budget()
    material,links,ballots = records(aliases,record,fees)
    missed = set(read(exp.base.pick.RELEASE/"coverage.json")["pure_misses"])
    require(len(missed)==107,"Missed set drift")
    costs = accounting(ranks,record,fees,ballots)
    policies = {k:analyze(record,ranks,fees,policy,material,missed) for k,policy in links.items()}
    anchor = read(exp.old.ROOT/"results.json")["runs"]
    for n in ("12","24"):
        orig = policies["majority"]["same_n"][n]["arms"]["A"]
        require(orig["covered"]==anchor[n]["roots_reached"] and
                orig["effective"]==anchor[n]["helpful_sources"] and
                all(orig[k]==anchor[n][k] for k in ("papers","missed","characters","rules","roots")),
                "Anchor failed")
    stable = robustness(policies,ranks,record,links["majority"])
    keys = ("stops","rules","readers","third","reader_usage")
    return dict(files={k:sha(ROOT/(k+".json")) for k in keys},sources=material,
                ballots=ballots,costs=costs,policies=policies,robustness=stable)


def verify():
    """Optional verification against locally retained source and evaluation inputs."""
    from scripts.source_extend24 import check_originals
    _,aliases,record,_ = budget()
    _,_,guide = bound()
    jobs = set(guide["assignments"])|set(read(ROOT/"third.json")["groups"])
    for c in record["new"]+record["extra"]:
        path = WORK/"author"/aliases[c]
        require(all((path/name).is_file() for name in ("input.json","answer.json","usage.json")),
                "Missing author evidence "+c)
    require(all((WORK/"blind"/(k+".json")).is_file() for k in jobs),"Missing reader packet")
    check_originals()
    selection.export()
    selection.prepare()
    exp.seal()
    third()
    reader_costs()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("third","save","recount","verify"))
    action = parser.parse_args().action
    if action=="third":
        return third()
    if action=="verify":
        verify()
    if action=="save":
        reader_costs()
    value = score()
    if action=="save":
        save(ROOT/"results.json",value)
    else:
        require(value==read(ROOT/"results.json"),"Published results differ")
    for cap,row in value["policies"]["majority"]["total"].items():
        print(cap,{k:(v["n"],v["roots"]) for k,v in row["arms"].items()})


if __name__=="__main__":
    main()

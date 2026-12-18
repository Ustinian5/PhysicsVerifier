"""Offline blind packets and cross-checks. Never imported by the generation worker."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from string import ascii_lowercase

from rule_framework.verified_resume import digest, read, sha
from scripts import distill_sources24 as spec

OUT = Path("experiments/distill24")
OLD = Path("experiments/source_org24")
R = OUT/"reviews"
WORK = Path("results/distill24_review_20261218")
ARMS = "ABC"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, value):
    """Write once. An offline replay can only validate an existing artifact."""
    if path.exists():
        require(read(path)==value, f"Frozen file differs: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def masked(key, values):
    return {str(i): v for i, v in enumerate(sorted(values, key=lambda x: digest([key, x])), 1)}


def pool():
    original = spec.original_records()
    all_items = defaultdict(list)
    for name in ("source1", "source2"):
        entries = read(R/f"{name}.json")
        require(entries.keys() == original.keys(), "Missing original review")
        for key, group in entries.items():
            require(set(group) == {"ok", "bad", "uncertain"}, "Baseline format")
            for label, rows in group.items():
                for quote, text in rows:
                    require(quote.strip() and quote in original[key] and text.strip(),
                            f"{name}/{key}: {quote}")
                    all_items[key].append((quote,text,name,label))
    return {k: masked(k,v) for k,v in all_items.items()}


def align():
    original = spec.original_records()
    packet = {k: dict(source=original[k], items={n:list(v[:2]) for n,v in group.items()})
              for k, group in pool().items()}
    save(WORK/"align.json", packet)
    print("source slots", len(packet), "candidates", sum(len(a["items"]) for a in packet.values()))


def baseline():
    raw = pool()
    third = read(R/"source3.json")
    require(raw.keys() == third.keys(), "Incomplete source decision")
    base = {}
    for s, rows in third.items():
        base[s] = {}
        seen = set()
        for i, row in enumerate(rows, 1):
            ids, decision, description = row
            ids = [str(n) for n in ids]
            require(ids and not seen.intersection(ids) and len(ids)==len(set(ids)) and
                    decision in {"ok","bad","uncertain"} and description.strip(), f"Cluster {s}")
            seen.update(ids)
            ballots = defaultdict(set)
            for n in ids:
                quote, text, name, label = raw[s][n]
                ballots[label].add(name)
            ballots[decision].add("source3")
            majority = [k for k, people in ballots.items() if len(people)>=2]
            label = majority[0] if len(majority)==1 else "uncertain"
            # Never attribute a dissenting summary to the majority.
            desc = description if label == decision else " / ".join(raw[s][n][1] for n in ids
                                                                    if raw[s][n][3] == label)
            base[s][f"U{i}"] = dict(status=label, check=desc or description, items=ids,
                                    votes={k:sorted(v) for k,v in ballots.items()})
        require(seen == raw[s].keys(), "Missing candidates in "+s)
    return base


def lock_source():
    checks = baseline()
    save(OUT/"basis.json", checks)
    save(OUT/"basis_lock.json", dict(raw=spec.SOURCE_SHA, basis=digest(checks),
                                    readers={n:sha(R/f"source{n}.json") for n in "123"}))
    print("baseline", Counter(x["status"] for group in checks.values() for x in group.values()))


def checks_for_basis():
    values = read(OUT/"basis.json")
    require(values == baseline() and read(OUT/"basis_lock.json") ==
            dict(raw=spec.SOURCE_SHA, basis=digest(values),
                 readers={n:sha(R/f"source{n}.json") for n in "123"}), "Changed baseline")
    return {k: {u:v["check"] for u,v in row.items() if v["status"]=="ok"} for k,row in values.items()}


def collect():
    """Publish the exact first answers, never inferred or repaired content."""
    from scripts import run_distill24 as gen
    root = gen.LOCAL
    require((root/"sealed.json").is_file(), "Not sealed")
    gen.replay(root, gen.verify(root))
    rows = read(root/"answers.json")
    seal = read(root/"sealed.json")
    require(seal["freeze"]=="110df7ee9304b92ea69305fc8946f1d0236cc8f77045cacef90186d8c89146c3",
            "Run plan changed")
    save(OUT/"generation.json", dict(seal=seal, answers=rows))


def texts():
    gen = read(OUT/"generation.json")
    rows = gen["answers"]
    require(digest(rows) == gen["seal"]["results"] and len(rows)==42, "Unbound generation")
    cards = dict(A=spec.original_records(), B={}, C={})
    for (s, arm, _), row in zip(spec.paired_requests(cards["A"]), rows, strict=True):
        require((s,arm)==(row["key"],row["arm"]), "Schedule mismatch")
        cards[arm][s] = row["card"]
    return cards


def shuffled(uid, s, cards, arms=ARMS):
    """Identical texts are read once within each decision, even across arms."""
    variants = defaultdict(list)
    for a in arms:
        text = cards[a][s]
        if text is not None:
            variants[text].append(a)
    order = sorted(variants, key=lambda text: digest([uid,s,text]))
    return {label:variants[text] for label,text in zip(ascii_lowercase,order)}


def blind(uid, s, cards, arms=ARMS):
    return {letter:cards[group[0]][s] for letter,group in shuffled(uid,s,cards,arms).items()}


def basis_view(s):
    return {n:v["status"]+" "+v["check"] for n,v in read(OUT/"basis.json")[s].items()}


def identity():
    return dict(basis=sha(OUT/"basis_lock.json"), generated=sha(OUT/"generation.json"))


def author_packets():
    values, cards = checks_for_basis(), texts()
    manifest = dict(identity=identity(), jobs={})
    for i in "123":
        job = "faith"+i
        data = {s:dict(source=cards["A"][s], criteria=basis_view(s), cards=blind(job,s,cards,"BC"))
                for s in values}
        save(WORK/(job+".json"), data)
        manifest["jobs"][job]=digest(data)
    save(OUT/"faith_packets.json", manifest)


def fidelity(n=2):
    # P = preserved; L = lost; N = unnecessarily narrower; W = wider than warranted.
    values, cards = checks_for_basis(), texts()
    tally = defaultdict(Counter)
    for i in "123":
        job = "faith"+i
        entries = read(R/(job+".json"))
        require(entries.keys()==values.keys(), job+" missing entries")
        for s, row in entries.items():
            labels = shuffled(job,s,cards,"BC")
            require(row.keys()==labels.keys(), job+"/"+s)
            for letter, arms in labels.items():
                tests, add, why = row[letter]
                require(set(tests)==set(values[s]) and all(x in ("P","L","N","W") for x in tests.values())
                        and add in ("ok","wrong","none","unclear") and why.strip(), job+"/"+s+"/"+letter)
                for a in arms:
                    for u,x in tests.items():
                        tally[a,s,u][x]+=1
                    tally[a,s,"extra"][add]+=1
    kept = {a:set() for a in ARMS}
    kept["A"] = {(s,u) for s,units in values.items() for u in units}
    defects = {a:set() for a in ARMS}
    for (a,s,u), d in tally.items():
        if u=="extra":
            if d["wrong"]>=n:
                defects[a].add(s)
        elif d["P"]>=n:
            kept[a].add((s,u))
    return kept, defects, {"/".join(key):dict(v) for key,v in sorted(tally.items())}


def lock_fidelity():
    author_packets()
    kept, defects, votes = fidelity()
    record = dict(packets=sha(OUT/"faith_packets.json"),
                  votes=votes, readers=[sha(R/f"faith{i}.json") for i in "123"])
    save(OUT/"faith_lock.json",record)
    print("criteria", {a:len(v) for a,v in kept.items()}, "added errors",defects)


def errata():
    return {s:{u:v["check"] for u,v in rows.items() if v["status"]=="bad"}
            for s,rows in read(OUT/"basis.json").items() if any(v["status"]=="bad" for v in rows.values())}


def notes():
    lock_fidelity()
    cards = texts()
    notes = {(r["arm"],r["key"]):r["note"] for r in read(OUT/"generation.json")["answers"]}
    packets={}
    for i in "123":
        job="note"+i
        rows={}
        for s,bad in errata().items():
            distinct = {(cards[a][s], notes[a,s]) for a in "BC"}
            visible = sorted(distinct,key=lambda x:digest([job,s,x]))
            pairs = {k:dict(card=v[0],note=v[1]) for k,v in zip(ascii_lowercase,visible)}
            rows[s]=dict(original=cards["A"][s], errors=bad, variants=pairs)
        packets[job]=digest(rows)
        save(WORK/(job+".json"),rows)
    save(OUT/"notes.json",dict(packets=packets,faith=sha(OUT/"faith_lock.json")))
    print("confirmed faulty sources",len(errata()))


def note_decisions(n=2):
    errors = errata()
    cards = texts()
    notes = {(r["arm"],r["key"]):r["note"] for r in read(OUT/"generation.json")["answers"]}
    votes=defaultdict(Counter)
    for i in "123":
        job = "note"+i
        result=read(R/(job+".json"))
        require(result.keys()==errors.keys(),job)
        for s,rows in result.items():
            pairs=defaultdict(list)
            for a in "BC":
                pairs[cards[a][s],notes[a,s]].append(a)
            variants=sorted(pairs,key=lambda x:digest([job,s,x]))
            require(set(rows)==set(ascii_lowercase[:len(variants)]),job+"/"+s)
            for letter,(verdict,why) in rows.items():
                require(verdict.keys()==errors[s].keys() and why.strip() and
                        all(x in ("fix","delete","repeat","invent","unclear") for x in verdict.values()),
                        job+"/"+s+"/"+letter)
                for arm in pairs[variants[ascii_lowercase.index(letter)]]:
                    for u,v in verdict.items():
                        votes[arm,s,u][v]+=1
    kept,_,_=fidelity(n)
    return {a:dict(confirmed=[s+"/"+u for (g,s,u),v in sorted(votes.items()) if g==a and
                              v["fix"]>=n and s in {k for k,_ in kept[a]}],
                   votes={s+"/"+u:dict(v) for (g,s,u),v in votes.items() if g==a}) for a in "BC"}


SCREENS = dict(leaf="B", wave="C", pine="A", rice="C", hill="A", reed="B")


def check_old():
    pins = {"assignment":"0e774a9d0a21ae1b68580ac3d97fecf671d997d087705dc3f7755c660973b7fb",
            "results":"61f914dc32ea6e0272a63f486a0251e9522609e56d37d98cbd2d9266a53ea0fc",
            "verified":"c899c7041ba9f1274a6c274fb83a47c4f11ad70a9c64f2ed4f61ab3cf030852f",
            "bounds":"63181a2796d6214e89b6068aeeb68e32d74c93470affb2ac55be456e63791f27"}
    require(all(sha(OLD/(k+".json"))==v for k,v in pins.items()), "Changed prior evidence")
    return read(OLD/"assignment.json")


def screen_map(job, cards):
    selected = cards[SCREENS[job]]
    order = sorted((s for s,text in selected.items() if text),key=lambda s:digest([job,s]))
    return {f"K{i:02}":s for i,s in enumerate(order,1)}


def screening_packets():
    from scripts.review_organization24 import target_data
    require(read(OUT/"notes.json")["faith"]==sha(OUT/"faith_lock.json"), "Bodies not sealed")
    check_old()
    claims, missed = target_data()
    ref=read(OLD/"assignment.json")
    require(digest(claims)==ref["claims"] and set(ref["missed"])==missed, "Changed target")
    parts = [dict() for _ in range(5)]
    for t in sorted(claims):
        parts[(int(t[1:3])-1)//7][t] = claims[t]
    for i,part in enumerate(parts):
        save(WORK/f"claims{i}.json",part)
    cards=texts()
    packets={}
    for job,arm in SCREENS.items():
        values={k:cards[arm][s] for k,s in screen_map(job,cards).items()}
        packets[job]=digest(values)
        save(WORK/(job+".json"),values)
    save(OUT/"nominations.json",dict(cards=packets, identities=identity(), targets=digest(claims),
                                    parts=[digest(v) for v in parts], bodies=sha(OUT/"faith_lock.json")))


def nominations():
    ref = check_old()
    old = read(OLD/"results.json")["decisions"]
    pairs = {(s,entry["target"]) for k,entry in old.items() if k[0]=="C"
             for arm,s,_ in entry["texts"] if arm=="flat"}
    require(len(pairs)==123, "Previous pairs incomplete")
    cards=texts()
    manifest=read(OUT/"nominations.json")
    require(identity()==manifest["identities"] and manifest["bodies"]==sha(OUT/"faith_lock.json")
            and manifest["targets"]==ref["claims"],"Changed inputs")
    for job,arm in SCREENS.items():
        lookup=screen_map(job,cards)
        require(digest({k:cards[arm][s] for k,s in lookup.items()})==manifest["cards"][job],job)
        rows=read(R/(job+".json"))
        require(sorted(rows)==ref["keys"],job+" target coverage")
        for t,group in rows.items():
            require(isinstance(group, list),job+"/"+t+" nominations")
            seen=set()
            for k,label,why in group:
                require(k in lookup and k not in seen and label in ("yes","close") and why.strip(),job+"/"+t)
                seen.add(k)
                pairs.add((lookup[k],t))
    return pairs


def targets():
    parts = [read(WORK/f"claims{i}.json") for i in range(5)]
    require([digest(v) for v in parts]==read(OUT/"nominations.json")["parts"], "Changed partition")
    return {key: val for part in parts for key,val in part.items()}


def target_jobs(pairs):
    by_source=defaultdict(list)
    for s,t in sorted(pairs):
        by_source[s].append(t)
    # Balance number of comparisons per packet, never by outcome.
    pieces = [dict() for _ in range(3)]
    for s,ts in sorted(by_source.items(),key=lambda row:(-len(row[1]),row[0])):
        width = max(14, (len(ts)+2)//3)
        for offset in range(0,len(ts),width):
            part=min((v for v in pieces if s not in v),key=lambda v:sum(len(t) for t in v.values()))
            part[s]=ts[offset:offset+width]
    return {f"match{i}{j}":part for i in "123" for j,part in enumerate(pieces)}


def target_packets():
    basis, cards = checks_for_basis(), texts()
    claims = targets()
    require(digest(claims)==check_old()["claims"],"Claims drift")
    packets = {}
    for job,group in target_jobs(nominations()).items():
        packet = {s:dict(criteria=basis[s], cards=blind(job,s,cards),
                         targets={t:claims[t] for t in ts}) for s,ts in group.items()}
        save(WORK/(job+".json"),packet)
        packets[job]=digest(packet)
    save(OUT/"matches.json",dict(nominations={job:sha(R/(job+".json")) for job in SCREENS},
                                  packets=packets, seal=sha(OUT/"nominations.json")))
    print("target pairs",len(nominations()),"packets",len(packets))


def matched(n):
    basis,cards=checks_for_basis(),texts()
    counts=Counter()
    relations=Counter()
    jobs=target_jobs(nominations())
    manifest=read(OUT/"matches.json")
    require(manifest["nominations"]=={job:sha(R/(job+".json")) for job in SCREENS} and
            manifest["seal"]==sha(OUT/"nominations.json") and manifest["packets"].keys()==jobs.keys(),
            "Changed target ballots")
    for job,group in jobs.items():
        data=read(R/(job+".json"))
        require(group.keys()==data.keys(),job+" incomplete sources")
        for s,ts in group.items():
            specmap=shuffled(job,s,cards)
            require(set(ts)==data[s].keys(),job+"/"+s+" missing targets")
            for t,row in data[s].items():
                yes, reason = row
                require(reason.strip() and yes.keys()<=specmap.keys(), job+"/"+s+"/"+t)
                for letter, units in yes.items():
                    require(units and len(units)==len(set(units)) and
                            set(units)<=set(basis[s])|{"new"},job+"/"+s+"/"+t+" unknown check")
                    for a in specmap[letter]:
                        counts[a,s,t]+=1
                        for u in units:
                            if u!="new":
                                relations[a,s,u,t]+=1
    kept,_,_=fidelity(n)
    hits={a:frozenset(t for (arm,s,t),w in counts.items() if arm==a and w>=n) for a in ARMS}
    links={a:frozenset((s,u,t) for (arm,s,u,t),w in relations.items() if arm==a and w>=n
                    and (s,u) in kept[a]) for a in ARMS}
    return hits,links,counts,relations


def negative_packets():
    check_old()
    valid={s:r for s,r in read(OLD/"bounds.json").items() if read(OLD/"verified.json")[s]["valid"]}
    require(len(valid)==19,"Different challenge")
    cards,basis = texts(),checks_for_basis()
    pins={}
    for i in "123":
        job="risk"+i
        packet={s:dict(valid=x,criteria=basis[s],cards=blind(job,s,cards)) for s,x in valid.items()}
        save(WORK/(job+".json"),packet)
        pins[job]=digest(packet)
    save(OUT/"negatives.json",dict(identities=identity(), packets=pins, inputs=sorted(valid)))


def hazards(n):
    check_old()
    valid={s for s,x in read(OLD/"verified.json").items() if x["valid"]}
    basis,cards=checks_for_basis(),texts()
    tally,good=Counter(),Counter()
    for i in "123":
        job="risk"+i
        rows=read(R/(job+".json"))
        require(rows.keys()==valid,job+" missing entries")
        for s,row in rows.items():
            labels=shuffled(job,s,cards)
            judgments,why=row
            require(labels.keys()==judgments.keys() and why.strip(),job+"/"+s)
            for k,label in judgments.items():
                require(label in ("risk","empty") or label in basis[s],job+"/"+s+"/"+k)
                for a in labels[k]:
                    if label=="risk":
                        tally[a,s]+=1
                    elif label!="empty":
                        good[a,s,label]+=1
    kept,_,_=fidelity(n)
    risks={a:frozenset(s for s in valid if tally[a,s]>=n) for a in ARMS}
    guard={a:frozenset(s for (arm,s,u),w in good.items() if arm==a and w>=n
                       and (s,u) in kept[a] and s not in risks[a]) for a in ARMS}
    return risks,guard


def inputs():
    previous = [OLD/(k+".json") for k in ("assignment", "flat", "results", "verified", "bounds")]
    seals = [OUT/(k+".json") for k in ("basis", "basis_lock", "faith_lock", "faith_packets", "generation",
                                        "matches", "negatives", "nominations", "notes")]
    judges = [R/(name+i+".json") for name in ("source", "faith", "note", "risk") for i in "123"]
    judges += [R/(name+".json") for name in SCREENS]
    judges += [R/f"match{i}{j}.json" for i in "123" for j in range(3)]
    return previous + seals + judges


def inventory():
    def unique(pairs):
        require(len(dict(pairs))==len(pairs), "Duplicate ballot key")
        return dict(pairs)
    for path in inputs():
        if path.parent==R:
            json.loads(path.read_text(encoding="utf-8"),object_pairs_hook=unique)
    return {str(p):sha(p) for p in inputs()}


def verify_inputs():
    ref = check_old()
    require(len(ref["keys"]) == 127 and len(set(ref["missed"])) == 107 and
            set(ref["missed"]) <= set(ref["keys"]), "Unexpected target cohort")
    require(sha(spec.__file__) == "ac43050f900109cb5324bd58fbd9268e5a7f315a9f03060d8ad288f702298e62",
            "Protocol changed")
    require(read(OUT/"generation.json")["seal"] == dict(
        abstained=0, calls=42, failures=0,
        freeze="110df7ee9304b92ea69305fc8946f1d0236cc8f77045cacef90186d8c89146c3",
        results="23b8846b13e817ef9a8770b0817468ffc68201b2f6048d19f97f6868fd3f48aa"), "Answers changed")
    require(read(OUT/"faith_packets.json")["identity"] == identity(), "Source seal changed")
    require(read(OUT/"faith_lock.json") == dict(packets=sha(OUT/"faith_packets.json"),
            readers=[sha(R/f"faith{i}.json") for i in "123"], votes=fidelity()[2]),
            "Body judgments changed")
    require(read(OUT/"notes.json")["faith"] == sha(OUT/"faith_lock.json"), "Body lock changed")
    require(read(OUT/"negatives.json")["identities"] == identity(), "Boundary material changed")
    return ref


def subset(arm, assessments, supports, sources, targets):
    """Rebuild coverage after deletion. A target may have alternative sources."""
    full = assessments[arm]
    covered = frozenset(t for s,t in supports[arm] if s in sources and t in targets)
    return spec.Assessment(
        links=frozenset((s,u,t) for s,u,t in full.links if s in sources and t in targets),
        preserved=frozenset((s,u) for s,u in full.preserved if s in sources),
        covered=covered, risk=full.risk & sources, guarded=full.guarded & sources,
        wrong_additions=full.wrong_additions & sources, failed=full.failed & sources)


def evaluate(assessments, supports, ref, cards, drop=None):
    targets = frozenset(t for t in ref["keys"] if t.split(".")[0] != drop)
    misses = targets.intersection(ref["missed"])
    sources = frozenset(s for s in cards["A"] if s.split(".")[0] != drop)
    values = {a:subset(a, assessments, supports, sources, targets) for a in ARMS}
    selected = {a:{s:cards[a][s] for s in sources} for a in ARMS}
    outcome = {a:spec.compare(values["A"], values[a], misses, selected["A"], selected[a]) for a in "BC"}
    choice = spec.candidate(outcome["B"], outcome["C"])
    if drop is not None:
        return dict(candidate=choice, base=len(outcome["B"]["base"]),
                    **{a:dict(kept=len(outcome[a]["kept"]), eligible=outcome[a]["eligible"],
                              effective=outcome[a]["effective"], raw=outcome[a]["raw"]) for a in "BC"})
    require(values == assessments, "Unbound support")
    by_arm = {}
    for a,value in values.items():
        active = {s for s,_ in value.preserved}
        visible,effective = spec.size(selected["A"], selected[a], active if a!="A" else sources)
        by_arm[a] = dict(coverage=sorted(value.covered), papers=sorted({t.split(".")[0] for t in value.covered}),
                         missed=sorted(value.covered & misses), risks=sorted(value.risk),
                         missed_without_link=sorted((value.covered & misses) - {t for s,u,t in value.links}),
                         guarded=sorted(value.guarded), useful=sorted(active), visible=visible,
                         effective=effective, links=list(map(list,sorted(value.links))),
                         preserved=list(map(list,sorted(value.preserved))),
                         support=list(map(list,sorted(supports[a]))))
    for a,trial in outcome.items():
        trial["replaced"] = sorted(set(trial["lost"]) & values[a].covered)
        # Separate cards that lost all applicable original checks from cases in
        # which the check survived but was not judged applicable to this target.
        trial["lost_details"] = {}
        for target in trial["lost"]:
            source = {(s,u) for s,u,t in values["A"].links if t == target}
            intact = source & values[a].preserved
            trial["lost_details"][target] = dict(
                original=list(map(list,sorted(source))), intact=list(map(list,sorted(intact))),
                supported_elsewhere=sorted(s for s,t in supports[a] if t == target))
        trial["added_missed"] = sorted(set(trial["added_coverage"]) & misses)
        trial["lost_missed"] = sorted(set(trial["lost_coverage"]) & misses)
    return dict(candidate=choice, arms=by_arm, comparison=outcome)


def evidence(n, ref, cards):
    kept, defects, votes = fidelity(n)
    hits, links, count, relations = matched(n)
    risks, guards = hazards(n)
    notes = note_decisions(n)
    gen = read(OUT/"generation.json")["answers"]
    assessments, supports = {}, {}
    for a in ARMS:
        failures = frozenset(r["key"] for r in gen if r["failure"] and r["arm"] == a)
        supports[a] = {(s,t) for (arm,s,t),w in count.items() if arm==a and w>=n}
        assessments[a] = spec.Assessment(links[a], frozenset(kept[a]), hits[a], risks[a], guards[a],
                                         frozenset(defects[a]), failures)
    result = evaluate(assessments, supports, ref, cards)
    for a in "BC":
        notes[a]["local_fixes"] = sorted(k for k,v in notes[a]["votes"].items() if v.get("fix",0)>=n)
        result["arms"][a]["corrections"] = notes[a]
    if n == 2:
        families = {s.split(".")[0] for s in cards["A"]}
        papers = {t.split(".")[0] for t in ref["keys"]}
        require(len(families)==13 and len(papers)==33, "Wrong deletion unit")
        result["omit_one"] = {k:evaluate(assessments, supports, ref, cards, k)
                              for k in sorted(families | papers)}
        result["votes"] = dict(on_body=votes,
            supporting={"/".join(k):v for k,v in count.items()},
            by_check={"/".join(k):v for k,v in relations.items()})
    return result


def report():
    raw = inventory()
    ref, cards = verify_inputs(), texts()
    primary = evidence(2, ref, cards)
    unanimous = evidence(3, ref, cards)
    flips = [k for k,row in primary["omit_one"].items() if row["candidate"] != primary["candidate"]]
    if primary["candidate"] != unanimous["candidate"]:
        flips.append("unanimous")
    rows = read(OUT/"generation.json")["answers"]
    usage = {a:{k:sum(row["usage"][k] for row in rows if row["arm"]==a)
                for k in ("prompt_tokens","completion_tokens","total_tokens")} for a in "BC"}
    require(inventory()==raw, "Evidence changed during scoring")
    output = dict(majority=primary, unanimous=unanimous, sensitivity_changes=flips,
                  decision="undecided" if flips else primary["candidate"],
                  pairs=len(nominations()), usage=usage, inputs=raw)
    save(OUT/"results.json",output)
    print("result", sha(OUT/"results.json"), output["decision"], len(flips), flush=True)


def server(confirm, attempt):
    # Store the evaluation in an independent folder after the generation service exits.
    import os
    from scripts.run_distill24 import run
    parent, _, guard = run.model.host()
    root = parent.parent/"distill24_evaluation_20261218"
    data = read(root/"inputs.json")
    require(data["code"]==sha(__file__) and {str(p) for p in inputs()}==data["files"].keys()
            and all(sha(root/p)==v for p,v in data["files"].items()), "Different server evidence")
    sig = sha(root/"inputs.json")
    def execute(folder):
        os.chdir(root)
        require(sha(root/"inputs.json")==sig and data["files"]==inventory(), "Changed after verification")
        report()
        save(folder/"scored.json",dict(inputs=sig, results=sha(OUT/"results.json")))
    run.runner.detached(root, attempt, sig, execute, confirm, check_host=guard)


def main():
    local = {f.__name__:f for f in (align, lock_source, collect, author_packets, notes, screening_packets,
                                     negative_packets, target_packets, report)}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[*local, "export", "run", "confirm"])
    parser.add_argument("--attempt",type=int,default=1)
    args=parser.parse_args()
    if args.action in local:
        local[args.action]()
    elif args.action=="export":
        verify_inputs()
        align()
        screening_packets()
        target_packets()
        notes()
        negative_packets()
        files=inventory()
        save(WORK/"inputs.json",dict(files=files,code=sha(__file__)))
        print(sha(WORK/"inputs.json"),len(files))
    else:
        server(args.action=="confirm",args.attempt)


if __name__ == "__main__":
    main()

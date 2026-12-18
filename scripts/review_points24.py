"""Bind the completed first answers, then create hidden-arm assignments and score them."""
import argparse
from collections import Counter
import json
from pathlib import Path

from rule_framework.verified_resume import read, digest, sha
from rule_framework.verifier_english import verify_visible_users
from scripts import run_points24 as batch, select_points24 as spec

require=batch.require
OUT=Path("experiments/points24")
WORK=Path("results/points24_review_20261218")
R=OUT/"reviews"
SEAL="7982069d772fb4e59f1caaa12986c7b638950c070251ce86719a626613e526e0"
READERS=("one","two","three")


def save(path,value):
    if path.exists():
        require(read(path)==value, "Different frozen file "+str(path))
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,sort_keys=True,indent=2)
        stream.write("\n")


def bound():
    """Server independently decoded the token IDs twice. Locally bind anchors to the sealed files."""
    root=batch.LOCAL
    seal=read(root/"sealed.json")
    require(sha(root/"freeze.json")==seal["freeze"]==SEAL and seal["calls"]==66 and
            sha(root/"inputs.json")==seal["inputs"], "No complete point seal")
    rows=read(root/"answers.json")
    require(digest(rows)==seal["results"], "Response table changed")
    public=read(root/"inputs.json")["rows"]
    for job, row in zip(batch.verify(root),rows,strict=True):
        p=root/"calls"/job["pin"]
        require(row==read(p/"result.json") and set(row["files"])==
                {"request.json","response.json","raw.json","endpoint.json","visible.json"}
                and all(sha(p/k)==v for k,v in row["files"].items()), "Unbound receipt")
        wire=read(p/"request.json")["request"]
        rec=read(p/"response.json")
        raw=read(p/"raw.json")
        visible=read(p/"visible.json")
        require(wire==job["request"] and digest(wire)==job["pin"] and
                raw["model"]==batch.prev.MODEL and rec["model_ids"]==[batch.prev.MODEL] and
                rec["raw_sse_sha256"]==row["files"]["raw.json"] and
                digest(raw["prompt_token_ids"])==row["prompt"]==visible["binding"]["sha256"]
                and visible["actual"].count(spec.PROMPT)==1 and
                raw["usage"]==rec["usage"]==row["usage"] and rec["elapsed_seconds"]==row["elapsed"],
                "Different model or request")
        verify_visible_users(visible["actual"],wire["messages"])
        replay=batch.point_result(job,rec.get("content"),rec.get("error"))
        require(all(row[k]==v for k,v in replay.items()),"Different original selection")
    attempts=[x.parent for x in (root/"attempts").glob("*/exit.json") if read(x)["code"]==0]
    require(len(attempts)==1, "Missing completion")
    folder=attempts[0]
    release=read(folder/"release.json")
    require(read(folder/"disconnect_acceptance.json")["passed"] and not release["owned_gpu_pids"] and
            not release["session_workers"] and not release["port_listeners"] and
            not any(release["gauges"].values()),"Service not released")
    return public, rows, seal


def assignments(papers,rows,seal):
    """Use only the offsets for aliasing. Hide ranks, duplicates and the number of proposers."""
    indices={}
    for paper in papers:
        i=paper["i"]
        points=[slot for row in rows if row["i"]==i for slot in row["points"] if slot]
        unique={(p["start"],p["end"]):p for p in points}
        for (start,end),p in unique.items():
            require(paper["public"]["prediction"][start:end]==p["quote"],"Unbound point")
        indices[i]=[unique[k] for k in sorted(unique)]
    jobs={}
    for reader in READERS:
        def priority(key):
            return digest([seal["results"],reader,key])
        cases={}
        for i in sorted(indices,key=priority):
            if not indices[i]:
                continue
            keys={}
            for point in indices[i]:
                key="P"+priority([i,point["start"],point["end"]])[:10]
                require(key not in keys,"Alias collision")
                keys[key]=point
            cases[i]=dict(sorted(keys.items()))
        require(sum(map(len,cases.values()))==len({k for q in cases.values() for k in q}),"Repeated ID")
        jobs[reader]=cases
    return jobs


def check_quotes(papers, rows):
    """Explain lost slots using only the original text. Never propose a replacement."""
    by_arm = {a: Counter() for a in batch.ARMS}
    for row in rows:
        if row["failure"]:
            continue
        source = papers[row["i"]-1]["public"]["prediction"]
        lines = [s.strip() for s in source.splitlines() if s.strip()]
        folder = batch.LOCAL/"calls"/row["pin"]
        choices = json.loads(read(folder/"response.json")["content"])["points"]
        for rank, (choice, point) in enumerate(zip(choices, row["points"], strict=True), 1):
            if choice is None:
                continue
            line, fragment = choice
            require(type(line) is int and 1 <= line <= len(lines), "Unexpected line index")
            candidate = lines[line-1]
            if fragment is None:
                kind = "whole_line"
            elif fragment not in candidate:
                kind = "other_line" if any(fragment in text for text in lines) else "no_literal_match"
            elif candidate.find(fragment) != candidate.rfind(fragment):
                kind = "ambiguous"
            else:
                kind = "substring"
            valid = kind in ("whole_line", "substring")
            require(valid == (point is not None) == (rank not in dict(row["invalid"])),
                    "Direct line audit disagrees with the anchor parser")
            if valid:
                require(point["quote"] == (candidate if fragment is None else fragment), "Changed quote")
            by_arm[row["arm"]][kind] += 1
    return by_arm


def pack():
    papers,rows,seal=bound()
    print("Literal line audit",check_quotes(papers,rows))
    # Only this post-seal step reads the target labels. No reference text or prior judgments.
    from scripts import audit_sources33 as audit
    labels=audit.originals()[-1]
    annotated=read("experiments/local_judge33/annotations.json")
    require(digest(labels)==spec.GOLD_DIGEST and len(labels)==len(papers)==33,"Gold drift")
    private, table={},[]
    for item,lab,ann in zip(papers,labels,annotated["annotations"],strict=True):
        i=item["i"]
        require(lab["id"]==item["sid"]==ann["id"] and
                all(lab[k]==v for k,v in item["public"].items()),"Different original solution")
        scope=ann["annotation"]["result"]["uncertain_scopes"]
        private[i]=dict(**item["public"],roots=lab["roots"],uncertain_scopes=scope)
        table.append(dict(i=i,family=item["family"],public=digest(item["public"]),
                          roots=[e["root_id"] for e in lab["roots"]],partial=bool(scope)))
    require(sum(x["partial"] for x in table)==11 and sum(len(x["roots"]) for x in table)==127,
            "Changed unresolved scope")
    judges=assignments(papers,rows,seal)
    packets={}
    for reader,by_paper in judges.items():
        manifest=[]
        for index,(i,keys) in enumerate(by_paper.items(),1):
            packet=dict(task=spec.BALLOT,**private[i],points=keys)
            name=f"{index:02}.json"
            save(WORK/reader/name,packet)
            manifest.append(dict(file=name,i=i,packet=digest(packet),aliases=keys))
        packets[reader]=manifest
    publication=dict(gold=spec.GOLD_DIGEST,seal=seal,papers=table,answers=rows)
    save(OUT/"selections.json",publication)
    save(OUT/"assignments.json",dict(selections=sha(OUT/"selections.json"),packets=packets))
    print("Distinct selected points",sum(len(p["aliases"]) for p in packets[READERS[0]]))
    print("Cases",[(r,len(v)) for r,v in packets.items()])
    print("Roots",list(private[1]["roots"][0].keys()))
    print("Sealed",seal)


def ballots(reader,assignment,papers):
    def unique(values):
        require(len(values)==len(dict(values)), "Duplicate ballot key")
        return dict(values)
    path=R/(reader+".json")
    data=json.loads(path.read_text(encoding="utf-8"),object_pairs_hook=unique)
    expected={key for case in assignment for key in case["aliases"]}
    require(data.keys()==expected,reader+" missing or extra ballots")
    mapping={}
    for case in assignment:
        i=case["i"]
        for k,p in case["aliases"].items():
            point=spec.Point(**p)
            require((i,point) not in mapping,"Duplicated anchor")
            spec.consensus([data[k]]*3,papers[i]["roots"])
            mapping[i,point]=data[k]
    return mapping


def ground():
    values=read(OUT/"selections.json")
    manifest=read(OUT/"assignments.json")
    rows=values["answers"]
    require(sha(OUT/"selections.json")==manifest["selections"] and values["gold"]==spec.GOLD_DIGEST
            and values["seal"]["freeze"]==SEAL and values["seal"]["results"]==digest(rows)
            and values["seal"]["calls"]==len(rows)==66 and sha(spec.__file__)==batch.VERSION, "Wrong batch")
    papers={p["i"]:p for p in values["papers"]}
    require(set(papers)==set(range(1,34)) and sum(len(set(p["roots"])) for p in papers.values())==127,
            "Expected 33 complete papers")
    pair={(r["i"],r["arm"]):r for r in rows}
    require(len(pair)==len(rows) and set(pair)=={(i,a) for i in papers for a in batch.ARMS},
            "Missing or repeated group")
    sets=[ballots(name,manifest["packets"][name],papers) for name in READERS]
    expected={(r["i"],spec.Point(**p)) for r in rows for p in r["points"] if p}
    require(all(s.keys()==expected for s in sets),"Missing point votes")
    return papers,pair,{k:[s[k] for s in sets] for k in sorted(expected,key=lambda x:(x[0],x[1].start,x[1].end))}


def vote_labels(ballots):
    tally=Counter(d["kind"] if d["kind"]!="hit" else "hit/"+d["root"] for d in ballots)
    return next((k for k,w in tally.items() if w>=2),"split")


def describe(papers,pairs,votes):
    records=[]
    inspections={a:Counter() for a in batch.ARMS}
    for i,metadata in papers.items():
        roots=metadata["roots"]
        groups={a:pairs[i,a] for a in batch.ARMS}
        points={a:[spec.Point(**p) if p else None for p in r["points"]] for a,r in groups.items()}
        panel={p:n for (idx,p),n in votes.items() if i==idx}
        results={n:{p:spec.consensus(v,roots,n) for p,v in panel.items()} for n in (2,3)}
        row=dict(i=i, family=metadata["family"], partial=metadata["partial"],slots={},clean=True)
        for a,r in groups.items():
            t=inspections[a]
            t["prompt_tokens"]+=r["usage"]["prompt_tokens"]
            t["completion_tokens"]+=r["usage"]["completion_tokens"]
            t["elapsed_seconds"]+=r["elapsed"]
            t["failed_requests"]+=int(bool(r["failure"]))
            t["invalid_addresses"]+=len(r["invalid"])
            row["clean"] &= not (r["failure"] or r["invalid"])
            seen=set()
            entries=[]
            for j,p in enumerate(points[a],1):
                if p is None:
                    name="failed" if r["failure"] else "invalid" if j in dict(r["invalid"]) else "empty"
                    t[name]+=1
                    entries.append(name)
                else:
                    t["addressed"]+=1
                    t["repeat_address"]+=int(p in seen)
                    seen.add(p)
                    label=vote_labels(panel[p])
                    t[label.split("/")[0]]+=1
                    entries.append(label)
            row["slots"][a]=entries
        for mode in ("primary","first","equal","unanimous"):
            row[mode]=spec.paired_counts(points["plain"],points["history"],
                    results[3 if mode=="unanimous" else 2],roots,"primary" if mode=="unanimous" else mode)
        row["common_budget"]=min(sum(p is not None for p in seq) for seq in points.values())
        records.append(row)
    return records,inspections


def aggregate(records,mode):
    rows=[p[mode] for p in records]
    count=len(records)
    quota=(sum(p["common_budget"] for p in records) if mode=="equal"
           else count if mode=="first" else count*spec.BUDGET)
    keys=("plain","history","shared","added","lost")
    roots={key:sorted(f"T{p['i']:02}.{r}" for p in records for r in p[mode][key]) for key in keys}
    numbers={k:len(v) for k,v in roots.items()}
    net=sum(p["delta"] for p in rows)
    require(net==numbers["added"]-numbers["lost"]==numbers["history"]-numbers["plain"]
            and all(len(v)==len(set(v)) for v in roots.values()),"Double counted roots")
    return dict(papers=count,budget=quota,counts=numbers,net=net,
                any_hit={a:sum(bool(p[a]) for p in rows) for a in batch.ARMS},
                win=sum(p["delta"]>0 for p in rows),tie=sum(p["delta"]==0 for p in rows),
                loss=sum(p["delta"]<0 for p in rows),roots=roots)


def inventory():
    return {str(p):sha(p) for p in [OUT/"selections.json",OUT/"assignments.json",
                                    *(R/(name+".json") for name in READERS)]}


def report():
    raw=inventory()
    papers,pairs,votes=ground()
    rows,inspection=describe(papers,pairs,votes)
    summaries={m:aggregate(rows,m) for m in ("primary","unanimous","first","equal")}
    summaries["clean"]=aggregate([r for r in rows if r["clean"]],"primary")
    main=summaries["primary"]
    for a in batch.ARMS:
        count=main["counts"][a]
        inspection[a]["duplicate_root"]=inspection[a]["hit"]-count
        inspection[a]["per_slot"]=count/main["budget"]
        inspection[a]["root_recall"]=count/127
    stats=spec.contrast([row["family"] for row in rows],[row["primary"]["delta"] for row in rows])
    require(stats["net"]==main["net"] and main["budget"]==66,"Inconsistent paired result")
    summary=dict(inputs=raw,points=len(votes),unanimous_votes=sum(
             len({(r["kind"],r["root"]) for r in v})==1 for v in votes.values()),
             contrasts=summaries,details=rows,inspection=inspection,stats=stats)
    require(raw==inventory(),"Mid-score drift")
    save(OUT/"results.json",summary)
    print("Primary sealed",sha(OUT/"results.json"),main["counts"],stats["interval"],stats["p"],flush=True)
    # Use the earlier material audit only after committing the paired outcome.
    previous=OUT.parent/"distill24"/"results.json"
    require(sha(previous)=="f150c486e6d15ccbe7735cdc15c65c2fafb5d3246112c1cb1fe4ee0df663834d",
            "Changed subgroup evidence")
    supported=set(read(previous)["majority"]["arms"]["A"]["coverage"])
    all_ids={f"T{i:02}.{k}" for i,paper in papers.items() for k in paper["roots"]}
    require(len(supported)==27 and supported<=all_ids,"Unknown evidence identifiers")
    splits={}
    for name,pool in (("supported",supported),("other",all_ids-supported)):
        splits[name]=dict(denominator=len(pool),**{k:sorted(pool.intersection(v))
                                               for k,v in main["roots"].items()})
    save(OUT/"strata.json",dict(results=sha(OUT/"results.json"),previous=sha(previous),groups=splits))
    print("Sealed subgroup",sha(OUT/"strata.json"),flush=True)


def export():
    pack()
    ground()
    save(WORK/"score.json",dict(files=inventory(),program=sha(__file__),design=sha(spec.__file__)))
    print(sha(WORK/"score.json"))


def server(confirm,attempt):
    import os
    parent,_,guard=batch.run.model.host()
    root=parent.parent/(batch.STUDY+"_review")
    contents=read(root/"score.json")
    require(sha(__file__)==contents["program"] and sha(spec.__file__)==contents["design"]
            and all(sha(root/k)==v for k,v in contents["files"].items()),"Evidence drift")
    sig=sha(root/"score.json")
    def score(folder):
        os.chdir(root)
        require(inventory()==contents["files"] and sha(root/"score.json")==sig,"Inputs changed")
        report()
        save(folder/"scored.json",dict(inputs=sig,primary=sha(OUT/"results.json"),strata=sha(OUT/"strata.json")))
    batch.run.runner.detached(root,attempt,sig,score,confirm,check_host=guard)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pack","export","run","confirm","report"))
    parser.add_argument("--attempt",type=int,default=1)
    args=parser.parse_args()
    if args.action in ("run","confirm"):
        server(args.action=="confirm",args.attempt)
    else:
        {"pack":pack,"report":report,"export":export}[args.action]()


if __name__=="__main__":
    main()

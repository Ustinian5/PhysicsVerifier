"""Register the adjudicated 33 submissions and the frozen, pooled diagnosis panel."""
import json
from scripts import audit_auto_position33 as auto, audit_multi_position33 as multi, local_judge33_gold as gold
from rule_framework import step_match_lines as lines
from rule_framework.verified_resume import read, digest

ROOT=gold.ROOT
immutable,require=gold.base.immutable,gold.require
ARMS=(*auto.ARMS,"U","V")


def publication(rows):
    old,_,a,_,_=auto.corpus(auto.run.ROOT)
    base,b,_,_=multi.corpus(multi.study.RUN)
    require(base["rows"]==old,"Different controls")
    groups=[]; jobs={}; seen={}
    for i,(src,row) in enumerate(zip(old,rows,strict=True),1):
        require(gold.base.ann.ref.public(src)==gold.base.ann.ref.public(row),"Different answer")
        sid=row["id"]
        for arm in ARMS:
            rec=(a if arm in auto.ARMS else b)[sid,arm]
            keys=[]
            for d in rec["diagnostics"]:
                k=digest([sid,lines.messages(src,d)])
                msg=lines.messages(row,d)
                j=digest([sid,msg])
                job=dict(i=i,diagnosis=json.loads(msg[1]["content"])["published_diagnosis"],base=j)
                require(jobs.setdefault(k,job)==job and seen.setdefault(j,k)==k,"Changed deduplication")
                keys.append(k)
            groups.append(dict(i=i,arm=arm,status=rec["status"],failed=rec["failed"],keys=keys))
    require(len(groups)==264 and len(jobs)==297 and sum(len(x["keys"]) for x in groups)==327,
            "Unexpected number of publications")
    return dict(groups=groups,jobs=jobs)


def visible(row,diagnosis):
    return lines.messages(row,dict(message=diagnosis["message"],evidence=dict(quote=diagnosis["quote"])))


def blind(rows,panel,replica,write=False):
    group={}; keys={}
    for k in sorted(panel["jobs"],key=lambda k:digest([replica,k])):
        d=panel['jobs'][k]
        row=rows[d["i"]-1]
        msg=visible(row,d["diagnosis"])
        require(digest([row["id"],msg])==d["base"],"Changed base job")
        packet=json.loads(msg[1]["content"])
        item=packet.pop("published_diagnosis")
        name=digest([replica,d["base"]])[:12]
        p=group.setdefault(d["i"],dict(instruction=lines.INSTRUCTION,paper=packet,diagnoses=[]))
        require(packet==p["paper"] and name not in keys,"Unpaired manuscript")
        keys[name]=k
        p["diagnoses"].append([name,item])
    require(len(group)==33,"Missing manuscript")
    for i,x in group.items():
        immutable(ROOT/replica/f'{i:02}'/'packet.json',x,write)
    return keys


def prepare():
    rows,_,_=gold.freeze()
    panel=publication(rows)
    immutable(ROOT/'panel.json',panel,True)
    for replica in ('judge1','judge2'):
        blind(rows,panel,replica,True)


def publish(write=False):
    from scripts import run_local_judge33 as remote
    rows,_,m=gold.freeze()
    panel=publication(rows)
    cards,record=gold.apply_cards(rows)
    plan=remote.plan(rows,panel,cards)
    immutable(ROOT/'panel.json',panel,False)
    immutable(ROOT/'cards.json',cards,write)
    immutable(ROOT/'card_review.json',record,write)
    immutable(ROOT/'freeze.json',plan,write)
    return rows,panel,cards


def adjudications(write=False):
    rows,_,_=gold.freeze()
    panel=publication(rows)
    immutable(ROOT/'panel.json',panel,False)
    results={}
    for stage in ('judge1','judge2'):
        keys=blind(rows,panel,stage)
        decisions={}
        for i,row in enumerate(rows,1):
            p=ROOT/stage/f'{i:02}'
            q,v=read(p/'packet.json'),read(p/'value.json')
            require(v['request']==digest(q) and set(v['decisions'])=={key for key,obj in q['diagnoses']},
                    'Changed or incomplete blind response')
            for short,raw in v["decisions"].items():
                k=keys[short]
                require(k not in decisions and panel["jobs"][k]["i"]==i,"Different blind item")
                value=lines.validate(row,raw)
                require(value['location_status'] in ('located','no_passage') and
                        value["effective_decision"]["disposition"]!="unclear","Invalid judge decision")
                decisions[k]=raw
        require(decisions.keys()==panel['jobs'].keys(),"Incomplete judgments")
        results[stage]=decisions
    immutable(ROOT/"codex.json",results,write)
    return results

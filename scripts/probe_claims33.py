"""Blind contrast pairs on all 69 roots without a positive in either original Codex round."""
import argparse
import json

import numpy as np

from scripts import run_claims33 as run, score_claims33 as scoring

read,digest,sha,require,write = run.read,run.digest,run.sha,run.require,run.write
ROOT = run.ROOT/'probes'
INTENT = """For the given target write a short natural criticism that identifies its physical cause
and corrects it, and a similarly plausible criticism on the same excerpt that does not.
Use your own wording. Vary whether the direction is explicit or follows unambiguously.
For the second criticism follow the specified mode. Include no labels, item numbers or grading talk.
Use only supplied material. Do not examine any checker outputs, comparisons or other annotations."""


def select(rows,panel,control):
    touched={(panel['jobs'][k]['i'],r) for d in control['codex'].values() for k,v in d.items()
             if v['disposition']=='same_root' for r in v['root_ids']}
    hold=[(i,item['root_id']) for i,row in enumerate(rows,1) for item in row['roots']
          if (i,item['root_id']) not in touched]
    require(len(hold)==69 and len({i for i,k in hold})==26,'Unexpected unseen-root panel')
    return {pair:('reverse','nearby','symptom')[n%3] for n,pair in
            enumerate(sorted(hold,key=lambda pair:digest([run.base.SEED,pair])))}


def prepare(stage):
    rows,original,claims=run.verify(run.ROOT)
    control=read(run.ROOT/'control.json')
    require(digest(control)==scoring.CONTROL,'Wrong parent votes')
    hold=select(rows,original,control)
    panel=dict(jobs={})
    keys={}
    for i,row in enumerate(rows,1):
        items={e['root_id']:dict(root=e,mode=hold[i,e['root_id']]) for e in row['roots']
               if (i,e['root_id']) in hold}
        if not items:
            continue
        p=ROOT/'writers'/f'{i:02}'
        packet=dict(assignment=INTENT,problem=row['question'],context=row['context'],items=items)
        write(p/'packet.json',packet)
        if stage=='make':
            continue
        reply=read(p/'value.json')
        require(reply['packet']==digest(packet) and set(reply['pairs'])==set(items),'Missing item')
        for k,spec in items.items():
            pair=reply['pairs'][k]
            require(len(pair)==2 and all(x.strip() for x in pair),'Incomplete pair')
            for j,message in enumerate(pair):
                diag=dict(message=message,quote=spec['root']['quote'])
                key=digest([row['id'],diag])
                require(key not in keys and not any(d['i']==i and d['diagnosis']==diag
                                                     for d in original['jobs'].values()), 'Duplicate diagnosis')
                panel['jobs'][key]=dict(i=i,diagnosis=diag)
                keys[key]=dict(i=i,target=k,mode=spec['mode'],planned_support=not j)
    if stage=='make':
        return
    write(ROOT/'panel.json',panel)
    write(ROOT/'design.json',keys)
    ref={}
    for which in ('judge1','judge2'):
        ref[which]={}
        for i,row in enumerate(rows,1):
            order=sorted((k for k,v in panel['jobs'].items() if v['i']==i),key=lambda k:digest([which,k]))
            if not order:
                continue
            mapping={digest([which,k])[:12]:k for k in order}
            entries=[[alias,panel['jobs'][k]['diagnosis']] for alias,k in mapping.items()]
            msg=run.base.messages(row,panel['jobs'][order[0]])
            payload=json.loads(msg[1]['content'])
            payload.pop('published_diagnosis')
            data=dict(instruction=msg[0]['content'],paper=payload,diagnoses=entries)
            folder=ROOT/which/f'{i:02}'
            write(folder/'packet.json',data)
            if stage=='blind':
                continue
            v=read(folder/'value.json')
            require(v['request']==digest(data) and set(v['decisions'])==set(mapping),'Partial probe review')
            for key,raw in v['decisions'].items():
                verdict=run.base.lines.validate(row,raw)
                require(verdict['location_status'] in ('located','no_passage') and
                        verdict['effective_decision']['disposition']!='unclear','Incomplete reference')
                ref[which][mapping[key]]=raw
    if stage=='blind':
        return
    write(ROOT/'references.json',ref)
    write(ROOT/'freeze.json',plan(run.ROOT,rows,panel,claims,digest(ref),digest(keys)))


def plan(out,rows,panel,claims,ref,design):
    src=read(out/'freeze.json')
    tasks=run.tasks(rows,panel,claims)
    schedule=[[k,v,h] for k,v,_,_,h,_ in tasks]
    require(len(set(h for _,_,h in schedule))==414 and len(panel['jobs'])==138 and
            not ({h for _,_,h in src['schedule']}&{h for _,_,h in schedule}),'Probe leakage')
    return dict(parent=sha(out/'freeze.json'),model=src['model'],panel=digest(panel),design=design,
                seed=src['seed'],references=ref,primary=src['primary'],schedule=schedule,
                study=src['study'],execution=sha(__file__),purpose='stress_test_new_claims_same_papers')


def verify(parent):
    rows,_,claims=run.verify(parent)
    out=parent/'probes'
    panel=read(out/'panel.json')
    frozen=read(out/'freeze.json')
    require(frozen==plan(parent,rows,panel,claims,frozen['references'],frozen['design']),'Probe changed')
    return rows,panel,claims


def analysis(rows,panel,design,refs,answers,plan):
    stats=scoring.stats
    votes,ties=scoring.adjudicate(answers)
    strong={j:{k:run.base.lines.validate(rows[panel['jobs'][k]['i']-1],v) for k,v in d.items()}
            for j,d in refs.items()}
    papers=sorted({v['i'] for v in panel['jobs'].values()})
    n=len(papers)
    sample=np.random.default_rng(plan['seed']).integers(n,size=(plan['study']['bootstrap'],n))
    weights=np.array([np.bincount(x,minlength=n) for x in sample])
    compact=dict(jobs={k:dict(i=papers.index(v['i'])+1) for k,v in panel['jobs'].items()})
    results={}
    for primary,peer in [('judge1','judge2'),('judge2','judge1')]:
        reference={k:dict(v,sid=design[k]['i']) for k,v in strong[primary].items()}
        report=stats.concordance(compact,reference,
                dict(detailed=votes['vote'],base=votes['blind'],peer=strong[peer]),weights)
        groups={}
        for group in ('positive','reverse','nearby','symptom'):
            subset=[k for k,v in design.items() if ('positive' if v['planned_support'] else v['mode'])==group]
            groups[group]=stats.panel_counts(subset,votes['vote'],reference)
        counts={m:stats.panel_counts(sorted(design),d,reference) for m,d in votes.items()}
        cmp=report['comparisons']['detailed-peer']
        results[primary]=dict(scores=counts,by_design=groups,peer=report['scores']['peer'],
                              paired_vs_peer=cmp,noninferior=cmp['ci'][0]>-plan['study']['noninferiority'])
    return dict(papers=n,diagnoses=len(design),ties=ties,comparisons=results,ballots=digest(answers))


def score(out,data):
    r,p,_=data
    design,ref,answers,freeze=[read(out/(x+'.json')) for x in ('design','references','answers','freeze')]
    require(digest(ref)==freeze['references'] and digest(design)==freeze['design'] and
            read(out/'readout.json')==dict(freeze=sha(out/'freeze.json'),answers=digest(answers)),
            'Probe mismatch')
    write(out/'score'/'summary.json',analysis(r,p,design,ref,answers,freeze))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('make','blind','freeze','verify','run','confirm','score','confirm-score'))
    parser.add_argument('--attempt',type=int,default=1)
    a=parser.parse_args()
    if a.action in ('make','blind','freeze'):
        prepare(a.action)
        return
    path,on13,guard=run.model.host()
    parent=path.parent/run.NAME
    data=verify(parent)
    out=parent/'probes'
    signature=sha(out/'freeze.json')
    if a.action=='verify':
        print(signature)
        return
    if a.action in ('score','confirm-score'):
        folder=out/'score'
        folder.mkdir(exist_ok=True)
        sig=digest([signature,sha(out/'readout.json'),sha(scoring.__file__),sha(scoring.stats.__file__)])
        run.runner.detached(folder,a.attempt,sig,lambda f:score(out,data),a.action=='confirm-score',check_host=guard)
    else:
        run.runner.detached(out,a.attempt,signature,lambda f:run.execute(out,data,f,on13,signature),
                            a.action=='confirm',check_host=guard)


if __name__=='__main__':
    main()

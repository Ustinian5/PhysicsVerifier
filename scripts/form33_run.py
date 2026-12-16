"""Score the same words with and without role indices. Each ruling concerns one diagnosis."""
import argparse
import json
from scripts import form33_policy as policy, form33_generate as src, form33_template as template
from rule_framework.verified_resume import digest, sha, read

base,require,write=src.base,src.require,src.write
ROOT=src.ROOT
FROZEN='3f20f310e31ec4e8f4cd563035d2c87b567f9872bc3ea61f13197f1d5101b68d'
TEMPLATE='e2fcf5c4dd8bd84aa27a7dffb6995266bad641617633c4b51796b87daf32270a'
SERIES=('existing','native')


def previous():
    require(sha(src.prev.ROOT/'freeze.json')==src.PARENT,'Changed eight-arm study')
    return src.prev.verify(src.prev.ROOT)[:2]


def read_panel(parent):
    data,jobs=src.verify(parent)
    require(sha(parent/'freeze.json')==FROZEN,'Unexpected checker')
    values=read(parent/'answers.json')
    result=src.panel(data,jobs,values)
    require(result==read(parent/'publish.json') and
            read(parent/'readout.json')==dict(freeze=FROZEN,answers=digest(values),publish=digest(result)),
            'Changed native diagnoses')
    out=parent/'template'
    data,jobs,_=template.verify(parent)
    require(sha(out/'freeze.json')==TEMPLATE,'Wrong checker version')
    values=read(out/'answers.json')
    current=template.panel(data,jobs,values)
    require(current==read(out/'publish.json') and
            read(out/'readout.json')==dict(freeze=TEMPLATE,answers=digest(values),publish=digest(current)),
            'Changed template outputs')
    return dict(current,roles=result['roles'])


def blind(rows,panel,judge,collect):
    result={}
    for i,row in enumerate(rows,1):
        keys=[k for k,d in panel['jobs'].items() if d['i']==i]
        if not keys:
            continue
        keys.sort(key=lambda k:digest([judge,k,'native']))
        aliases={digest(['independent',judge,k])[:12]:k for k in keys}
        jobs=[[tag,panel['jobs'][k]['diagnosis']] for tag,k in aliases.items()]
        msg=base.messages(row,panel['jobs'][keys[0]])
        paper=json.loads(msg[1]['content'])
        paper.pop('published_diagnosis')
        packet=dict(instruction=msg[0]['content'],paper=paper,diagnoses=jobs)
        path=ROOT/judge/f'{i:02}'
        write(path/'packet.json',packet)
        if not collect:
            continue
        response=read(path/'value.json')
        require(response['request']==digest(packet) and response['decisions'].keys()==aliases.keys(),
                f'Missing blind item in {path}')
        for alias,v in response['decisions'].items():
            approved=base.lines.validate(row,v)
            require(approved['location_status'] in ('located','no_passage') and
                    approved['effective_decision']['disposition']!='unclear','Unresolved blind decision')
            result[aliases[alias]]=v
    if collect:
        require(result.keys()==panel['jobs'].keys(),'Lost new diagnostic')
    return result


def prepare_blind(collect):
    rows,_=previous()
    panel=read_panel(ROOT)['panel']
    refs={j:blind(rows,panel,j,collect) for j in ('judge1','judge2')}
    if collect:
        write(ROOT/'native_refs.json',refs)
    print('diagnoses',len(panel['jobs']),'publications',sum(len(g['keys']) for g in panel['groups']))


def entries(panel,roles,native):
    return {k:policy.record(j['diagnosis'],None if native else roles[digest(j['diagnosis']['message'])],native)
            for k,j in panel['jobs'].items()}


def prepare():
    rows,original=previous()
    trials=read_panel(ROOT)
    p=ROOT/'review'
    write(p/'labels.json',rows)
    write(p/'panel.json',original)
    verify(ROOT,True)


def verify(parent,prepare=False):
    directory=parent/'review'
    rows=read(directory/'labels.json')
    original=read(directory/'panel.json')
    data=read_panel(parent)
    require(len(rows)==33 and sum(len(row['roots']) for row in rows)==127 and len(original['jobs'])==297,
            'Unknown parent version')
    runs={}
    jobs={}
    schedules={}
    for name,pnl in zip(SERIES,(original,data['panel'])):
        rec=entries(pnl,data['roles'],name=='native')
        links,tasks=policy.tasks(rows,pnl,rec)
        runs[name]=(pnl,links)
        jobs.update(tasks)
        schedules[name]=dict(panel=digest(pnl),text=digest(rec),map=digest(links),distinct=len(tasks))
    ids=sorted(jobs,key=lambda h:digest([base.SEED,'form',h]))
    code=sha(policy.__file__)
    cfg=src.configuration(dict(read=policy.REVIEW,challenge=policy.CHALLENGE),4096,'form33_judge',code)
    protocol=dict(generation=TEMPLATE,roles=FROZEN,publications=digest(data),labels=digest(rows),execution=sha(__file__),
                  model=cfg,runs=schedules,schedule=ids,seed=base.SEED,study=src.prev.read_plan_rules(),
                  primary_format='roles minus text, same critic words in fixed order',
                  primary_other='both',reference='judge1',replicate='judge2',
                  existing_baseline='attribution',native_baseline='text',exploratory=['challenge','veto'])
    if prepare:
        write(directory/'freeze.json',protocol)
    require(protocol==read(directory/'freeze.json'),'Review changed')
    print('review',sha(directory/'freeze.json'),len(ids))
    return rows,runs,[jobs[h] for h in ids],cfg


def execute(parent,folder,on13,signature,data):
    rows,runs,tasks,cfg=data
    out=parent/'review'
    values=src.batch(out,folder,on13,signature,tasks,lambda t:cfg)
    write(out/'answers.json',values)
    scores={name:policy.combine(rows,pnl,mapping,values) for name,(pnl,mapping) in runs.items()}
    write(out/'rulings.json',scores)
    write(out/'readout.json',dict(freeze=signature,answers=digest(values),rulings=digest(scores)))
    write(folder/'replay.json',dict(result=sha(out/'readout.json')))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['blind','collect','prepare','verify','run','confirm'])
    ap.add_argument('--attempt',type=int,default=2)
    a=ap.parse_args()
    if a.action=='prepare':
        return prepare()
    if a.action in ('blind','collect'):
        return prepare_blind(a.action=='collect')
    root,on13,guard=src.prev.model.host()
    parent=root.parent/src.NAME
    out=parent/'review'
    data=verify(parent)
    signature=sha(out/'freeze.json')
    if a.action!='verify':
        src.prev.runner.detached(out,a.attempt,signature,lambda f:execute(parent,f,on13,signature,data),
                                 a.action=='confirm',check_host=guard)


if __name__=='__main__':
    main()

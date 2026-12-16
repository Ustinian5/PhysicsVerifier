"""An exploratory, cross-fitted comparison. No target paper teaches its own decision."""
import argparse
import math
import re

import numpy as np

from scripts import form33_report as report
from rule_framework.verified_resume import read,sha,digest

study,policy,require,write=report.study,report.policy,report.require,report.write
ROOT=study.ROOT
FEATURES=('text','roles','challenge','conflict','text_valid','roles_valid','challenge_valid',
          'text_other','roles_other','challenge_other','has_correction','ref_quote','student_overlap',
          'assertion','explanation','repair','claim_to_error','reason_to_reason','repair_to_repair',
          'other_overlap','equation')
FOLDS=5
RIDGE=1.0


def folds(rows):
    from rule_framework.organization_bench99 import FamilyScreen
    public=[dict(id=r['id'],question=r['question'],context=r['context']) for r in rows]
    screen=FamilyScreen(public)
    require(len(public)==33 and all(not any(m['heldout_id']!=r['id'] for m in screen.matches(r))
                                    for r in public),'Check potential paper families before calibration')
    return {sid:i%FOLDS for i,sid in enumerate(sorted((r['id'] for r in rows),
            key=lambda x:digest([20261216,'calibration_fold',x])))}


def grams(s):
    text=''.join(re.findall(r'\w+|[+−=<>-]',s.lower().replace('−','-')))
    return {text[i:i+3] for i in range(len(text)-2)}


def affinity(left,right):
    return len(left&right)/math.sqrt(len(left)*len(right)) if left and right else 0.


def features(row,d,entry,judgments):
    # The original checker label, its group, and unrelated diagnosed claims are not inputs.
    whole=grams(' '.join(entry['segments']))
    excerpt=grams(d['quote'])
    parts=entry['segments']
    tags=entry['roles']
    section={k:grams(' '.join(parts[i-1] for i in tags.get(k,()))) for k in 'ABC'}
    views=[judgments[v] for v in policy.VIEWS]
    votes=[set(v['effective_decision']['root_ids']) for v in views]
    valid=[v['location_status'] in ('located','no_passage') for v in views]
    veto=judgments['challenge'].get('conflicts',[])
    pool={}
    for x in row['roots']:
        claim,reason,fix,quote=[grams(x[k]) for k in ('claim','reason','correct_relation','quote')]
        pool[x['root_id']]=(claim,reason,fix,quote,affinity(whole,claim|fix|reason))
    rows={}
    for rid,(claim,reason,fix,quote,mix) in pool.items():
        other=max([v[-1] for k,v in pool.items() if k!=rid]+[0.])
        features=[*(rid in t for t in votes),rid in veto,*valid,*(bool(t-{rid}) for t in votes),
                  bool(tags.get('C')),affinity(excerpt,quote),affinity(whole,quote),affinity(whole,claim),
                  affinity(whole,reason),affinity(whole,fix),affinity(section['A'],claim),
                  affinity(section['B'],reason),affinity(section['C'],fix),mix-other,'=' in d['message']]
        require(len(features)==len(FEATURES),'Unexpected features')
        rows[rid]=list(map(float,features))
    return rows


def decision(row,diagnosis,entry,judgments,coefficients):
    if not any(judgments[m]['location_status'] in ('located','no_passage') for m in policy.VIEWS):
        return policy.base.fallback('No valid 120B view')
    values=features(row,diagnosis,entry,judgments)
    b=coefficients['weights'][str(coefficients['fold'][row['id']])]
    require(len(b)==len(FEATURES)+1,'Wrong coefficient vector')
    positive={k for k,v in values.items() if b[0]+math.fsum(x*w for x,w in zip(v,b[1:]))>=0.}
    return policy.policy.project(row,positive,'Out-of-fold logistic decision at probability 0.5')


def apply(rows,panel,entries,readings,coefficients):
    return {k:decision(rows[j['i']-1],j['diagnosis'],entries[k],{m:readings[m][k] for m in policy.VIEWS},
                       coefficients) for k,j in panel['jobs'].items()}


def logistic(x,y):
    # Fixed ridge strength, unpenalized intercept and no validation-set threshold selection.
    x=np.asarray(x,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    require(0<y.sum()<len(y),'Need both classes')
    w=np.zeros(x.shape[1])
    penalty=RIDGE*np.eye(len(w))
    penalty[0,0]=0.
    for _ in range(50):
        p=1/(1+np.exp(-np.clip(x@w,-40,40)))
        h=x.T@((p*(1-p))[:,None]*x)+penalty
        step=np.linalg.solve(h,x.T@(p-y)+penalty@w)
        w-=step
        if np.max(np.abs(step))<1.e-9:
            require(np.isfinite(w).all(),'Bad fit')
            return w.tolist()
    raise ValueError('Calibration did not converge')


def fit(rows,panel,entries,readings,teacher,assignment):
    data=[]
    for k,j in sorted(panel['jobs'].items()):
        row=rows[j['i']-1]
        annotation=teacher[k]
        good=set(annotation['root_ids']) if annotation['disposition']=='same_root' else set()
        items=features(row,j['diagnosis'],entries[k],{m:readings[m][k] for m in policy.VIEWS})
        for rid,v in items.items():
            data.append((assignment[row['id']],[1.]+v,int(rid in good)))
    params={}
    for i in range(FOLDS):
        x,y=zip(*[(v,t) for block,v,t in data if block!=i])
        params[str(i)]=logistic(x,y)
    return dict(fold=assignment,weights=params)


def plan(parent):
    return dict(review=sha(parent/'review/freeze.json'),code=sha(__file__),source=sha(report.__file__),
                refs=sha(parent/'comparison.json'),folds=folds(read(parent/'review/labels.json')),
                features=list(FEATURES),split='5 paper folds; fit only other folds of existing judge1',
                ridge=RIDGE,threshold=.5,challenge='No native decisions used in training',exploratory=True)


def evaluate(parent,data,registered):
    rows,runs,_,_=data
    original=read(parent/'review/rulings.json')
    require(digest(original)==read(parent/'review/readout.json')['rulings'],'Changed judgments')
    ctrl=read(parent/'reference.json')
    require(digest(ctrl)==read(parent/'comparison.json')['reference'],'Changed references')
    roles=read(parent/'publish.json')['roles']
    entries={n:study.entries(pnl,roles,n=='native') for n,(pnl,_) in runs.items()}
    prior=runs['existing'][0]
    coef=fit(rows,prior,entries['existing'],original['existing'],ctrl['existing']['judge1'],registered['folds'])
    write(parent/'calibration/coefficients.json',coef)
    plan=read(parent/'review/freeze.json')
    weights=np.random.default_rng(plan['seed']).integers(len(rows),size=(plan['study']['bootstrap'],len(rows)))
    counts=np.array([np.bincount(w,minlength=len(rows)) for w in weights])
    summary={}
    for name,(panel,_) in runs.items():
        y=apply(rows,panel,entries[name],original[name],coef)
        views=dict(original[name],calibrated=y)
        _,result=report.compare(rows,panel,views,ctrl[name],plan,counts,ctrl['prior'] if name=='existing' else None)
        summary[name]=dict(predictions=digest(y),review=result['review'],
             totals=result['totals']['calibrated'],comparisons={
             j:v['methods']['calibrated'] for j,v in result['comparisons'].items()})
    write(parent/'calibration/summary.json',dict(study=registered,parameters=digest(coef),results=summary))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['prepare','score','confirm-score'])
    ap.add_argument('--attempt',type=int,default=6)
    a=ap.parse_args()
    if a.action=='prepare':
        write(ROOT/'calibration/freeze.json',plan(ROOT))
        return print(sha(ROOT/'calibration/freeze.json'))
    root,_,guard=study.src.prev.model.host()
    parent=root.parent/study.src.NAME
    out=parent/'calibration'
    registered=read(out/'freeze.json')
    require(registered==plan(parent),'Calibration design changed')
    data=study.verify(parent)
    sig=digest([registered,sha(parent/'review/readout.json')])
    study.src.prev.runner.detached(out,a.attempt,sig,lambda f:evaluate(parent,data,registered),
                                   a.action=='confirm-score',check_host=guard)


if __name__=='__main__':
    main()

"""Same-word comparisons and the effect of changing the checker's output prompt."""
import argparse

import numpy as np

from rule_framework.verified_resume import digest, read, sha
from scripts import form33_run as study, score_local_judge33 as stats, score_claims33 as old

src,policy,base,require,write=study.src,study.policy,study.base,study.require,study.write
ROOT=study.ROOT
PRIOR='a85e71a4fef5e6101df1909559d54c832a5065351884698660cb62c5de49d47e'


def prepare():
    study.prepare_blind(True)
    ctrl=read(src.prev.ROOT/'control.json')
    require(digest(ctrl)==old.CONTROL,'Different comparator')
    prior=read(src.prev.ROOT/'attribution/main.json')
    require(digest(prior)==PRIOR,'Different prior judgment')
    refs=dict(existing=ctrl['codex'],prior=prior,native=read(ROOT/'native_refs.json'))
    write(ROOT/'reference.json',refs)
    write(ROOT/'comparison.json',dict(reference=digest(refs),review=sha(ROOT/'review/freeze.json'),
                                      implementation=sha(__file__),analysis=sha(stats.__file__)))
    print(sha(ROOT/'comparison.json'))


def grade(rows,panel,v):
    # Limit the legacy scorer to the arms actually submitted. Restore state even on rejection.
    saved=base.ARMS
    try:
        base.ARMS=tuple(dict.fromkeys(g['arm'] for g in panel['groups']))
        return base.grade(rows,panel,v)
    finally:
        base.ARMS=saved


def compare(rows,panel,readings,refs,plan,weights,previous=None):
    judges={j:{k:base.lines.validate(rows[panel['jobs'][k]['i']-1],value)
               for k,value in decisions.items()} for j,decisions in refs.items()}
    key='prior' if previous is not None else 'text'
    ds=dict(readings,**judges)
    if previous is not None:
        ds['prior']=previous
    grades={m:grade(rows,panel,x) for m,x in ds.items()}
    spec=dict(plan['study'])
    if previous is None:
        spec['contrasts']=[['V','U']]
    technical={m:x['release']['groups_for_review'] for m,x in grades.items()}
    results=dict(grades=digest(grades),review=technical,diagnoses=len(panel['jobs']),
                 published=sum(len(g['keys']) for g in panel['groups']),
                 failures=[(g['i'],g['arm']) for g in panel['groups'] if g['failed']],
                 totals={k:v['totals'] for k,v in grades.items()},comparisons={})
    for j,peer in [('judge1','judge2'),('judge2','judge1')]:
        ref={k:dict(y,sid=panel['jobs'][k]['i']) for k,y in judges[j].items()}
        comp={}
        for name in [*readings,peer]+(['prior'] if previous is not None else []):
            aligned=stats.concordance(panel,ref,dict(base=ds[key],detailed=ds[name],peer=ds[peer]),weights)
            scores=aligned['scores']
            metric=scores['detailed']
            change=aligned['comparisons']
            effect=stats.rel_scores(spec,grades[name],grades[j],weights)
            gates=dict(improves=change['detailed-base']['ci'][0]>0,
                retains=metric['positive_agreement']>=scores['base']['positive_agreement']-spec['max_positive_drop'],
                noninferior=change['detailed-peer']['ci'][0]>-spec['noninferiority'],
                f1=effect['max_error']<=spec['max_f1_gap'],gain=effect['max_contrast_error']<=spec['max_gain_gap'],
                accepted=not technical[name] and (name not in ('both','veto') or
                                                 (not technical['roles'] and not technical['challenge'])))
            comp[name]=dict(scores=metric,relative=effect,vs_baseline=change['detailed-base'],
                            vs_peer=change['detailed-peer'],gates=gates,passes=all(gates.values()))
        format_cmp=stats.concordance(panel,ref,dict(base=ds['text'],detailed=ds['roles'],peer=ds[peer]),weights)
        results['comparisons'][j]=dict(methods=comp,role_gain=format_cmp['comparisons']['detailed-base'])
    return grades,results


def output_change(prior,later,weights):
    result={}
    for j in ['judge1','judge2']:
        data={}
        for a in 'UV':
            x,y=prior[j]['details'][a],later[j]['details'][a]
            require([row['id'] for row in x]==[row['id'] for row in y],'Different papers')
            nums=[]
            for cohort in [x,y]:
                hits=np.array([z['hits'] for z in cohort])
                den=np.array([z['gt']+z['published'] for z in cohort])
                nums.append((float(2*hits.sum()/den.sum()),2*(weights@hits)/(weights@den)))
            old_score,old_draw=nums[0]
            new_score,new_draw=nums[1]
            prior_hits={(i,c['root_id']) for i,z in enumerate(x) for c in z['matches']}
            new_hits={(i,c['root_id']) for i,z in enumerate(y) for c in z['matches']}
            data[a]=dict(before=old_score,after=new_score,change=new_score-old_score,ci=stats.interval(new_draw-old_draw),
                         lost=len(prior_hits-new_hits),added=len(new_hits-prior_hits),shared=len(prior_hits&new_hits))
            if a=='U':
                subtract=new_draw-old_draw
            else:
                data['V-U']=dict(change=data['V']['change']-data['U']['change'],
                                 ci=stats.interval(new_draw-old_draw-subtract))
        result[j]=data
    return result


def analysis(rows,panels,readings,control,plan):
    n=len(rows)
    draws=np.random.default_rng(plan['seed']).integers(n,size=(plan['study']['bootstrap'],n))
    weights=np.array([np.bincount(x,minlength=n) for x in draws])
    details={}
    results={}
    for k in ('existing','native'):
        ratings=readings[k]
        require(set(ratings)==set(policy.METHODS),'Lost methods')
        details[k],results[k]=compare(rows,panels[k],ratings,control[k],plan,weights,
                                      control['prior'] if k=='existing' else None)
    results['checker_change']=output_change(details['existing'],details['native'],weights)
    return details,results


def audit_protocol(initial,final):
    out={}
    for name,trial in [('instruction',initial),('template',final)]:
        groups=trial['panel']['groups']
        out[name]=dict(formed=trial['formed'],failed=sum(g['failed'] for g in groups),
                       published=sum(len(g['keys']) for g in groups),
                       empty=sum(not g['keys'] and not g['failed'] for g in groups),
                       failed_by_arm={a:sum(g['failed'] and g['arm']==a for g in groups) for a in 'UV'})
    out['roles_failed']=sum('location_status' in v for v in initial['roles'].values())
    return out


def execute(parent,data,proof):
    rows,runs,tasks,_=data
    folder=parent/'review'
    plan=read(folder/'freeze.json')
    control=read(parent/'reference.json')
    require(proof==dict(reference=digest(control),review=sha(folder/'freeze.json'),
                        implementation=sha(__file__),analysis=sha(stats.__file__)), 'Changed study')
    raw=read(folder/'answers.json')
    readings={k:policy.combine(rows,panel,links,raw) for k,(panel,links) in runs.items()}
    require(set(raw)=={t[4] for t in tasks} and readings==read(folder/'rulings.json') and
        read(folder/'readout.json')==dict(freeze=proof['review'],answers=digest(raw),rulings=digest(readings)),
        'Changed votes')
    panels={k:j for k,(j,_) in runs.items()}
    details,summary=analysis(rows,panels,readings,control,plan)
    summary['interface']=audit_protocol(read(parent/'publish.json'),read(parent/'template/publish.json'))
    write(parent/'score/details.json',details)
    write(parent/'score/summary.json',dict(summary,comparison=digest(proof),inputs=digest(panels)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','score','confirm-score'))
    p.add_argument('--attempt',type=int,default=4)
    a=p.parse_args()
    if a.action=='prepare':
        return prepare()
    path,_,check=src.prev.model.host()
    parent=path.parent/src.NAME
    folder=parent/'score'
    folder.mkdir(exist_ok=True)
    proof=read(parent/'comparison.json')
    data=study.verify(parent)
    sig=digest([proof,sha(parent/'review/readout.json')])
    src.prev.runner.detached(folder,a.attempt,sig,lambda f:execute(parent,data,proof),
                             a.action=='confirm-score',check_host=check)


if __name__=='__main__':
    main()

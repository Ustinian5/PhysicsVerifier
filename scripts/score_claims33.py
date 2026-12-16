"""Compare frozen verdicts. References are introduced only at the scoring stage."""
import argparse

import numpy as np

from rule_framework.verified_resume import read, digest, sha
from scripts import run_claims33 as study, judge33_fallback as backup, score_local_judge33 as stats

base, require = study.base, study.require


def reference():
    old = study.ROOT.parent/base.NAME
    second = study.ROOT.parent/'local_judge33_entailment_20261216'
    codex, local, first = map(read, (old/'codex.json',old/'values.json',second/'answers.json'))
    expected = read(second/'fallback/summary.json')
    require([digest(v) for v in (codex,local,first,expected)] == [
        '79453ffbe212870bbeca0f559dd41ed98d725c79d74102fa43682b0c8ede6d3a',
        '661e9245130d9bd1fb6fce66602e3efa6466b421b74e6bace6cf9912edbce12c',
        '738b53516df03851a36a4216d08aefe67d06520a04c5ffc7965397c14a74b0d9',
        '1618a69d4ff27ae5c5f75775ea4eaf6524d013feea55a19d4758a1e287867baa'], 'Different comparison artifacts')
    rows,panel,_ = study.verify(study.ROOT)
    prior,deferred = backup.combine(first,local['detailed'])
    require(deferred==expected['deferred'] and digest(base.grade(rows,panel,prior))==expected['grades'],
            'Baseline mismatch')
    return dict(codex=codex, fallback=prior)


def adjudicate(ballots):
    # Two valid but conflicting ballots cannot settle a missing third vote.
    # Keep the original producer output for exact audit and never count a tie as rejection.
    views = {k:v for k,v in ballots.items() if k!='vote'}
    vote = dict(ballots['vote'])
    ties = []
    for key in vote:
        entries = [v[key] for v in views.values()]
        good = [x for x in entries if x['location_status'] in ('located','no_passage')]
        if len(good)==2 and stats.targets(good[0])!=stats.targets(good[1]):
            vote[key] = base.fallback('No majority for at least one root after missing view')
            ties.append(key)
    return dict(views,vote=vote),sorted(ties)


def statistics(rows,panel,plan,ballots,reference):
    original_digest = digest(ballots)
    ballots, ties = adjudicate(ballots)
    spec=plan['study']
    answers={j:{k:base.lines.validate(rows[panel['jobs'][k]['i']-1],raw) for k,raw in ds.items()}
             for j,ds in reference['codex'].items()}
    answers.update(fallback=reference['fallback'],**ballots)
    grades={k:base.grade(rows,panel,v) for k,v in answers.items()}
    usable={k:q['release']['formal_metrics_released'] for k,q in grades.items()}
    n=len(rows)
    samples=np.random.default_rng(plan['seed']).integers(n,size=(spec['bootstrap'],n))
    weight=np.array([np.bincount(d,minlength=n) for d in samples])
    keys=sorted(panel['jobs'])
    refs={}
    for primary,peer in [('judge1','judge2'),('judge2','judge1')]:
        ref={k:dict(v,sid=panel['jobs'][k]['i']) for k,v in answers[primary].items()}
        refs[primary]={}
        for name in ballots:
            vs=stats.concordance(panel,ref,dict(base=answers['fallback'],detailed=ballots[name],
                                               peer=answers[peer]),weight)
            effect=stats.rel_scores(spec,grades[name],grades[primary],weight)
            scores=vs['scores']
            changes=vs['comparisons']
            positive=scores['detailed']['positive_agreement']-scores['base']['positive_agreement']
            gates=dict(better_than_baseline=changes['detailed-base']['ci'][0]>0,
                       preserves_positives=positive>=-spec['max_positive_drop'],
                       technical=usable[name] and (name!='vote' or all(usable[q] for q in ballots)),
                       noninferior=changes['detailed-peer']['ci'][0]>-spec['noninferiority'],
                       f1=effect['max_error']<=spec['max_f1_gap'],
                       contrasts=effect['max_contrast_error']<=spec['max_gain_gap'])
            refs[primary][name]=dict(scores=scores['detailed'],relative=effect,gates=gates,
                paired_vs_prior=changes['detailed-base'],paired_vs_peer=changes['detailed-peer'],
                positive_delta=positive,passes=all(gates.values()))
        refs[primary]['fallback']=dict(scores=scores['base'],relative=stats.rel_scores(
            spec,grades['fallback'],grades[primary],weight))
        refs[primary]['peer']=dict(scores=scores['peer'],relative=stats.rel_scores(
            spec,grades[peer],grades[primary],weight))
    common=[k for k in keys if stats.targets(answers['judge1'][k])==stats.targets(answers['judge2'][k])]
    unanimous=[k for k in keys if all(ds[k]['location_status'] in ('located','no_passage') for ds in ballots.values())
               and len({frozenset(stats.targets(ds[k])) for ds in ballots.values()})==1]
    robust={}
    for subset,sel in [('codex_agreement',common),('unanimous',unanimous),('split',sorted(set(keys)-set(unanimous)))]:
        if sel:
            ref={k:dict(answers['judge1'][k],sid=panel['jobs'][k]['i']) for k in sel}
            robust[subset]={name:stats.panel_counts(sel,q,ref) for name,q in ballots.items()}
    result=dict(primary=plan['primary'], baseline=plan['baseline'], human_gold=False,
                references=refs, sensitivity=robust, data=original_digest, control=digest(reference),
                ties=ties, individual_calls=3, unique_diagnoses=len(keys),
                fail={name:dict(groups=g['release']['groups_for_review'],
                                diagnostics=sum(d['location_status']=='content_failure'
                                                for d in answers[name].values())) for name,g in grades.items()},
                totals={name:g['totals'] for name,g in grades.items()}, grades=digest(grades))
    return grades,result


def evaluate(out,data):
    rows,panel,_=data
    control=read(out/'control.json')
    require(digest(control)==CONTROL,'Different comparator')
    current=read(out/'answers.json')
    require(set(current)==set(study.policy.VIEWS)|{'vote'} and
            read(out/'readout.json')==dict(freeze=sha(out/'freeze.json'),answers=digest(current)),
            'Changed verdicts')
    grades,summary=statistics(rows,panel,read(out/'freeze.json'),current,control)
    base.write(out/'score'/'details.json',grades)
    base.write(out/'score'/'summary.json',dict(summary,freeze=sha(out/'freeze.json'),
                                               score=sha(__file__),source=sha(stats.__file__)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','score','confirm-score'))
    p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args()
    if a.action=='prepare':
        ref=reference()
        require(digest(ref)==CONTROL,'Wrong controls')
        base.write(study.ROOT/'control.json',ref)
        return
    parent,_,check=study.model.host()
    out=parent.parent/study.NAME
    data=study.verify(out)
    folder=out/'score'
    folder.mkdir(exist_ok=True)
    signature=digest([sha(out/f) for f in ('freeze.json','control.json','readout.json')]+
                     [sha(__file__),sha(stats.__file__)])
    study.runner.detached(folder,a.attempt,signature,lambda f:evaluate(out,data),a.action=='confirm-score',
                          check_host=check)


CONTROL = '6b1e03f262dbea0ac4d3d6155e57ea9f1450350b0718571d7894256658bd8320'
if __name__=='__main__':
    main()

"""Full-publication micro F1 and paired cluster analysis of the locked local judge study."""
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import run_local_judge33 as runbook
from scripts.summarize_position33_judges import targets, outcome
from rule_framework.verified_resume import digest, read, sha
from rule_framework import step_match_lines as lines

require=runbook.require
# From the pre-judgment annotation layer, not the six-field projection sent to the judges.
UNCERTAIN_SCOPES = (2, 6, 7, 8, 9, 14, 15, 16, 25, 32, 33)


def interval(draws):
    return [float(v) for v in np.quantile(draws,[.025,.975])]


def panel_counts(keys, decisions, reference):
    classes=Counter(outcome(reference[k],decisions[k]) for k in keys)
    exact=classes['exact_positive']+classes['exact_negative']
    positive=sum(bool(targets(reference[k])) for k in keys)
    reject=len(keys)-positive
    return dict(total=len(keys),positive=positive,negative=reject,strict=exact,rate=exact/len(keys),
                positive_agreement=classes['exact_positive']/positive if positive else None,
                negative_agreement=classes['exact_negative']/reject if reject else None,
                positive_multiroot=sum(len(targets(reference[k]))>1 for k in keys),
                positive_roots=len({(reference[k]["sid"],rid) for k in keys for rid in targets(reference[k])}),
                reverse_extras=sum(reference[k]['effective_decision']['disposition']=='opposite_claim'
                                   and outcome(reference[k],decisions[k])=='extra_credit' for k in keys),
                outcomes=classes)


def concordance(panel,reference,alternatives,weight):
    keys=sorted(panel["jobs"])
    papers=np.array([panel['jobs'][k]['i']-1 for k in keys])
    n=weight.shape[1]
    size=weight@np.bincount(papers,minlength=n)
    scores={name:panel_counts(keys,d,reference) for name,d in alternatives.items()}
    good={name:np.array([int(outcome(reference[k],d[k]) in ('exact_positive','exact_negative'))
                          for k in keys]) for name,d in alternatives.items()}
    comparisons={}
    for a,b in (('detailed','base'),('detailed','peer'),('base','peer')):
        diff=good[a]-good[b]
        deltas=weight@np.bincount(papers,weights=diff,minlength=n)/size
        comparisons[a+'-'+b]=dict(delta=float(np.mean(diff)),improved=int((diff>0).sum()),
                                  worse=int((diff<0).sum()),ci=interval(deltas),
                                  by_paper=np.bincount(papers,weights=diff,minlength=n).astype(int).tolist())
    return dict(scores=scores,comparisons=comparisons)


def rel_scores(v,grade,ref,weight):
    estimates={}; samples={}; hits={}
    for name,g in [('candidate',grade),('reference',ref)]:
        estimates[name]={}; samples[name]={}; hits[name]={}
        for arm,ds in g['details'].items():
            num=np.array([2*d['hits'] for d in ds])
            den=np.array([d['gt']+d['published'] for d in ds])
            samples[name][arm]=(weight@num)/(weight@den)
            estimates[name][arm]=float(num.sum()/den.sum())
            hits[name][arm]={(i,m['root_id']) for i,d in enumerate(ds) for m in d["matches"]}
            require(estimates[name][arm]==g['totals'][arm]['all_published']['f1'] and
                    len(hits[name][arm])==num.sum()//2, "Hit accounting changed")
    c,r=estimates.values()
    cs,rs=samples.values()
    ch,rh=hits.values()
    arms={a:dict(f1=c[a],reference=r[a],diff=c[a]-r[a],ci=interval(cs[a]-rs[a]),
                 lost=len(rh[a]-ch[a]),added=len(ch[a]-rh[a])) for a in c}
    gains={a+'-'+b:dict(gain=c[a]-c[b],reference=r[a]-r[b],diff=(c[a]-c[b])-(r[a]-r[b]),
                         ci=interval((cs[a]-cs[b])-(rs[a]-rs[b]))) for a,b in v['contrasts']}
    return dict(arms=arms,contrasts=gains,max_error=max(abs(item['diff']) for item in arms.values()),
                max_contrast_error=max(abs(item['diff']) for item in gains.values()))


def analyze(rows,panel,ratings,plan):
    spec=plan['study']
    rng=np.random.default_rng(plan['seed'])
    draws=rng.integers(len(rows),size=(spec['bootstrap'],len(rows)))
    weight=np.array([np.bincount(d,minlength=len(rows)) for d in draws])
    all_grades={j:runbook.grade(rows,panel,d) for j,d in ratings.items()}
    reference_results={}
    for primary,peer in [('judge1','judge2'),('judge2','judge1')]:
        ref={k:dict(x,sid=panel['jobs'][k]['i']) for k,x in ratings[primary].items()}
        options={'base':ratings['base'],'detailed':ratings['detailed'],'peer':ratings[peer]}
        match=concordance(panel,ref,options,weight)
        rel={k:rel_scores(spec,all_grades[j],all_grades[primary],weight)
             for k,j in [('base','base'),('detailed','detailed'),('peer',peer)]}
        ok={k:g['release']['formal_metrics_released'] for k,g in all_grades.items()}
        positive=match["scores"]["detailed"]["positive_agreement"]-match["scores"]["base"]["positive_agreement"]
        gates=dict(improvement=match['comparisons']['detailed-base']['ci'][0]>0,
                   positive_drop_acceptable=positive>=-spec['max_positive_drop'],
                   acceptance=all(ok.values()),
                   noninferior=match['comparisons']['detailed-peer']['ci'][0]>-spec['noninferiority'],
                   f1=rel['detailed']['max_error']<=spec['max_f1_gap'],
                   contrasts=rel['detailed']['max_contrast_error']<=spec['max_gain_gap'])
        reference_results[primary]=dict(**match,relative=rel,release=ok,gates=gates,
            replace_supported=all(gates.values()),positive_delta=positive)
    return all_grades,reference_results


def shared_roots(base, detailed):
    """Exploratory two-call rule. An abstention on either side never earns agreement."""
    for d in (base, detailed):
        if d['location_status'] not in ('located', 'no_passage'):
            return d
    for d in (base, detailed):
        if d['effective_decision']['disposition'] == 'unclear':
            return d
    common = sorted(targets(base) & targets(detailed))
    decision = dict(disposition='same_root' if common else 'other_claim', root_ids=common,
                    source_quote=detailed['effective_decision']['source_quote'],
                    rationale='Credit only a root recognized by both local views.')
    return dict(location_status=detailed['location_status'], span=detailed['span'],
                effective_decision=decision)


def exploration(rows, panel, ratings, plan):
    """Secondary diagnostics, never used to choose labels, the primary arm or its thresholds."""
    keys = sorted(panel['jobs'])
    agreed = {k for k in keys if targets(ratings['judge1'][k]) == targets(ratings['judge2'][k])}
    excluded = list(UNCERTAIN_SCOPES)
    subsets = dict(full=keys, common_reference=[k for k in keys if k in agreed],
                   complete_scope=[k for k in keys if panel['jobs'][k]['i'] not in excluded])
    joint = {k: shared_roots(ratings['base'][k], ratings['detailed'][k]) for k in keys}
    methods = {k: ratings[k] for k in ('base','detailed')}
    methods['intersection'] = joint
    trial = dict(ratings, detailed=joint)
    grades, outcomes = analyze(rows, panel, trial, plan)
    tables = {}
    for name in ('judge1', 'judge2'):
        ref = {k:dict(x, sid=panel['jobs'][k]['i']) for k,x in ratings[name].items()}
        tables[name] = {sub:{m:panel_counts(ks,ds,ref) for m,ds in methods.items()}
                        for sub,ks in subsets.items() if ks}
    for result in outcomes.values():
        for field in ('scores', 'comparisons', 'relative', 'release'):
            result[field] = {k.replace('detailed', 'intersection'):v for k,v in result[field].items()}
        del result['replace_supported']
    return dict(scope_exclusions=excluded, subsets=tables,
                intersection=dict(totals=grades['detailed']['totals'], outcomes=outcomes))


def run(out):
    rows,panel,cards=runbook.verify(out)
    m=read(out/'freeze.json')
    r=read(out/'readout.json')
    vals=read(out/'values.json')
    require(r['freeze']==sha(out/'freeze.json') and r['values']==digest(vals),"Changed 120B records")
    codex=read(out/'codex.json')
    require(set(codex)=={'judge1','judge2'} and set(vals)==set(runbook.METHODS),"Unexpected conditions")
    strong={j:{k:lines.validate(rows[panel['jobs'][k]['i']-1],raw) for k,raw in ds.items()} for j,ds in codex.items()}
    ratings={**vals,**strong}
    grades,results=analyze(rows,panel,ratings,m)
    require(r["graded"]==digest({k:grades[k] for k in vals}),"Local score mismatch")
    summary=dict(freeze=r['freeze'],outcomes=results,results_sha256=digest(grades),local=digest(vals),
                 references=digest(codex),score_code=sha(__file__),human_gold=False,
                 exploratory=exploration(rows,panel,ratings,m),
                 totals={k:g['totals'] for k,g in grades.items()},
                 failed_groups={k:g['release']['groups_for_review'] for k,g in grades.items()})
    runbook.write(out/'comparison'/'details.json',grades)
    runbook.write(out/'comparison'/'summary.json',summary)
    return summary

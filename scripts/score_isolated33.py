"""Checked replay of 297 one-packet ratings against each sealed bundled reader."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from rule_framework.verified_resume import digest, read, sha
from scripts import isolated33 as trial

base, score, require, write = trial.base, trial.score, trial.require, trial.write
ROOT = trial.ROOT


def first_reply(row, text):
    # Never fix a bad ID, infer a missing line number or fill in missing fields.
    try:
        verdict = json.loads(text)
        if not isinstance(verdict,dict):
            raise ValueError('Expected a single JSON object')
        return base.lines.validate(row,verdict)
    except (TypeError,ValueError,KeyError,AttributeError) as error:
        return base.fallback(str(error))


def collect(rows,panel,plan):
    schedule = plan['schedule']
    require({f.stem for f in (ROOT/'out').glob('*.json')} == set(schedule),'Await all first responses')
    replies, receipts = {}, {}
    for code,item in schedule.items():
        reads = [json.loads(s) for s in (ROOT/'opened'/(code+'.jsonl')).read_text().splitlines()]
        verdict = read(ROOT/'out'/(code+'.json'))
        require(reads and verdict['task']=='i'+code and verdict['packet']==item['packet'] and
                all(h==item['packet'] and when<verdict['submitted'] for when,h in reads), 'Wrong ticket')
        key=item['key']
        row=rows[panel['jobs'][key]['i']-1]
        replies[key]=first_reply(row,verdict['reply'])
        receipts[code]=dict(packet=item['packet'],readings=reads,response=digest(verdict))
    return replies,receipts


def complete_delivery(rows, panel, plan, original, coverage, extra):
    answers = dict(original)
    require(extra.keys() == coverage['parts'].keys() == coverage['audit']['gaps'].keys(),
            'Different incomplete display list')
    for code, new in extra.items():
        entry = plan['schedule'][code]
        key = entry['key']
        stamps = new['readings']
        require(new['task'] == 'd'+code and new['packet'] == entry['packet'] and
                [s for t,s in stamps] == coverage['parts'][code] and
                stamps[0][0] < stamps[1][0] < new['submitted'], 'Incomplete second delivery')
        answers[key] = first_reply(rows[panel['jobs'][key]['i']-1], new['reply'])
    return answers


def reference_metrics(rows, panel, plan, grades, ratings, weights, name, peer):
    ref = {k:dict(x,sid=panel['jobs'][k]['i']) for k,x in ratings[name].items()}
    aliases={'base':'base', 'detailed':'isolated', 'peer':peer}
    matching=score.concordance(panel,ref,{alias:ratings[v] for alias,v in aliases.items()},weights)
    by_arm={v:score.rel_scores(plan['study'],grades[v],grades[name],weights) for v in aliases.values()}
    by_method={v:matching['scores'][k] for k,v in aliases.items()}
    vs_peer = matching['comparisons']['detailed-peer']
    vs_base = matching['comparisons']['detailed-base']
    rel = by_arm['isolated']
    limits = plan['study']
    accepted=all(grades[v]['release']['formal_metrics_released'] for v in (name,peer,'isolated'))
    gates = dict(acceptance=accepted,noninferiority=vs_peer['ci'][0]>-limits['noninferiority'],
                 f1=rel['max_error']<=limits['max_f1_gap'],gain=rel['max_contrast_error']<=limits['max_gain_gap'])
    return dict(peer=peer,scores=by_method,relative=by_arm,vs_peer=vs_peer,
                vs_120b=vs_base,gates=gates,passes=all(gates.values()))


def verify_intervals(panel, plan, grades, ratings, results):
    # Check every interval using direct summation over sampled paper indices,
    # independent of the original NumPy matrix product.
    draws = np.random.default_rng(plan['seed']).integers(33, size=(plan['study']['bootstrap'], 33))
    papers = [entry['i']-1 for entry in panel['jobs'].values()]
    denominators = np.bincount(papers, minlength=33)[draws].sum(axis=1)
    boot = {}
    for method, grade in grades.items():
        boot[method] = {}
        for arm, items in grade['details'].items():
            hits = np.array([row['hits'] for row in items])
            size = np.array([row['published']+row['gt'] for row in items])
            require(2*hits.sum()/size.sum() == grade['totals'][arm]['all_published']['f1'], 'Bad F1')
            boot[method][arm] = 2*hits[draws].sum(axis=1) / size[draws].sum(axis=1)
    for name, stats in results.items():
        ref = ratings[name]
        for method, rel in stats['relative'].items():
            for arm, entry in rel['arms'].items():
                require(score.interval(boot[method][arm]-boot[name][arm]) == entry['ci'], 'Arm interval error')
            for upper, lower in plan['study']['contrasts']:
                delta = {m: boot[m][upper]-boot[m][lower] for m in (name,method)}
                require(score.interval(delta[method]-delta[name]) ==
                        rel['contrasts'][upper+'-'+lower]['ci'], 'Gain interval error')
        for field, other in [('vs_peer',stats['peer']), ('vs_120b','base')]:
            diff = np.zeros(33,dtype=int)
            for k,j in panel['jobs'].items():
                def exact(m):
                    return int(score.outcome(ref[k],ratings[m][k]).startswith('exact_'))
                diff[j['i']-1] += exact('isolated')-exact(other)
            require(score.interval(diff[draws].sum(axis=1)/denominators)==stats[field]['ci'],
                    'Agreement interval error')


def evaluate(rows,panel,plan,isolated):
    codex=read(trial.SOURCE/'codex.json')
    readers={j:{k:base.lines.validate(rows[panel['jobs'][k]['i']-1],v) for k,v in ds.items()}
             for j,ds in codex.items()}
    old=read(trial.SOURCE/'values.json')['base']
    ratings=dict(readers,base=old,isolated=isolated)
    grades={k:base.grade(rows,panel,d) for k,d in ratings.items()}
    require(grades['base']==read(trial.SOURCE/'graded.json')['base'],'Baseline grade changed')
    draws=np.random.default_rng(plan['seed']).integers(33,size=(plan['study']['bootstrap'],33))
    weights=np.array([np.bincount(d,minlength=33) for d in draws])
    tests={r:reference_metrics(rows,panel,plan,grades,ratings,weights,r,p) for r,p in
           [('judge1','judge2'),('judge2','judge1')]}
    require(tests['judge1']['scores']['base']['strict']==176 and
            tests['judge1']['scores']['judge2']['strict']==290, 'Reference totals changed')
    verify_intervals(panel,plan,grades,ratings,tests)
    return grades,dict(comparisons=tests,totals={k:v['totals'] for k,v in grades.items()},
                       release={k:v['release'] for k,v in grades.items()},human_gold=False,
                       papers=33,errors=127,publications=327,submissions=264,diagnoses=297,
                       ratings=digest(ratings),grades=digest(grades),study=plan['study'],seed=plan['seed'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['score','replay'])
    args=parser.parse_args()
    rows,panel,plan=trial.study()
    from scripts import isolated33_delivery as delivery
    folder = delivery.DEST
    coverage = read(folder/'coverage.json')
    require(sha(folder/'coverage.json') == 'd25bbf9d6220d72b7849163a1426da93bf2e2c1328ede9f4fc90d29df6535c20'
            and delivery.coverage() == coverage, 'Audit changed')
    extra = {key:read(folder/(key+'.json')) for key in coverage['parts']}
    for key, answer in extra.items():
        lines = (folder/(key+'.jsonl')).read_text().splitlines()
        require([json.loads(line) for line in lines] == answer['readings'], 'Second delivery log changed')
    replies,receipts=collect(rows,panel,plan)
    delivered = complete_delivery(rows, panel, plan, replies, coverage, extra)
    grades,summary=evaluate(rows,panel,plan,replies)
    verified,complete=evaluate(rows,panel,plan,delivered)
    complete.update(audit=sha(folder/'coverage.json'), redeliveries=digest(extra), first=digest(replies),
                    scoring=sha(__file__), freeze=sha(ROOT/'freeze.json'))
    summary.update(freeze=sha(ROOT/'freeze.json'),receipts=digest(receipts),scoring=sha(__file__),
                   submission_reads=dict(Counter(str(len(v['readings'])) for v in receipts.values())))
    for stem,data in [('receipts',receipts),('ratings',replies),('graded',grades),('summary',summary),
                      ('complete_ratings',delivered),('complete_graded',verified),('complete',complete)]:
        path=ROOT/(stem+'.json')
        if args.action=='score':
            write(path,data)
        require(read(path)==data,'Replay mismatch in '+stem)
    print(sha(ROOT/'summary.json'),sha(ROOT/'complete.json'))


if __name__=='__main__':
    main()

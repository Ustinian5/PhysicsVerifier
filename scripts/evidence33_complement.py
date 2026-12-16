"""Conditional exploration only: let two independent reading modes agree before changing prior attribution."""
import argparse
from pathlib import Path

from rule_framework.verified_resume import digest, sha, read
from scripts import run_evidence33_ids as trial, run_evidence33 as base, evidence33_policy as policy

ROOT = trial.ROOT/'complement'
require,write = base.require,base.write
TRIAL='e19e78718a1415e71121dc5b522cff83cd8f470ef5c92365e4ae00f23665b559'
VIEWS=('open_near','locked_near')


def policy_record(out):
    require(sha(out.parent/'freeze.json')==TRIAL,'Different format trial')
    return dict(version='complement_1', implementation=sha(__file__), source=TRIAL,
                prior=base.old.HISTORY, views=list(VIEWS), label_access='score only',
                added_calls=0, exploratory=True, condition='format trial misses at least one primary gate',
                decision='same-issue conflict rejects, otherwise two votes of prior and both near modes',
                failure='any required unusable reading invalidates the entire diagnosis',
                study=base.run.read_plan_rules(), seed=base.run.base.SEED)


def combine(earlier, a, b):
    if 'failure' in (a['decision'],b['decision']):
        return 'failure'
    if 'unclear' in (a['decision'],b['decision']):
        return 'unclear'
    require(a['veto']==b['veto'], 'Mismatched veto')
    if a['veto']=='conflict':
        return 'reject'
    return 'credit' if sum((earlier, a['decision']=='credit', b['decision']=='credit')) >= 2 else 'reject'


def evaluate(out, data, save=False):
    spec=policy_record(out)
    require(spec==read(out/'freeze.json'), 'Exploration protocol changed')
    parent=out.parent
    report=read(parent/'summary.json')
    require(report['freeze']==TRIAL and not report['comparisons']['judge1']['passes'], 'Condition unmet')
    rows,panel,first,proposed=data[:4]
    trace=read(parent/'trace.json')
    require(report['trace']==digest(trace), 'Changed first-response decisions')
    control,prior=base.controls(parent)
    decisions=dict(first)
    states={}
    for k,targets in trace.items():
        require(sorted(targets)==proposed[k], 'Unexpected candidates')
        row=rows[panel['jobs'][k]['i']-1]
        old=base.score.stats.targets(prior[k])
        items={r:combine(r in old,*(v[a] for a in VIEWS)) for r,v in targets.items()}
        decisions[k]=policy.outcome(row, items)
        states[k]=items
    require(set(states)=={k for k,rs in proposed.items() if rs}, 'Missing judgments')
    result=base.score.score(rows,panel,spec['study'],control,prior,proposed,{'complement':decisions},'complement')
    result.update(parent=sha(parent/'summary.json'), calls=0, exploratory=True, freeze=sha(out/'freeze.json'))
    for name,value in [('ratings',decisions),('trace',states),('summary',result)]:
        if save:
            write(out/(name+'.json'),value)
        require(read(out/(name+'.json'))==value,'Replay mismatch')
    return sha(out/'summary.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','confirm','replay'])
    p.add_argument('--attempt',type=int,default=1)
    args=p.parse_args()
    if args.action=='prepare':
        write(ROOT/'freeze.json',policy_record(ROOT))
        print(sha(ROOT/'freeze.json'))
        return
    if args.action=='replay':
        print(evaluate(ROOT,trial.study(trial.ROOT)))
        return
    location,_,check=base.run.model.host()
    out=location.parent/trial.ROOT.name/ROOT.name
    data=trial.study(out.parent)
    require(read(out/'freeze.json')==policy_record(out), 'Changed freeze')
    sig=sha(out/'freeze.json')
    def job(folder):
        trial.replay(out.parent,data)
        result=evaluate(out,data,True)
        write(folder/'replay.json',dict(summary=result,freeze=sig))
    base.run.runner.detached(out,args.attempt,sig,job,args.action=='confirm',check_host=check)


if __name__=='__main__':
    main()

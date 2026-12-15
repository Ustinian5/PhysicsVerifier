"""Secondary analysis only. Preserve the first-round errors and defer those items to detailed."""
import argparse

from rule_framework.verified_resume import read, digest, sha
from scripts import run_judge33_entailment as extra, score_local_judge33 as scoring


def combine(first, secondary):
    missing = {k for k, d in first.items() if d['location_status']=='content_failure'}
    return {k:secondary[k] if k in missing else d for k,d in first.items()},sorted(missing)


def paired(rows, panel, plan, refs, detailed, first):
    combined, deferred = combine(first,detailed)
    grades, results = scoring.analyze(rows, panel, dict(refs, base=detailed, detailed=combined), plan)
    comparisons = {}
    for name, result in results.items():
        comparisons[name] = dict(agreement=result['scores']['detailed'],
                                 paired_vs_detailed=result['comparisons']['detailed-base'],
                                 paired_vs_peer=result['comparisons']['detailed-peer'],
                                 relative=result['relative']['detailed'])
    return dict(provisional=True, calls=len(first)+len(deferred), deferred=deferred,
                grades=digest(grades['detailed']), comparisons=comparisons,
                totals=grades['detailed']['totals'])


def summarize(out, data):
    rows,panel,_=data
    parent = read(out/'parent_summary.json')
    original = read(out/'comparison/summary.json')
    codex = read(out/'codex.json')
    local = read(out/'values.json')
    first = read(out/'answers.json')
    extra.require(parent['references']==original['reference']==digest(codex)
                  and digest(local)==parent['local'] and original['answers']==digest(first)
                  and parent['score_code']==sha(scoring.__file__),'Different evidence')
    ratings={j:{k:extra.base.lines.validate(rows[panel['jobs'][k]['i']-1],d) for k,d in ds.items()}
             for j,ds in codex.items()}
    result=paired(rows,panel,read(out/'parent.json'),ratings,local['detailed'],first)
    extra.write(out/'fallback/summary.json',result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('score','confirm-score'))
    a=p.parse_args()
    parent,_,check=extra.model.host()
    out=parent.parent/extra.NAME
    folder=out/'fallback'
    folder.mkdir(exist_ok=True)
    data=extra.verify(out)
    signature=digest([sha(out/f) for f in ('freeze.json','parent_summary.json','comparison/summary.json',
                                           'values.json','answers.json','codex.json')]+[sha(__file__)])
    extra.model.runner.detached(folder,1,signature,lambda f:summarize(out,data),a.action=='confirm-score',
                                check_host=check)


if __name__=='__main__':
    main()

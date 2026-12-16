"""Stricter approval, proposed after the main panel and before seeing any probe decisions."""
import argparse

import numpy as np

from scripts import probe_claims33 as probes, score_claims33 as scoring, run_claims33 as run

base, policy, stats = run.base, run.policy, scoring.stats
read, sha, digest, require = run.read, run.sha, run.digest, run.require
MAIN = 'ff6f394caaed480ed8dab032036ebdbe74cf3fcaf298fcfa1778c9d0053350e4'
STRESS = 'a2da77ddc3deac42d58b3b3a302fa003301e06b95111d9cb43ccaf278ce4a23f'


def consensus(rows, panel, ballots):
    result = {}
    for key, job in panel['jobs'].items():
        choices = [ballots[m][key] for m in policy.VIEWS]
        if any(d['location_status'] not in ('located', 'no_passage') for d in choices):
            result[key] = base.fallback('Missing at least one of three judgments')
        else:
            shared = set.intersection(*(stats.targets(d) for d in choices))
            result[key] = policy.project(rows[job['i']-1], shared, 'All three readings confirmed each cause.')
    return result


def compare(rows, panel, ballots, control, plan, design=None):
    ds = consensus(rows, panel, ballots)
    papers = sorted({v['i'] for v in panel['jobs'].values()})
    n = len(papers)
    spec = plan['study']
    study = design is None
    if study:
        require(n == len(rows), 'Lost empty papers')
    compact = dict(jobs={k:dict(i=papers.index(v['i'])+1) for k,v in panel['jobs'].items()})
    sample = np.random.default_rng(plan['seed']).integers(n, size=(spec['bootstrap'],n))
    weights = np.array([np.bincount(x,minlength=n) for x in sample])
    refs = {j:{k:dict(base.lines.validate(rows[panel['jobs'][k]['i']-1],v),sid=panel['jobs'][k]['i'])
               for k,v in d.items()} for j,d in control['codex'].items()}
    output = dict(consensus=digest(ds), ballots=digest(ballots), by_reference={})
    if study:
        grade = base.grade(rows, panel, ds)
        output.update(totals=grade['totals'],grades=digest(grade),release=grade['release']['groups_for_review'])
    for j, other in [('judge1','judge2'), ('judge2','judge1')]:
        ref = refs[j]
        vs = stats.concordance(compact,ref,dict(detailed=ds,peer=refs[other],base=control['fallback']),weights)
        changes = vs['comparisons']
        info = dict(scores=vs['scores']['detailed'],vs_peer=changes['detailed-peer'],vs_prior=changes['detailed-base'])
        info['no_correct_view'] = sum(not any(stats.outcome(y,ballots[m][k]).startswith('exact')
                                              for m in policy.VIEWS) for k,y in ref.items())
        info['unanimous_false_positives'] = sum(not stats.targets(y)
            and all(stats.targets(ballots[m][k]) for m in policy.VIEWS)
            and bool(stats.targets(ds[k])) for k,y in ref.items())
        if study:
            info['relative'] = stats.rel_scores(spec,grade,base.grade(rows,panel,ref),weights)
        else:
            info['by_design'] = {}
            for g in ('positive','reverse','nearby','symptom'):
                ks = [k for k,v in design.items() if ('positive' if v['planned_support'] else v['mode']) == g]
                info['by_design'][g] = stats.panel_counts(ks,ds,ref)
        output['by_reference'][j] = info
    return output


def score(parent, stress):
    data = probes.verify(parent) if stress else run.verify(parent)
    p = parent/'probes' if stress else parent
    plan, ballots = read(p/'freeze.json'), read(p/'answers.json')
    require(read(p/'readout.json') == dict(freeze=sha(p/'freeze.json'),answers=digest(ballots)),'Readout drift')
    design = None
    if stress:
        design = read(p/'design.json')
        ref = read(p/'references.json')
        require(digest(design)==plan['design'] and digest(ref)==plan['references'],'Probe drift')
        ctrl = dict(codex=ref,fallback=scoring.adjudicate(ballots)[0]['vote'])
    else:
        ctrl = read(p/'control.json')
        require(digest(ctrl)==scoring.CONTROL,'Control drift')
    result = compare(data[0], data[1], ballots, ctrl, plan, design)
    base.write(p/'consensus/summary.json',result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['score','confirm-score'])
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--stress',action='store_true')
    args = parser.parse_args()
    root,_,check = run.model.host()
    parent = root.parent/run.NAME
    require(sha(parent/'freeze.json')==MAIN and sha(parent/'probes/freeze.json')==STRESS,'Different input')
    p = parent/'probes' if args.stress else parent
    folder = p/'consensus'
    folder.mkdir(exist_ok=True)
    signature = digest([sha(x) for x in (p/'freeze.json', p/'readout.json', __file__,
                                         scoring.__file__,stats.__file__)])
    run.runner.detached(folder,args.attempt,signature,lambda _:score(parent,args.stress),
                        args.action=='confirm-score',check_host=check)


if __name__=='__main__':
    main()

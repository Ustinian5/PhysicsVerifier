"""Conditional exploration: do signed readings add information to out-of-paper prediction?"""
import argparse
import math

import numpy as np

from rule_framework.verified_resume import digest, read, sha
from scripts import calibrate_form33 as calibration, run_evidence33_paths as paths

base, run, policy, require, write = paths.base, paths.run, paths.policy, paths.require, paths.write
stats = base.score.stats
ROOT = paths.ROOT/'calibration'
SOURCE = '3d98534d9c852d8c13113e00406f305cf3996ed0867417fcd3d7f83847666485'
SPLIT = '5b1898e5bd5c676e5521153203b8d06bdb7633d9041434b16ba76b97e3265a79'
COMMON = ['blind','direction','test','prior','proposed_other','prior_other',
          'excerpt_source','message_claim','message_relation','message_reason','margin']
ADDED = ['open_covered','locked_covered','same_route','veto_conflict']
VIEWS = ('calibrated_history','calibrated_paths')


def plan(out, rows):
    folds = calibration.folds(rows)
    require(sha(out.parent/'freeze.json') == SOURCE and digest(folds) == SPLIT,
            'Changed panel or fold assignment')
    return dict(name='evidence33_crossfit', source=SOURCE, folds=folds,
                implementation=sha(__file__), functions=sha(calibration.__file__),
                objective='conditional on whole path method failing at least one primary gate',
                train='other four folds, primary Codex, only usable proposed pairs',
                holdout='all submissions of held-out papers, no exclusions',
                fail='both methods mark any unusable required path as unusable on the whole diagnosis',
                model='ridge logistic, no intercept penalty', ridge=calibration.RIDGE, threshold=.5,
                proposals_only=True, primary=VIEWS[1], control=VIEWS[0], common=COMMON, added=ADDED,
                calls=0, exploratory=True, study=run.read_plan_rules(), seed=run.base.SEED)


def signals(row, d, items, ballots, prior):
    """All information is from the frozen rubric, the submission and local calls."""
    text, quote = (calibration.grams(d[k]) for k in ('message','quote'))
    affinity = calibration.affinity
    chosen = stats.targets(prior)
    vote = [stats.targets(ballots[v]) for v in run.policy.VIEWS]
    require(list(run.policy.VIEWS) == COMMON[:3], 'Changed first-pass readers')
    rubric = {entry['root_id']: {k:calibration.grams(entry[k]) for k in
              ('claim','correct_relation','reason','quote')} for entry in row['roots']}
    similarity = {r:affinity(text,v['claim']|v['correct_relation']|v['reason']) for r,v in rubric.items()}
    features = {}
    for r, readings in items.items():
        raw, locked = (readings[v] for v in paths.VIEWS)
        require(raw['veto'] == locked['veto'], 'Two different vetoes')
        g = rubric[r]
        common = [*(r in s for s in vote), r in chosen, len(items)>1, bool(chosen-{r}),
                  affinity(quote,g['quote']), affinity(text,g['claim']), affinity(text,g['correct_relation']),
                  affinity(text,g['reason']), similarity[r]-max([z for k,z in similarity.items() if k!=r]+[0.])]
        extra = [raw['coverage']=='present', locked['coverage']=='present',
                 'route' in raw and raw['route']==locked.get('route'), raw['veto']=='conflict']
        require(len(common)==len(COMMON) and len(extra)==len(ADDED),'Unexpected feature width')
        features[r] = [1.]+list(map(float, common+extra))
    return features


def fit(train, fold, width):
    selected = [(x[:width], y) for block, x, y in train if block != fold]
    x, y = zip(*selected)
    # Independently check the first-order condition, including the intercept.
    w = np.asarray(calibration.logistic(x,y))
    p = 1/(1+np.exp(-np.einsum('ij,j->i',x,w)))
    resid = np.einsum('ij,i->j',x,p-np.asarray(y)) + np.r_[0.,w[1:]]*calibration.RIDGE
    require(np.isfinite(w).all() and np.max(np.abs(resid))<1.e-7, 'Unverified fit')
    return w.tolist()


def evaluate(out, setup, save=False):
    folder = out.parent
    rows, panel, first, proposed = setup[0][:4]
    spec = plan(out,rows)
    require(read(out/'freeze.json') == spec,'Changed design')
    source = paths.summarize(folder,setup,read(folder/'values.json'))
    require(not read(folder/'summary.json')['comparisons']['judge1']['passes'],'Condition unmet')
    control, prior = base.controls(folder)
    trace = read(folder/'trace.json')
    # The historical study revalidates these exact upstream ballots in setup.
    ballots = read(folder.parent/run.NAME/'answers.json')
    cases, train, failures = {}, [], {}
    for k, items in sorted(trace.items()):
        job = panel['jobs'][k]
        row = rows[job['i']-1]
        states = {v['decision'] for t in items.values() for v in t.values()}
        if states & {'failure','unclear'}:
            failures[k] = policy.outcome(row,{'x':'failure' if 'failure' in states else 'unclear'})
            continue
        block = spec['folds'][row['id']]
        x = signals(row,job['diagnosis'],items,{v: d[k] for v,d in ballots.items()},prior[k])
        cases[k] = (block,x)
        teacher = control['codex']['judge1'][k]
        truth = set(teacher['root_ids']) if teacher['disposition']=='same_root' else set()
        train.extend((block,values,int(r in truth)) for r,values in x.items())
    require(set(cases).isdisjoint(failures) and set(cases)|set(failures)==set(trace), 'Lost rows')
    params, results = {}, {}
    for v, width in zip(VIEWS,(1+len(COMMON),1+len(COMMON)+len(ADDED))):
        fits = {str(f):fit(train,f,width) for f in range(calibration.FOLDS)}
        if save:
            write(out/(v+'.json'),fits)
        saved = read(out/(v+'.json'))
        require(saved.keys()==fits.keys() and all(np.allclose(saved[b],fits[b],atol=1.e-8,rtol=0)
                for b in fits),'Fit diverged')
        params[v] = saved
        d = dict(first,**failures)
        for k,(block,features) in cases.items():
            row = rows[panel['jobs'][k]['i']-1]
            def predict(weights):
                return {r:'credit' if math.fsum(w*z for w,z in zip(weights,x[:width],strict=True))>=0
                        else 'reject' for r,x in features.items()}
            labels = predict(saved[str(block)])
            require(predict(fits[str(block)]) == labels,'Refitted predictions differ')
            d[k] = policy.outcome(row,labels)
        results[v] = d
    report = base.score.score(rows,panel,spec['study'],control,prior,proposed,results,VIEWS[1])
    report.update(freeze=sha(out/'freeze.json'), parent=source, parameters=digest(params),
                  usable_pairs=len(train), exploratory=True, calls=0)
    for ref, item in report['comparisons'].items():
        target = {k:base.score.base.lines.validate(rows[panel['jobs'][k]['i']-1], v)
                  for k,v in control['codex'][ref].items()}
        delta, count = np.zeros(33,dtype=int), np.zeros(33,dtype=int)
        for k,j in panel['jobs'].items():
            earlier, newer = [stats.outcome(target[k],results[v][k]).startswith('exact_') for v in VIEWS]
            count[j['i']-1] += 1
            delta[j['i']-1] += int(newer)-int(earlier)
        draws = np.random.default_rng(spec['seed']).integers(33,size=(spec['study']['bootstrap'],33))
        item['added_signal'] = dict(delta=float(delta.sum()/count.sum()),
              conditional_ci=stats.interval(delta[draws].sum(axis=1)/count[draws].sum(axis=1)))
    for stem, value in [('ratings',results),('summary',report)]:
        if save:
            write(out/(stem+'.json'),value)
        require(value == read(out/(stem+'.json')),'Scoring changed')
    return sha(out/'summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','confirm','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    args = parser.parse_args()
    if args.action == 'prepare':
        write(ROOT/'freeze.json',plan(ROOT,paths.study(ROOT.parent)[0][0]))
        print(sha(ROOT/'freeze.json'))
        return
    if args.action == 'replay':
        print(evaluate(ROOT,paths.study(ROOT.parent)))
        return
    location,_,check = run.model.host()
    out = location.parent/paths.ROOT.name/ROOT.name
    setup = paths.study(out.parent)
    require(read(out/'freeze.json')==plan(out,setup[0][0]), 'Changed calibration')
    sig = sha(out/'freeze.json')
    def job(folder):
        write(folder/'replay.json',dict(summary=evaluate(out,setup,True), freeze=sig))
    run.runner.detached(out,args.attempt,sig,job,args.action=='confirm',check_host=check)


if __name__=='__main__':
    main()

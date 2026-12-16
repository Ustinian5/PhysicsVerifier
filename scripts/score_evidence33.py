"""Paired differences on all publications, preserving the original two referents."""
from collections import Counter
import numpy as np

from rule_framework.verified_resume import digest
from scripts import score_context33 as old

stats, base, require = old.stats, old.base, old.require


def outcome_changes(reference, before, after, proposed):
    output = Counter()
    for k, roots in proposed.items():
        if not roots:
            continue
        wanted = stats.targets(reference[k])
        for r in roots:
            def status(d):
                if stats.outcome(reference[k], d[k]) == 'unusable':
                    return 'unusable'
                hit = r in stats.targets(d[k])
                if r in wanted:
                    return 'correct' if hit else 'miss'
                return 'extra' if hit else 'rejected'
            output[status(before)+'_to_'+status(after)] += 1
    return dict(output)


def score(rows, panel, spec, control, prior, proposed, results, primary, *, contrasts=None):
    require(len(panel['jobs']) == 297 and len(panel['groups']) == 264 and len(rows) == 33
            and sum(len(x['roots']) for x in rows) == 127 and sum(map(len,proposed.values())) == 288,
            'Wrong paired sample')
    grades, tests, judges = {}, {}, (spec['primary'],spec['replication'])
    require(primary in results and not set(results).intersection(('prior',*judges)), 'Wrong arms')
    decisions = dict(prior=prior, **results)
    for judge in judges:
        decisions[judge] = {k: base.lines.validate(rows[panel['jobs'][k]['i']-1], raw)
                            for k,raw in control['codex'][judge].items()}
    for name, d in decisions.items():
        grades[name] = base.grade(rows,panel,d)
    passed = {k: g['release']['formal_metrics_released'] for k,g in grades.items()}
    rng = np.random.default_rng(base.SEED)
    draws = rng.integers(len(rows), size=(spec['bootstrap'], len(rows)))
    weights = np.array([np.bincount(i, minlength=len(rows)) for i in draws])
    keys = sorted(panel['jobs'])
    groups = np.array([panel['jobs'][k]['i']-1 for k in keys])
    for ref, peer in (judges, judges[::-1]):
        reference = {k:dict(v, sid=panel['jobs'][k]['i']) for k,v in decisions[ref].items()}
        correct, methods = {}, {}
        for name, ds in decisions.items():
            if name == ref:
                continue
            correct[name] = np.array([int(stats.outcome(reference[k],ds[k]).startswith('exact_'))
                                      for k in keys],dtype=int)
            methods[name] = dict(scores=stats.panel_counts(keys,ds,reference),
                                 pairs=old.pair_counts(reference,ds),
                                 relative=stats.rel_scores(spec,grades[name],grades[ref],weights),
                                 transitions=outcome_changes(reference,prior,ds,proposed))
        def diff(left, right, alpha=.05):
            delta = correct[left] - correct[right]
            sums = np.bincount(groups,weights=delta,minlength=len(rows)).astype(int)
            sizes = np.bincount(groups,minlength=len(rows))
            paired = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
            return dict(delta=float(delta.mean()), improved=int((delta>0).sum()), worse=int((delta<0).sum()),
                        confidence=1-alpha, ci=np.quantile(paired,[alpha/2,1-alpha/2]).tolist())
        for name in results:
            m = methods[name]
            m['vs_prior'] = diff(name,'prior')
            m['vs_peer'] = diff(name,peer)
            m['positive_delta'] = (m['scores']['positive_agreement'] -
                                   methods['prior']['scores']['positive_agreement'])
            m['gates'] = dict(improved=m['vs_prior']['ci'][0] > 0,
                    retains=m['positive_delta'] >= -spec['max_positive_drop'],
                    accepted=all(passed[i] for i in ('prior',name,ref,peer)),
                    noninferior=m['vs_peer']['ci'][0] > -spec['noninferiority'],
                    f1=m['relative']['max_error'] <= spec['max_f1_gap'],
                    gain=m['relative']['max_contrast_error'] <= spec['max_gain_gap'])
        extra = {}
        if contrasts:
            dr, single, lock, both = contrasts
            for left, right in ((both,lock),(both,single),(single,dr),(lock,dr)):
                extra[left+'_minus_'+right] = diff(left,right,.025 if left == both else .05)
            extra['interaction'] = float((correct[both]-correct[lock]-correct[single]+correct[dr]).mean())
        tests[ref] = dict(peer=peer, methods=methods, effects=extra,
                          passes=all(methods[primary]['gates'].values()))
    require(tests['judge1']['methods']['prior']['scores']['strict'] == 220
            and tests['judge1']['methods']['judge2']['scores']['strict'] == 290, 'Reference mismatch')
    return dict(papers=len(rows), roots=127, diagnoses=len(keys), published=sum(len(g['keys']) for g in panel['groups']),
                proposed=sum(map(len,proposed.values())), primary=primary, study=spec, seed=base.SEED,
                human_gold=False, comparisons=tests, accepted=passed, decisions=digest(decisions),
                grades=digest(grades), totals={k:v['totals'] for k,v in grades.items()},
                release={k:v['release'] for k,v in grades.items()})

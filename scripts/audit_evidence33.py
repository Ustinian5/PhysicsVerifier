"""Descriptive audit only. Never use a reference-conditioned selection for predictions."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import evidence33_complement as combo, run_evidence33_paths as paths

trial, base, require = combo.trial, combo.base, combo.require
stats = base.score.stats
REVIEW = Path('results/semantic_review_context33_20261216')
REVIEW_DIGEST = 'c0630f321d5becc1c7966d1f0e6a6b1863513862b85bdd78a046c0426e7795fe'


def reviewed_pairs():
    index = read(REVIEW/'index.json')
    notes = {k: d['kind'] for c in 'abc' for k, d in read(REVIEW/(c+'_notes.json')).items()}
    selected = sorted((x['key'], x['r'], notes[k], x['new']) for k, x in index.items()
                      if not x['control'] and not x['extra'])
    require(digest(selected) == REVIEW_DIGEST, 'Different prior semantic audit')
    return selected


def bounds(reference, alternatives, proposed):
    """Very generous ceilings even if a selector knew the right response after the fact."""
    whole, individual, candidates = 0, 0, 0
    shared = Counter()
    for k, item in reference.items():
        gold = stats.targets(item)
        choices = [stats.targets(d[k]) for d in alternatives
                   if stats.outcome(item, d[k]) != 'unusable']
        require(all(x <= set(proposed[k]) for x in choices), 'Added noncandidate')
        candidates += int(gold <= set(proposed[k]))
        whole += int(gold in choices)
        if choices and gold <= set(proposed[k]) and all(
                any((r in gold) == (r in candidate) for candidate in choices) for r in proposed[k]):
            individual += 1
        if gold in choices:
            continue
        if not gold <= set(proposed[k]):
            shared['missing_proposal'] += 1
        elif not choices:
            shared['no_usable'] += 1
        elif not gold:
            shared['on_negative'] += 1
        else:
            shared['on_positive'] += 1
    require(whole <= individual <= candidates, 'Inconsistent selector bound')
    return dict(exact_if_selecting_diagnosis=whole, exact_if_selecting_each_pair=individual,
                perfect_proposal_filter=candidates, all_wrong_diagnoses=shared)


def describe(choices, reference, selected, trace):
    # A bad sibling can invalidate a diagnosis even if the focal pair is valid.
    subsets, funnel = defaultdict(Counter), Counter()
    for k, r, group, added in selected:
        require(r not in stats.targets(reference[k]), 'Not a prior false positive')
        label = ('unusable' if stats.outcome(reference[k],choices[k]) == 'unusable' else
                 'extra' if r in stats.targets(choices[k]) else 'rejected')
        for bucket in ['all', group] + (['new', 'new_'+group] if added else []):
            subsets[bucket][label] += 1
    if trace:
        for k, items in trace.items():
            gold = stats.targets(reference[k])
            bad = stats.outcome(reference[k], choices[k]) == 'unusable'
            for r, result in items.items():
                if bad:
                    stage = 'unusable'
                elif result['decision'] == 'credit':
                    stage = 'credit'
                elif result['coverage'] == 'absent':
                    stage = 'not_covered'
                else:
                    require(result['veto'] == 'conflict', 'Nondecisive veto')
                    stage = 'vetoed_after_'+result['coverage']
                funnel[('positive_' if r in gold else 'negative_')+stage] += 1
        require(sum(funnel.values()) == 288, 'Missing cases')
    return dict(reviewed=subsets, candidates=funnel)


def audit():
    out = trial.ROOT
    data = trial.study(out)
    rows, panel, _, proposed = data[:4]
    report = trial.replay(out, data)
    control, prior = base.controls(out)
    views = dict(prior=prior, **read(out/'ratings.json'))
    trace = read(out/'trace.json')
    sources = {'numbered': sha(out/'summary.json'), 'review': REVIEW_DIGEST}
    if not report['comparisons']['judge1']['passes']:
        sources['complement'] = combo.evaluate(combo.ROOT, data)
        views['complement'] = read(combo.ROOT/'ratings.json')
    other = paths.ROOT
    sources['paths'] = paths.summarize(other, paths.study(other), read(other/'values.json'))
    views.update(read(other/'ratings.json'))
    second = read(other/'trace.json')
    require(trace.keys() == second.keys(), 'Different diagnoses across variants')
    for k, items in trace.items():
        require(items.keys() == second[k].keys(), 'Changed candidates')
        for r, case in items.items():
            case.update(second[k][r])
    strict = out.parent/base.ROOT.name
    base.replay(strict, base.study(strict))
    sources['strict'] = sha(strict/'summary.json')
    expanded = dict(views, **{'strict_'+v: d for v,d in read(strict/'ratings.json').items()})
    if not read(other/'summary.json')['comparisons']['judge1']['passes']:
        from scripts import calibrate_evidence33 as cal
        sources['calibration'] = cal.evaluate(cal.ROOT, paths.study(other))
        expanded.update(read(cal.ROOT/'ratings.json'))
    tables, full = {}, {}
    for judge in ('judge1','judge2'):
        ref = {k: base.score.base.lines.validate(rows[panel['jobs'][k]['i']-1], v)
               for k, v in control['codex'][judge].items()}
        tables[judge] = bounds(ref, list(views.values()), proposed)
        full[judge] = bounds(ref, list(expanded.values()), proposed)
        if judge == 'judge1':
            selected = reviewed_pairs()
            methods = {}
            for name, choices in views.items():
                per = None
                if name in base.policy.VIEWS + paths.VIEWS:
                    per = {k: {r: v[name] for r, v in z.items()} for k, z in trace.items()}
                methods[name] = describe(choices, ref, selected, per)
    return dict(inputs=sources, diagnoses=297, reviewed=100, added=24,
                methods=methods, oracle_not_a_judge=tables,
                expanded_views=list(expanded), expanded_oracle_not_a_judge=full)


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, indent=2))

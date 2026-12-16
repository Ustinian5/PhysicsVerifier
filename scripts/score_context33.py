"""Score the fixed candidate context comparison after both judgment files are sealed."""
import numpy as np

from rule_framework.verified_resume import digest
from scripts import score_local_judge33 as stats

base, require = stats.runbook, stats.require


def pair_counts(reference, answers):
    """Count diagnosis/root pairs before assignment, keeping unusable rows explicit."""
    matched = extra = missed = unusable = lost_to_failure = 0
    for key, ref in reference.items():
        expected = stats.targets(ref)
        if stats.outcome(ref, answers[key]) == 'unusable':
            unusable += 1
            lost_to_failure += len(expected)
            continue
        actual = stats.targets(answers[key])
        matched += len(expected & actual)
        extra += len(actual - expected)
        missed += len(expected - actual)
    return dict(reference=matched + missed + lost_to_failure, credited=matched + extra,
                matched=matched, extra=extra, missed=missed, unusable_diagnoses=unusable,
                positives_on_unusable=lost_to_failure)


def compare(panel, spec, weights, grades, decisions, primary, peer):
    reference = {k: dict(v, sid=panel['jobs'][k]['i']) for k, v in decisions[primary].items()}
    methods = {}
    for name in ('local', 'full'):
        aligned = stats.concordance(panel, reference, dict(
            base=decisions['prior'], detailed=decisions[name], peer=decisions[peer]), weights)
        scores, changes = aligned['scores'], aligned['comparisons']
        methods[name] = dict(scores=scores['detailed'], vs_prior=changes['detailed-base'],
                             vs_peer=changes['detailed-peer'])
    methods['prior'] = dict(scores=scores['base'], vs_peer=changes['base-peer'])
    methods['peer'] = dict(scores=scores['peer'])
    for name, method in methods.items():
        key = peer if name == 'peer' else name
        method['relative'] = stats.rel_scores(spec, grades[key], grades[primary], weights)
        method['pairs'] = pair_counts(reference, decisions[key])
        effect = method['relative']
        method['passes_f1'] = {a: abs(v['diff']) <= spec['max_f1_gap']
                               for a, v in effect['arms'].items()}
        method['passes_gain'] = {a: abs(v['diff']) <= spec['max_gain_gap']
                                 for a, v in effect['contrasts'].items()}
        method['accepted'] = grades[key]['release']['formal_metrics_released']
        if name in ('local', 'full'):
            method['positive_delta'] = (method['scores']['positive_agreement'] -
                                        methods['prior']['scores']['positive_agreement'])
            method['gates'] = dict(improves=method['vs_prior']['ci'][0] > 0,
                                   retains=method['positive_delta'] >= -spec['max_positive_drop'],
                                   noninferior=method['vs_peer']['ci'][0] > -spec['noninferiority'],
                                   f1=all(method['passes_f1'].values()),
                                   gain=all(method['passes_gain'].values()), accepted=method['accepted'])
    context = stats.concordance(panel, reference, dict(
        base=decisions['local'], detailed=decisions['full'], peer=decisions[peer]), weights)
    effect = context['comparisons']['detailed-base']
    gates = dict(methods['full']['gates'], context_improves=effect['ci'][0] > 0,
                 all_accepted=all(v['release']['formal_metrics_released'] for v in grades.values()))
    return dict(peer=peer, methods=methods, full_minus_local=effect, gates=gates,
                passes=all(gates.values()))


def score(rows, panel, plan, control, decisions):
    """Replay both reference directions using the same paper draws and original arm order."""
    spec = plan['study']
    judges = (spec['primary'], spec['replication'])
    require(set(decisions) == {'prior', 'local', 'full'} and set(control['codex']) == set(judges),
            'Missing context comparison or reference')
    require(plan['panel'] == digest(panel) and plan['rows'] == digest(rows),
            'Different papers or submitted diagnoses')
    require(spec['unit'] == 'paper' and spec['all_published'] and spec['metric'] == 'valid_exact_root_set',
            'Different scoring convention')
    ratings = dict(decisions)
    for name, raw in control['codex'].items():
        ratings[name] = {k: base.lines.validate(rows[panel['jobs'][k]['i'] - 1], v)
                         for k, v in raw.items()}
    grades = {name: base.grade(rows, panel, answers) for name, answers in ratings.items()}
    n = len(rows)
    draws = np.random.default_rng(plan['seed']).integers(n, size=(spec['bootstrap'], n))
    weights = np.array([np.bincount(d, minlength=n) for d in draws])
    tests = {j: compare(panel, spec, weights, grades, ratings, j, peer)
             for j, peer in (judges, judges[::-1])}
    return dict(study=spec, seed=plan['seed'], human_gold=False, primary=spec['primary'],
                papers=n, roots=sum(len(r['gt']) for r in rows), diagnoses=len(panel['jobs']),
                published=sum(len(g['keys']) for g in panel['groups']),
                totals={k: g['totals'] for k, g in grades.items()},
                release={k: g['release'] for k, g in grades.items()},
                comparisons=tests, decisions=digest(decisions), control=digest(control),
                grades=digest(grades))

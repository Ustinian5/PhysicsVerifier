"""Check archived input, score, and descriptive error persistence after unblinding."""

from scripts import run_review33 as job, score_review33 as scoring

read, sha, require = job.read, job.sha, job.require


def audit(out=job.ROOT):
    packet, frozen = job.verify(out)
    rows, panel, _, layers, detailed, _, _ = packet
    summary = read(out/'comparison.json')
    require(sha(out/'comparison.json') == sha('experiments/local_judge33/review_results.json')
            == '6729e9195e755e0f66a1f9abcccae9fd074afedc56d08d4eb19c19afb8412a5a',
            'Different server results')
    reports = read(out/'reports.json')
    answers, refs = read(out/'answers.json'), read(out/'references.json')
    require(scoring.score(rows, panel, answers, detailed, refs) == summary, 'Score replay differs')
    layout, tasks = job.final_jobs(packet, frozen, reports)
    schedule = read(out/'final_schedule.json')
    require(layout == schedule['mapping'] and [t[4] for t in tasks] == schedule['order']
            and schedule['reports'] == job.digest(reports), 'Different schedule')
    pairs, _ = job.review.check_jobs(rows, panel, layers['questions'])
    for name, mapping in layout.items():
        for k, h in mapping.items():
            receipt = read(out/'judgments'/h/'result.json')
            decision = receipt['value'] if receipt['status']=='complete' else job.base.fallback(receipt['reason'])
            require(answers[name][k] == decision, 'Changed answer')
    target, outcome = scoring.stats.targets, scoring.stats.outcome
    reference = refs['judge1']
    checks, joint = answers['checks'], answers['joint']
    old = {k for k in reference if outcome(reference[k], detailed[k]) == 'extra_credit'}
    corrected = {k for k in old if outcome(reference[k], checks[k]) == 'exact_negative'}
    repeated = {k for k in old if target(joint[k]) == target(detailed[k])}
    unsupported = {k for k in repeated if all(reports[pairs[k][r]]['attribution'] in ('missing', 'opposite')
                                               for r in target(detailed[k]))}
    return dict(original_extra=len(old), same_extra=len(repeated), same_without_support=len(unsupported),
                corrected_by_checks=len(corrected), reverted=len(corrected & repeated),
                reverted_without_support=len(corrected & unsupported))


if __name__ == '__main__':
    print(audit())

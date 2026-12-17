"""Check archived input, score, and descriptive error persistence after unblinding."""
from collections import Counter

from scripts import run_review33 as job, score_review33 as scoring

read, sha, require = job.read, job.sha, job.require


def source_coverage(rows, panel, vote, prior, ref):
    """Describe existing provenance. No reference text enters a model or changes a score."""
    full = read(job.review.SOURCE/'full.json')
    public = read('experiments/local_judge33/annotations.json')
    require(job.digest(full) == public['gold']['annotations'], 'Different annotation archive')
    tiers, criteria = {}, Counter()
    for i, (row, entry, released) in enumerate(zip(rows, full, public['annotations'], strict=True), 1):
        support = entry['annotation']['support']
        require(row['id'] == entry['id'] == released['id'] and support == released['annotation']['support'],
                'Different source binding')
        criteria[len(entry['annotation']['criteria'])] += 1
        for root in row['roots']:
            rid = root['root_id']
            facts = support[rid]
            if any(f['basis'] in ('answer', 'marking') for f in facts):
                tiers[i, rid] = 'direct_fact'
            elif any(f['sources'] for f in facts):
                tiers[i, rid] = 'cited_premise'
            else:
                tiers[i, rid] = 'no_citation'
    targets = scoring.stats.targets
    errors = {'missed': Counter(), 'extra': Counter()}
    for k, spec in panel['jobs'].items():
        selected, given, expected = (targets(d[k]) for d in (vote, prior, ref))
        require(given <= selected, 'Decision outside majority proposals')
        errors['missed'].update(tiers[spec['i'], r] for r in (expected & selected) - given)
        errors['extra'].update(tiers[spec['i'], r] for r in given - expected)
    return dict(marking_items_per_paper=criteria, roots=Counter(tiers.values()), nominated_errors=errors)


def compare_attribution(rows, panel, questions, pairs, reports, checks, refs):
    """Trace old nominations through arm C without changing any decision."""
    old = job.review.attribution
    source = old.run.ROOT
    ballots = read(source/'answers.json')
    require(read(source/'labels.json') == rows and read(source/'panel.json') == panel
            and read(source/'readout.json')['answers'] == job.digest(ballots), 'Changed voting panel')
    vote = old.scoring.adjudicate(ballots)[0]['vote']
    nominated, requests = old.targeted(rows, panel, vote, questions)
    require(len(requests) == 288 and all(pairs[k][rid] == h for k, group in nominated.items()
                                         for rid, h in group.items()), 'Different nominated inputs')
    original = read(old.ROOT/'values.json')
    require(all(original[h] == reports[h] for h in requests), 'Different attribution decisions')
    prior = old.resolve(rows, panel, vote, nominated, reports)
    archive = read('experiments/claims33/attribution.json')['comparison']
    require(prior == read(old.ROOT/'main.json') and job.digest(original) == archive['raw']
            and job.digest(prior) == archive['reports']['main']['answers'],
            'Original two-stage result did not replay')
    target, outcome = scoring.stats.targets, scoring.stats.outcome
    ref = refs['judge1']
    before = {k: outcome(ref[k], prior[k]) for k in ref}
    after = {k: outcome(ref[k], checks[k]) for k in ref}
    outside = {(k, r) for k in ref for r in target(checks[k]) - target(vote[k])}
    changed_scope = {k for k, _ in outside}
    new_extras = {k for k in ref if before[k] == 'exact_negative' and after[k] == 'extra_credit'}

    def agreements(keys):
        return [sum(status[k].startswith('exact_') for k in keys) for status in (before, after)]

    return dict(old_counts=Counter(before.values()), new_counts=Counter(after.values()),
                source_coverage=source_coverage(rows, panel, vote, prior, ref),
                total_reference=sum(len(target(x)) for x in ref.values()),
                nominated_reference=sum(len(target(ref[k]) & target(vote[k])) for k in ref),
                outside_pairs=len(outside), outside_diagnoses=len(changed_scope),
                outside_accepted={name: sum(r in target(ds[k]) for k, r in outside) for name, ds in refs.items()},
                outside_agreement=agreements(changed_scope), remaining_agreement=agreements(ref.keys()-changed_scope),
                new_extras=len(new_extras), without_support=sum(
                    all(reports[pairs[k][r]]['attribution'] != 'supported' for r in target(checks[k]))
                    for k in new_extras))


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
                reverted_without_support=len(corrected & unsupported),
                attribution_to_C=compare_attribution(rows, panel, layers['questions'], pairs, reports, checks, refs))


if __name__ == '__main__':
    print(audit())

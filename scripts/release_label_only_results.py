"""Offline publication of the November 27 label-only BM25 cohort from its original records."""
import json
from pathlib import Path

from scripts import run_final_answer_revision as final
from scripts import run_step_line_judge as step

vr, require = step.vr, step.require
ROOT = step.WORK
PARENT_AUDIT = 'paired_protocol_audit.json'
REFERENCE = 'Official exam reference answer for the current problem'


def audit_inputs():
    require(vr.sha(ROOT / PARENT_AUDIT) == 'c314d5381d673f654dfb5c9ea633b37367d97b9b1d9c1d47bf94d4e9d03f3cdd',
            'Different label-only request and protocol audit')
    audit = vr.read(ROOT / PARENT_AUDIT)
    for name, digest in audit['frozen_receipts_sha256'].items():
        require(vr.sha(ROOT / name) == digest, f'Changed frozen receipt: {name}')
    folder = ROOT / 'construction'
    rows = vr.read(folder / 'inputs.json')
    require(len({r['id'] for r in rows}) == len(rows) == 1952, 'Different construction set')
    fields = {'sample_id', 'question', 'prediction_lines', 'topics', 'max_rules_per_sample', REFERENCE}
    system = vr.read(folder / 'plan.json')['configuration']['audit_system_prompt']
    for row in rows:
        evidence = vr.read(folder / 'experiences' / (row['id'] + '.json'))['evidence'][0]
        path = folder / evidence['file']
        require(vr.sha(path) == evidence['sha256'], 'Changed original audit response')
        messages = vr.read(path)['request']['messages']
        body = json.loads(messages[1]['content'])
        require(len(messages) == 2 and messages[0]['content'] == system and set(body) == fields
                and body['sample_id'] == row['id'] and body[REFERENCE] == row['official_reference']['label'],
                'Construction request or label drift')
    libraries = vr.read(ROOT / 'formal/libraries/construction_acceptance.json')
    for folder in (ROOT / 'step_formal', ROOT / 'formal/final_structured'):
        cfg = vr.read(folder / 'plan.json')['configuration']
        require(cfg['prompt_profile'] == 'verifier_english_v1', 'Different English profile')
        for name in ('cases', 'skills', 'catalog'):
            expected = libraries['files'][f'materials/{name}.json']
            require(vr.sha(folder / (name + '.json')) == cfg['released_files'][name] == expected,
                    f'Different frozen {name}')
    return dict(label_only_reviews=len(rows), common_cases=libraries['common_error_sources'],
                skills=libraries['skills'], tree_leaves=libraries['tree_counts']['placed_rules'],
                paired_audit_sha256=vr.sha(ROOT / PARENT_AUDIT))


def revise_empty_root(row, saved, folder):
    if row['roots'] or saved['status'] != 'content_failure':
        return None
    response = vr.read(folder / 'response.json')
    if response.get('error'):
        return None
    try:
        raw = step.judge.base.r.parse_json(response['content'])
    except (ValueError, TypeError):
        return None
    if not isinstance(raw, dict) or raw.get('disposition') != 'same_root' or raw.get('root_ids') != []:
        return None
    # An empty reference set cannot match. Preserve and validate every other returned field.
    try:
        value = step.lines.validate(row, dict(raw, disposition='other_claim'))
    except (TypeError, ValueError):
        return None
    if value['location_status'] != 'located':
        return None
    return value


def replay_step(folder=None, *, include_details=False):
    """Replay the same line decisions and empty-root rule on any frozen 99-question release."""
    folder = ROOT / 'step_formal' if folder is None else folder
    frozen = folder / 'step_judge_first_pass'
    plan = vr.read(folder / 'plan.json')
    rows, checks, coverage, source = step.publication(ROOT / 'step_pure', folder, plan)
    publication = vr.read(frozen / 'publication.json')
    first = vr.read(frozen / 'first_pass.json')
    archived = vr.read(frozen / 'decisions.json')
    earlier_details = vr.read(frozen / 'details.json')
    by_id = {row['id']: row for row in rows}
    require(coverage == publication['coverage'] and source == publication['source']
            and vr.sha(frozen / 'publication.json') == first['publication_sha256'], 'Different checker publication')
    groups = {arm: [] for arm in source['arms']}
    details = {arm: [] for arm in source['arms']}
    changes = []
    checked = set()
    originals = {arm: [] for arm in groups}
    cfg = step.contract()
    require(vr.digest(cfg) == publication['protocol_sha256'], 'Changed original line judge contract')
    for binding in publication['bindings']:
        sid, arm = binding['id'], binding['arm']
        row, result = by_id[sid], checks[sid, arm]
        require(result['sha256'] == binding['result_sha256'] and len(result['diagnostics']) == len(binding['keys']),
                'Changed published diagnoses')
        before, after = [], []
        for diagnosis, key in zip(result['diagnostics'], binding['keys']):
            messages = step.lines.messages(row, diagnosis)
            require(vr.digest([sid, messages]) == key, 'Changed judge input')
            shared = ROOT / 'step_judge_lines'
            saved = step.request(shared, key, row, messages, cfg, plan['configuration']['api_base'], None, None)
            record = archived[key]
            require(saved and (saved['value'] == record if saved['status'] == 'complete' else
                    saved['status'] == record['location_status'] == 'content_failure'
                    and saved['reason'] == record['reason']), 'First pass did not replay')
            path = shared / 'judgments' / key
            amended = revise_empty_root(row, saved, path)
            if amended:
                changes.append(dict(id=sid, arm=arm, key=key, response_sha256=vr.sha(path / 'response.json'),
                                    start_line=amended['raw_decision']['start_line'],
                                    end_line=amended['raw_decision']['end_line'],
                                    recovered_quote_sha256=vr.digest(amended['span']['quote']),
                                    disposition='other_claim', credited_roots=[]))
            checked.add(key)
            before.append(record)
            after.append(amended or record)
        originals[arm].extend(before)
        groups[arm].extend(after)
        for values in (before, after):
            score = step.reuse.location.score_row(row, result, [v['effective_decision'] for v in values],
                                                  [v['span'] for v in values])
            if values is before:
                require(score == earlier_details[arm][len(details[arm])], 'Different original diagnosis score')
            else:
                details[arm].append(score)
    require(checked == set(archived) and all(len(items) == 99 for items in details.values()), 'Incomplete replay')
    counts = {arm: step.counts(items) for arm, items in groups.items()}
    scores = {arm: step.judge.match.summarize(items) for arm, items in details.items()}
    for arm, items in earlier_details.items():
        require(step.counts(originals[arm]) == first['first_pass'][arm] and
                step.judge.match.summarize(items) == first['provisional_scores'][arm], 'Original scores changed')
    report = dict(coverage=coverage, original_first_pass=first['first_pass'], revised=counts, scores=scores,
                accepted={a: bool(v['total']) and v['technical_failure_rate'] <= .05 for a,v in counts.items()},
                changes=changes, original_first_pass_sha256=vr.sha(frozen / 'first_pass.json'),
                publication_sha256=first['publication_sha256'], details_sha256=vr.digest(details))
    if include_details:
        report['details'] = details
    return report


def replay_final():
    folder = ROOT / 'formal/final_structured'
    metrics = vr.read(folder / 'metrics.json')
    for path, digest in metrics['files'].items():
        require(vr.sha(Path(path)) == digest, 'Changed question-level evidence: ' + path)
    cfg = vr.read(folder / 'plan.json')['configuration']
    rows = final.eligible_inputs(vr.read(folder / 'inputs.json'), cfg)
    frozen_labels = vr.read(folder / 'labels_private.json')
    require(vr.sha(folder / 'labels_private.json') == cfg['released_files']['labels_private'], 'Different labels')
    labels = {r['id']: frozen_labels[r['id']]['verdict'] for r in rows}
    for arm, expected in metrics['groups'].items():
        results = {}
        for sid in labels:
            path = folder / 'formal' / arm / vr.digest(sid)[:24] / 'result.json'
            results[sid] = vr.read(path)
            require(str(path) in metrics['files'] and (results[sid]['id'],results[sid]['arm']) == (sid,arm),
                    'Question-level identity mismatch')
        require(final.measure(labels, results) == expected, 'Question-level scores changed')
    return dict(registered=metrics['registered_questions'], evaluated=len(rows), files=len(metrics['files']),
                metrics_sha256=vr.sha(folder / 'metrics.json'), groups=metrics['groups'])


if __name__ == '__main__':
    audit = audit_inputs()
    report = dict(construction=audit, step=replay_step(), final=replay_final(), new_model_calls=0,
                  scope='November 27 English blind BM25; label-only construction; offline amendment on November 29',
                  decision='When no active roots exist, same_root with empty IDs and independently valid evidence '
                           'is an unmatched located claim. All four groups use the same rule; retain original failures.',
                  technical_failure_threshold=.05, human_gold=False)
    require(all(report['step']['accepted'].values()), 'At least one arm still fails the amended gate')
    step.judge.write(ROOT / 'step_formal/label_only_release.json', report)
    print(json.dumps(dict(changes=len(report['step']['changes']), accepted=report['step']['accepted'],
                          rag=report['step']['scores']['case_rag'])))

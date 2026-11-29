"""Blindly assemble optional supplements and score the frozen November label-only 50+50 pilot."""
from collections import Counter
from pathlib import Path

from scripts import release_label_only_results as release
from scripts.score_step_exam_reference import paired_f1

step, vr, require = release.step, release.vr, release.require
ROOT = release.ROOT
OUT = ROOT / 'optional_knowledge_50'
ARMS = ('case_rag', 'flat_skills', 'rule_tree')
COHORT = 'dd74fded724163919f666be4efda281ac2457015ac0b1bf8ab50130cb529b573'
LABEL_RELEASE = '770c4a27f341aa08b8a5f541c0ab04bd347b00170388f8881981db4a6eb3cb94'


def append_diagnoses(base, extra):
    """Base owns its original entries. Collapse identical message+quotation only, before scoring."""
    selected = list(base)
    seen = {(d['message'], d['evidence']['quote']) for d in base}
    for d in extra:
        key = (d['message'], d['evidence']['quote'])
        if key not in seen:
            selected.append(d)
            seen.add(key)
    return selected


def verdict(record):
    return record['value']['verdict'] if record['status'] == 'complete' else None


def supplement_final(base, extra):
    if verdict(base) == 'correct' and verdict(extra) == 'incorrect':
        return extra
    return base


def root_ids(score):
    return {m['root_id'] for m in score['matches']}


def steps(ids, receipt):
    folder = ROOT / 'step_formal'
    plan = vr.read(folder / 'plan.json')
    rows, records, _, _ = step.publication(ROOT / 'step_pure', folder, plan)
    replay = release.replay_step(folder, include_details=True)
    require(replay['details_sha256'] == receipt['step']['details_sha256'], 'Different official line judgments')
    verified = {arm:{r['id']:r for r in items} for arm,items in replay['details'].items()}
    by_id = {r['id']: r for r in rows}
    frozen = folder / 'step_judge_first_pass'
    publication = vr.read(frozen / 'publication.json')
    require(vr.sha(frozen / 'publication.json') == receipt['step']['publication_sha256'],
            'Different step checker publication')
    bindings = {(b['id'], b['arm']): b for b in publication['bindings']}
    decisions = vr.read(frozen / 'decisions.json')
    for change in receipt['step']['changes']:
        key = change['key']
        path = ROOT / 'step_judge_lines/judgments' / key
        require(vr.sha(path / 'response.json') == change['response_sha256'], 'Different amended first pass')
        decisions[key] = release.revise_empty_root(by_id[change['id']], vr.read(path / 'result.json'), path)
    detail = {name: [] for name in ['pure'] + [f'{a}/{m}' for a in ARMS for m in
                                               ('standalone', 'append', 'only_when_empty')]}
    selections, evidence, exposure = {}, {}, {arm: [] for arm in ARMS}
    for sid in ids:
        row = by_id[sid]
        source = {}
        for arm in ('pure', *ARMS):
            rec = records[sid, arm]
            binding = bindings[sid, arm]
            require(rec['sha256'] == binding['result_sha256'], 'Checker output changed')
            keys = [vr.digest([sid, step.lines.messages(row, d)]) for d in rec['diagnostics']]
            require(keys == binding['keys'], 'Checker/judge mismatch')
            source[arm] = rec['diagnostics']
            evidence[sid, arm] = rec['sha256']
        # The publication rule below sees only the checkers' diagnoses and success flags.
        # No judge, gold root or location participates in selecting the candidates.
        pure = source['pure']
        require(not records[sid, 'pure']['failed'], 'Unavailable frozen baseline')
        outputs = {'pure': pure}
        for arm in ARMS:
            extra = source[arm]
            require(not records[sid, arm]['failed'] or not extra, 'Ambiguous partial side response')
            outputs[arm + '/standalone'] = extra
            outputs[arm + '/append'] = append_diagnoses(pure, extra)
            outputs[arm + '/only_when_empty'] = pure if pure else append_diagnoses([], extra)
            source_record = vr.read(Path(records[sid, arm]['source']))
            delivery = source_record.get('retrieval') or {}
            if not records[sid, arm]['failed'] and delivery.get('provided_complete_ids') == []:
                exposure[arm].append(sid)
        selections[sid] = {}
        for name, diags in outputs.items():
            tokens = [vr.digest([sid, step.lines.messages(row, d)]) for d in diags]
            selections[sid][name] = tokens
            values = [decisions[k] for k in tokens]
            is_standalone = name.endswith('/standalone')
            origin = records[sid, name.split('/')[0] if is_standalone else 'pure']
            result = dict(origin, diagnostics=diags)
            score = step.reuse.location.score_row(row, result, [v['effective_decision'] for v in values],
                                                  [v['span'] for v in values])
            if is_standalone or name == 'pure':
                require(score == verified[name.split('/')[0]][sid], 'Individual arm score drift')
            detail[name].append(score)
            if '/' in name and not is_standalone:
                require(root_ids(detail['pure'][-1]) <= root_ids(score), 'Original matched root lost in scoring')
    scores = {}
    for name, group in detail.items():
        stats = step.judge.match.summarize(group)
        base = detail['pure']
        stats['gained_roots'] = sum(len(root_ids(r)-root_ids(b)) for r,b in zip(group, base))
        stats['lost_roots'] = sum(len(root_ids(b)-root_ids(r)) for r,b in zip(group, base))
        if name != 'pure':
            stats['paired'] = paired_f1(base, group)
        scores[name] = stats
    empty = {}
    for arm, subset in exposure.items():
        empty[arm] = dict(ids=subset, arms={name:step.judge.match.summarize(
            [r for r in detail[name] if r['id'] in subset]) for name in ('pure',arm+'/standalone')})
    return dict(scores=scores, successful_empty_material_checks=empty, selections=selections,
                source_sha256={sid:{a:evidence[sid,a] for a in ('pure', *ARMS)} for sid in ids})


def finals(ids, receipt):
    folder = ROOT / 'formal/final_structured'
    require(vr.sha(folder / 'metrics.json') == receipt['final']['metrics_sha256'], 'Different binary release')
    registered = vr.read(folder / 'metrics.json')['files']
    labels_path = folder / 'labels_private.json'
    require(vr.sha(labels_path) == vr.read(folder / 'plan.json')['configuration']['released_files']['labels_private'],
            'Different final-answer labels')
    groups = {name:{} for name in ['pure'] + [a+'/'+m for a in ARMS for m in ('standalone','append')]}
    selected, hashes = {}, {}
    for sid in ids:
        predictions, hashes[sid] = {}, {}
        for arm in ('pure', *ARMS):
            path = folder / 'formal' / arm / vr.digest(sid)[:24] / 'result.json'
            digest = vr.sha(path)
            require(digest == registered[str(path)], 'Different original verdict')
            rec = vr.read(path)
            require((rec['id'], rec['arm']) == (sid, arm), 'Wrong final answer or arm')
            predictions[arm], hashes[sid][arm] = rec, digest
        base = predictions['pure']
        require(verdict(base) in ('correct','incorrect'), 'Unavailable binary baseline')
        groups['pure'][sid] = base
        selected[sid] = {}
        for arm in ARMS:
            extra = predictions[arm]
            groups[arm+'/standalone'][sid] = extra
            chosen = supplement_final(base, extra)
            groups[arm+'/append'][sid] = chosen
            selected[sid][arm] = 'pure' if chosen is base else arm
    frozen = vr.read(labels_path)
    labels = {sid:frozen[sid]['verdict'] for sid in ids}
    require(Counter(labels.values()) == {'correct':25,'incorrect':25}, 'Different balanced cohort')
    scores = {name:release.final.measure(labels, by_id) for name,by_id in groups.items()}
    for arm in ARMS:
        base, added = scores['pure']['counts'], scores[arm+'/append']['counts']
        require(added['TP'] >= base['TP'] and added['FP'] >= base['FP']
                and scores[arm+'/append']['valid_binary'] == len(ids), 'Overlay changed the protected verdicts')
    return dict(scores=scores, selections=selected, source_sha256=hashes)


def main():
    cohort_path = ROOT / 'bm25f_50/cohort.json'
    receipt_path = ROOT / 'step_formal/label_only_release.json'
    require(vr.sha(cohort_path) == COHORT and vr.sha(receipt_path) == LABEL_RELEASE, 'Frozen pilot inputs changed')
    ids, receipt = vr.read(cohort_path), vr.read(receipt_path)
    require(all(len(set(v)) == len(v) == 50 for v in ids.values()), 'Expected two fixed cohorts of 50')
    spec = dict(cohort_sha256=COHORT, label_only_release_sha256=LABEL_RELEASE, new_model_calls=0,
                arms=list(ARMS), source='November 27 English, BM25, historical label only',
                primary_step='Preserve pure, append unique (diagnosis message, exact quote) in original order.',
                conservative_step='Use additional diagnoses only when pure published no diagnosis.',
                primary_final='Keep pure; upgrade correct to incorrect only on a supplement incorrect verdict.',
                scorer='Original one-to-one matching, November 29 empty-root amendment. No labels in selection.',
                scope='Retrospective frozen-cohort pilot. Pure outputs were not shown to the knowledge checker.')
    # Store the policy before looking up test outcomes, separate from the original formal release.
    step.judge.write(OUT/'design.json', spec)
    report = dict(design_sha256=vr.sha(OUT/'design.json'), step=steps(ids['step_formal'],receipt),
                  final=finals(ids['final_structured'],receipt))
    step.judge.write(OUT/'results.json', report)


if __name__ == '__main__':
    main()

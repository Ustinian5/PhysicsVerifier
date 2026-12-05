"""Materialize content-bound first-pass development and validation requests."""
import argparse
from collections import Counter
import json
import math
import re

from scripts import expert_skill_single_pass as base


DESIGN = base.cohort.PROJECT / 'experiments/skill_transfer'
AREA = 'skill_transfer_study_20261205'
STOPWORDS = set('a an the is in and to for from when its as with or if at are be that it this by of use what check solution compare stated given extract which only not student'.split())


def terms(text):
    return {w for w in re.findall(r'[a-z]{3,}', text.lower()) if w not in STOPWORDS}


def claim_passages(prediction):
    """Partition the original text at layout boundaries, retaining full display equations."""
    passages = []
    lines = []
    math_end = None
    for line in prediction.splitlines(keepends=True):
        body = line.strip()
        starts_item = re.match(r'(?:[-*+]\s+|\d+[.)]\s+|#{1,6}\s+)', body)
        if body and lines and math_end is None and (not lines[-1].strip() or starts_item):
            passages.append(''.join(lines))
            lines = []
        lines.append(line)
        if math_end:
            if math_end in body:
                math_end = None
        elif '$$' in body and body.count('$$') % 2:
            math_end = '$$'
        elif r'\[' in body and r'\]' not in body:
            math_end = r'\]'
    if lines:
        passages.append(''.join(lines))
    return passages


def candidate_lines(card, lines):
    """Select separated text windows using only the original method and visible answer."""
    words = terms(card['text'] + ' ' + card['title'])
    blocks = [terms(' '.join(lines[max(0, i-2):i+3])) for i in range(len(lines))]
    freq = Counter(w for block in blocks for w in block & words)
    scored = []
    for i, block in enumerate(blocks):
        if not lines[i].strip():
            continue
        common = words & block
        score = math.fsum(math.log((len(lines)+1)/(freq[w]+1)) for w in sorted(common))
        if len(common) >= 2 and score > 0:
            scored.append((-score, i+1))
    chosen = []
    for _, number in sorted(scored):
        if all(abs(number-n) > 6 for n in chosen):
            chosen.append(number)
            if len(chosen) == 3:
                break
    return sorted(chosen)


def requests_for(version, settings, prompt, target, cards):
    body = base.request_body(settings, prompt, target, cards)
    if version == 'claims':
        payload = dict(question=target['question'], context=target['context'],
                       student_passages=list(enumerate(claim_passages(target['prediction']), 1)),
                       historical_skills=cards)
        body['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False).replace('<|', '\\u003c|')
        base.checker.assert_no_control_tokens(body['messages'])
        return body
    lines = target['prediction'].splitlines(keepends=True)
    methods = [dict(original=c, candidate_lines=candidate_lines(c, lines)) for c in cards] if version == 'inline' else cards
    numbered = [[i, line] for i, line in enumerate(lines, 1)]
    payload = dict(question=target['question'], context=target['context'])
    if version in ('sections','quoted'):
        sections = []
        segment = []
        size = 0
        for entry in numbered:
            segment.append(entry)
            size += len(entry[1])
            if size >= 4000 and entry[1].strip() == '':
                sections.append(segment)
                segment, size = [], 0
        if segment:
            sections.append(segment)
        blocks = [dict(section=i, lines=chunk, historical_skills=[]) for i,chunk in enumerate(sections,1)]
        for card in cards:
            # Score locally without referring to target annotations or earlier outputs.
            starts = candidate_lines(card,lines)
            rank = [sum(1 for n in starts if group[0][0] <= n <= group[-1][0]) for group in sections]
            blocks[rank.index(max(rank))]['historical_skills'].append(card)
        payload['sections'] = blocks
    else:
        payload.update(historical_skills=methods, numbered_prediction=numbered)
    body['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False).replace('<|', '\\u003c|')
    base.checker.assert_no_control_tokens(body['messages'])
    return body


def section_validator(body):
    blocks = json.loads(body['messages'][1]['content'])['sections']
    def validate(value):
        sections = value.get('sections')
        if not isinstance(sections,list):
            raise ValueError('Missing section output')
        out = []
        for row in sections:
            n = row['section']
            if type(n) is not int or not 1 <= n <= len(blocks) or not isinstance(row['diagnostics'],list):
                raise ValueError('Wrong section or missing diagnosis list')
            lines = dict(blocks[n-1]['lines'])
            for d in row['diagnostics']:
                if type(d['line']) is not int or not lines.get(d['line'],'').strip():
                    raise ValueError('Evidence line outside its section or blank')
                out.append(dict(message=d['message'],evidence=dict(quote=lines[d['line']].strip())))
        return base.checker.validate_diagnostics(dict(diagnostics=out))
    return validate


def quoted_validator(body):
    blocks = json.loads(body['messages'][1]['content'])['sections']
    def validate(value):
        if not isinstance(value.get('sections'),list):
            raise ValueError('Missing section output')
        diagnostics = []
        for section in value['sections']:
            index = section['section']
            if type(index) is not int or not 1 <= index <= len(blocks):
                raise ValueError('Invalid section')
            diagnostics.extend(base.checker.validate_diagnostics(section))
        return diagnostics
    return validate


def validation_pairs(results):
    expert = results / 'english_blind_verifier/expert_skill_trial'
    routes = base.read(expert / 'routes.json')
    bank = base.read(expert / 'banks.json')
    pairs = []
    for record in base.read(DESIGN / 'validation.json'):
        keys = [key for key in bank if key.startswith(record['job'])]
        job, = keys
        source, = {row['source'] for row in routes.values() if row['job'] == job}
        card, = bank[job]['expert']['skills']
        pairs.append(dict(target_id=record['id'], designated_root=record['root'], skill_job=job,
                          source_id=source, skill_sha256=base.digest(card)))
    return pairs


def prepare(results, study, *, register=False):
    phase, version = study.split('-')
    if (phase not in ('dev', 'validation') or version not in ('ledger','inline','sections','quoted','claims')
            or (version == 'claims' and phase != 'dev')):
        raise ValueError('Unknown study')
    base.cohort.materialize(results)
    original = base.read(base.cohort.REGISTER)['pairs']
    settings = base.read(base.DESIGN / 'protocol.json')
    if version == 'quoted':
        intro = (DESIGN/'sections.txt').read_text().split('Return one JSON object',1)[0]
        prompt = intro + (DESIGN/'quoted_output.txt').read_text().strip()
    else:
        prompt = (DESIGN / f'{version}.txt').read_text().strip()
    pairs = [*original, *settings['additional_pairs']] if phase == 'dev' else validation_pairs(results)
    ids = list(dict.fromkeys(p['target_id'] for p in pairs))
    if phase == 'validation' and set(ids) & {p['target_id'] for p in original}:
        raise ValueError('Development question in validation set')
    rows, _ = base.cohort.benchmark(results / 'aligned_old99/evaluation')
    selected = {r['id']:r for r in rows if r['id'] in ids}
    if phase == 'validation':
        development_ids = {p['target_id'] for p in original}
        screen = base.FamilyScreen([r for r in rows if r['id'] in development_ids])
        if any(screen.matches(row) for row in selected.values()):
            raise ValueError('Possible question-family overlap with development')
    visible = {sid:dict(target_submission={k:selected[sid][k] for k in ('question','context','prediction')})
               for sid in ids}
    cards = base.historical_cards(results, pairs, visible)
    requests, designated = {}, {}
    for i, sid in enumerate(ids):
        paired = [p for p in pairs if p['target_id'] == sid]
        jobs = sorted({p['skill_job'] for p in paired})
        designated[sid] = sorted({p['designated_root'] for p in paired})
        if not set(designated[sid]) <= {r['root_id'] for r in selected[sid]['roots']}:
            raise ValueError(f'Unknown active root on {sid}')
        for arm in (base.ARMS if i%2 == 0 else reversed(base.ARMS)):
            requests[sid,arm] = requests_for(version, settings, prompt, visible[sid]['target_submission'],
                                            [cards[j] for j in jobs] if arm == 'skill' else [])
    out = results / 'english_blind_verifier' / AREA / study
    receipt = dict(study=study, order=[list(k) for k in requests],
                   requests=base.digest([[*k,base.digest(v)] for k,v in requests.items()]),
                   designated=base.digest(designated), judge=base.digest(base.judge.contract()),
                   registration=base.sha(DESIGN / (f'{version}_registration.md' if version in ('sections','quoted','claims') else 'registration.md')),
                   protocol=base.sha(base.DESIGN/'protocol.json'),
                   active_roots=sum(len(r['roots']) for r in selected.values()))
    stamp = DESIGN / f'{study}.json'
    if register:
        base.transport.immutable(stamp,receipt)
    if base.read(stamp) != receipt:
        raise ValueError('Study preparation differs from registration')
    for (sid,arm), body in requests.items():
        base.transport.immutable(out/'requests'/arm/f'{sid}.json',body)
    base.transport.immutable(out/'freeze.json',receipt)
    return out,requests,designated


def choose(results):
    root = results/'english_blind_verifier'/AREA
    measured = {}
    for version in ('ledger', 'inline'):
        out = root/f'dev-{version}'
        result = base.read(out/'readout.json')
        measured[version] = dict(released=result['formal_metrics_released'],
                                 delta=result.get('paired_f1', {}).get('delta_f1_pp'),
                                 readout=base.sha(out/'readout.json'))
    valid = [key for key, item in measured.items() if item['released']]
    version = max(valid, key=lambda k: measured[k]['delta']) if valid else 'ledger'
    base.transport.immutable(root/'selection.json', dict(version=version, development=measured,
        validation={v:base.sha(DESIGN/f'validation-{v}.json') for v in measured}))
    return version


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args()
    print(prepare(base.cohort.PROJECT/'results/qwen30b_step_verifier', args.study, register=args.register)[0])

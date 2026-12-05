"""Materialize content-bound first-pass development and validation requests."""
import argparse
from collections import Counter
import json
import math
import re

from scripts import expert_skill_single_pass as base


DESIGN = base.cohort.PROJECT / 'experiments/skill_transfer'
AREA = 'skill_transfer_study_20261205'
POOLED = ('pooled-causes','pooled-applications','pooled-operations','pooled-slots')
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
    if version in ('claims','slots'):
        payload = dict(question=target['question'], context=target['context'],
                       student_passages=list(enumerate(claim_passages(target['prediction']), 1)),
                       historical_skills=cards)
        if version=='slots':
            methods = {f'S{i}':card for i,card in enumerate(cards,1)}
            payload['historical_skills'] = methods
            payload['report_form'] = dict(
                parts=[dict(requested_result='...',independent_check='...')],
                tests={key:dict(quantities='...',student_assertion='...',calculation='...',comparison='...')
                       for key in methods},
                diagnostics=[dict(message='...',evidence=dict(quote='...'))])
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


def supplemental_cards(results, visible, phase):
    materials = {}
    roots = {}
    blind = results/'english_blind_verifier'
    allowed = {r['id'] for r in base.read(blind/'build_scope_audit.json')['source_rows'] if r['disposition']=='full_question'}
    excluded = base.read(blind/'gold_principle_trial/source_isolation_exclusions.json')
    screen = base.FamilyScreen([dict(id=sid, **v['target_submission']) for sid,v in visible.items()])
    pairs_file = 'enriched_pairs.json' if phase=='dev' else 'replica_enriched_pairs.json'
    available = {p['card_sha256'] for p in base.read(DESIGN/'enriched_pairs.json')}
    for p in base.read(DESIGN/pairs_file):
        sid, job = p['target_id'], p['job']
        if sid not in visible or p['collection'] not in ('source-supplements','additional-sources'):
            raise ValueError('Unknown target or source collection')
        folder = blind/AREA/p['collection']
        path = folder/'cards'/f'{job}.json'
        record = base.read(path)
        body = base.read(folder/'requests'/f'{job}.json')
        spec = base.read(folder/'freeze.json')['jobs'][job]
        source = record['source']
        if (base.read(folder/'complete.json')[job] != base.sha(path) or base.sha(path) != p['author_result_sha256']
                or record['reason'] is not None or record['model'] != body['model'] or body['model'] != 'gpt-6.2-astra'
                or source != p['source_id'] or source != spec['source'] or source not in allowed or source in excluded
                or base.digest(body) != record['request'] or record['request'] != spec['request']):
            raise ValueError('Historical skill lineage changed')
        sub = json.loads(body['input'][0]['content'])['historical_record']['historical_submission']
        if screen.matches(dict(id=source,question=sub['question'],context=sub.get('Background from the construction problem source',''),
                prediction=''.join(x['text'] for x in sub['prediction_lines']),
                answer='\n'.join(sub['Official exam reference answer for the current problem']))):
            raise ValueError('Historical skill source overlaps a target family')
        receipts = [f for f in (folder/'responses'/job).glob('*.json') if base.sha(f) == record['receipt']]
        raw, = receipts
        response = base.read(raw)['response']
        content = ''.join(p['text'] for item in response['output'] if item.get('type')=='message'
                          for p in item['content'] if p.get('type')=='output_text')
        if (response['model'] != record['model'] or response['status'] != 'completed'
                or base.checker.parse_json(content)['skills'] != record['skills']):
            raise ValueError('Expert output differs from the original response')
        chosen, = [c for c in record['skills'] if c['source_error'] == p['source_error']]
        card = {k:chosen[k] for k in ('title','text')}
        if base.digest(card) != p['card_sha256'] or p['card_sha256'] not in available:
            raise ValueError('Changed supplemental skill')
        materials.setdefault(sid,{})[base.digest(card)] = card
        roots.setdefault(sid,set()).add(p['root'])
    return materials, roots


def historical_examples(results):
    blind = results/'english_blind_verifier'
    examples = {}
    for signature, spec in base.read(DESIGN/'worked_examples.json').items():
        collection, job = spec['collection'], spec['job']
        if collection == 'expert_skill_trial':
            path = blind/collection/'writer_inputs'/f'{job}.json'
            record = base.read(path)
            authored, = base.read(blind/collection/'banks.json')[job]['expert']['skills']
        else:
            if collection not in ('source-supplements', 'additional-sources'):
                raise ValueError('Unknown historical collection')
            folder = blind/AREA/collection
            path = folder/'requests'/f'{job}.json'
            record = json.loads(base.read(path)['input'][0]['content'])
            item, = [x for x in base.read(folder/'cards'/f'{job}.json')['skills']
                     if x['source_error']==spec['source_error']]
            authored = {k:item[k] for k in ('title','text')}
        error = record['historical_record']['historical_audit']['key_errors'][spec['source_error']-1]
        if (base.sha(path) != spec['source_request_sha256'] or base.digest(authored) != signature
                or base.digest([error['message'],error['correction']]) != spec['example_sha256']):
            raise ValueError('Historical worked example changed')
        examples[signature] = dict(historical_mistake=error['message'], historical_correction=error['correction'])
    return examples


def verified_operations(results):
    folder = results/'english_blind_verifier'/AREA/'operation-author'
    done = base.read(folder/'complete.json')
    operations = {}
    for review in base.read(DESIGN/'operation_review.json'):
        key = review['skill']
        path = folder/'cards'/f'{key}.json'
        card = base.read(path)
        body = base.read(folder/'requests'/f'{key}.json')
        if (base.sha(path) != review['receipt'] or done[key] != review['receipt']
                or base.digest(body) != card['request'] or card['source'] != key
                or card['model'] != body['model'] or card['model'] != 'gpt-6.2-astra'
                or body['instructions'] != (DESIGN/'operation_author.txt').read_text().strip()
                or body['tools'] or len(body['input']) != 1 or card['reason'] is not None):
            raise ValueError('Changed expert operation')
        source = json.loads(body['input'][0]['content'])
        if base.digest(source)!=key or set(source)!={'title','text'}:
            raise ValueError('Operation author did not receive the original historical skill')
        raw, = [f for f in (folder/'responses'/key).glob('*.json') if base.sha(f)==card['receipt']]
        response = base.read(raw)['response']
        text = ''.join(p['text'] for m in response['output'] if m['type']=='message'
                       for p in m['content'] if p['type']=='output_text')
        if (response['model']!=card['model'] or response['status']!='completed'
                or base.checker.parse_json(text)['skills']!=card['skills']):
            raise ValueError('Original operation response differs')
        operation, = card['skills']
        operations[review['id'],key] = {k:operation[k] for k in ('title','text')}
    return operations


def prepare(results, study, *, register=False):
    phase, version = study.split('-')
    use_claims = version in ('claims','enriched','worked','counterexample') or study in POOLED
    phases = ('pooled',) if study in POOLED else ('dev','replica') if use_claims else ('dev','validation')
    if phase not in phases or not (use_claims or version in ('ledger','inline','sections','quoted')):
        raise ValueError('Unknown study')
    base.cohort.materialize(results)
    original = base.read(base.cohort.REGISTER)['pairs']
    settings = base.read(base.DESIGN / 'protocol.json')
    if version == 'quoted':
        intro = (DESIGN/'sections.txt').read_text().split('Return one JSON object',1)[0]
        prompt = intro + (DESIGN/'quoted_output.txt').read_text().strip()
    else:
        template = {'enriched':'claims','worked':'claims','operations':'applications'}.get(version,version)
        prompt = (DESIGN / f'{template}.txt').read_text().strip()
    dev_pairs = [*original, *settings['additional_pairs']]
    pairs = list(dev_pairs) if phase == 'dev' else validation_pairs(results)
    if phase=='pooled':
        if {p['target_id'] for p in dev_pairs} & {p['target_id'] for p in pairs}:
            raise ValueError('Repeated paper in the pooled cohort')
        pairs = dev_pairs + pairs
    ids = list(dict.fromkeys(p['target_id'] for p in pairs))
    if phase in ('replica','validation') and set(ids) & {p['target_id'] for p in original}:
        raise ValueError('Development question in validation set')
    rows, _ = base.cohort.benchmark(results / 'aligned_old99/evaluation')
    selected = {r['id']:r for r in rows if r['id'] in ids}
    if phase in ('replica','validation'):
        development_ids = {p['target_id'] for p in original}
        screen = base.FamilyScreen([r for r in rows if r['id'] in development_ids])
        if any(screen.matches(row) for row in selected.values()):
            raise ValueError('Possible question-family overlap with development')
    visible = {sid:dict(target_submission={k:selected[sid][k] for k in ('question','context','prediction')})
               for sid in ids}
    cards = base.historical_cards(results, pairs, visible)
    extra_cards, extra_roots = {}, {}
    if use_claims and version!='claims':
        for panel in (('dev','replica') if phase=='pooled' else (phase,)):
            additions, roots = supplemental_cards(results,visible,panel)
            extra_cards.update(additions)
            extra_roots.update(roots)
    examples = historical_examples(results) if version=='worked' or study in POOLED else {}
    operations = verified_operations(results) if version in ('operations','slots') else {}
    layout = 'claims' if use_claims and version!='slots' else version
    requests, designated = {}, {}
    for i, sid in enumerate(ids):
        paired = [p for p in pairs if p['target_id'] == sid]
        jobs = sorted({p['skill_job'] for p in paired})
        designated[sid] = sorted({p['designated_root'] for p in paired} | extra_roots.get(sid,set()))
        if not set(designated[sid]) <= {r['root_id'] for r in selected[sid]['roots']}:
            raise ValueError(f'Unknown active root on {sid}')
        for arm in (base.ARMS if i%2 == 0 else reversed(base.ARMS)):
            sent = [cards[j] for j in jobs] + list(extra_cards.get(sid,{}).values()) if arm == 'skill' else []
            if examples:
                enriched = []
                for card in sent:
                    key = base.digest(card)
                    item = dict(card)
                    if key in examples:
                        item['example_from_another_problem'] = examples[key]
                    if (sid,key) in operations:
                        item['calculation'] = operations.pop((sid,key))
                    enriched.append(item)
                sent = enriched
            requests[sid,arm] = requests_for(layout, settings, prompt,
                                            visible[sid]['target_submission'],sent)
    if operations:
        raise ValueError('Operation assigned to an absent historical skill')
    out = results / 'english_blind_verifier' / AREA / study
    receipt = dict(study=study, order=[list(k) for k in requests],
                   requests=base.digest([[*k,base.digest(v)] for k,v in requests.items()]),
                   designated=base.digest(designated), judge=base.digest(base.judge.contract()),
                   registration=base.sha(DESIGN / (f'{version}_registration.md' if use_claims or version in ('sections','quoted') else 'registration.md')),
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


def cause_validator(body):
    def validate(value):
        causes = value.get('causes')
        if not isinstance(causes,list):
            raise ValueError('Missing independent causes')
        diagnostics = []
        for cause in causes:
            if not isinstance(cause,dict) or 'root' not in cause:
                raise ValueError('Missing root diagnosis')
            effects = cause.get('effects',[])
            if not isinstance(effects,list) or any(not isinstance(e,str) for e in effects):
                raise ValueError('Invalid downstream effects')
            diagnostics.append(cause['root'])
        return base.checker.validate_diagnostics(dict(diagnostics=diagnostics))
    return validate


def passes_gate(results, study):
    blind = results/'english_blind_verifier'
    score = base.read(blind/AREA/study/'readout.json')
    if not score['formal_metrics_released']:
        return False
    six = blind/base.cohort.REGISTER.stem/'protocol'
    eighteen = blind/AREA/'validation-inline'
    panels = [six,eighteen] if study in POOLED else [six if study.startswith('dev-') else eighteen]
    baselines = [base.read(panel/'readout.json')['scores']['pure'] for panel in panels]
    reference = baselines[0]['f1']
    if study in POOLED:
        reference = 2*sum(v['hits'] for v in baselines)/sum(v['gt']+v['locatable'] for v in baselines)
        details = base.read(blind/AREA/study/'scoring/details.json')
        good = [(a,b) for a,b in zip(details['pure'],details['skill']) if not a['failed'] and not b['failed']]
        if not good or base.paired_f1(*zip(*good))['delta_f1_pp'] <= 0:
            return False
    hit = score['designated_hits']
    return (score['paired_f1']['delta_f1_pp'] >= 5 - 1e-10 and len(hit['skill']) > len(hit['pure'])
            and len(score['other_gained_roots']) >= len(score['other_lost_roots'])
            and score['scores']['skill']['f1'] >= reference)


def require_replication_gate(results, study):
    phase, version = study.split('-')
    if study in POOLED:
        for prior in POOLED[:POOLED.index(study)]:
            if passes_gate(results,prior):
                raise ValueError('An earlier pooled method met the development gate')
    if phase == 'replica' and not passes_gate(results,'dev-'+version):
        raise ValueError('Development gain did not meet the registered conditions')
    if study=='dev-enriched' and passes_gate(results,'dev-claims') and passes_gate(results,'replica-claims'):
        raise ValueError('First method already met both development gates')
    if study in ('dev-worked','dev-counterexample','pooled-causes'):
        earlier = ('claims','enriched','worked','counterexample')
        count = {'worked':2,'counterexample':3,'causes':4}[version]
        for prior in earlier[:count]:
            if passes_gate(results,'dev-'+prior) and passes_gate(results,'replica-'+prior):
                raise ValueError('An earlier method already met both development gates')


def reuse_source(root, name):
    if name=='pooled-operations':
        return root/'pooled-applications'
    phase, version = name.split('-')
    ancestors = {'worked':('enriched','claims'), 'enriched':('claims',),
                 'counterexample':('worked','enriched','claims')}
    return next((root/f'{phase}-{v}' for v in ancestors.get(version,())
                 if (root/f'{phase}-{v}'/'readout.json').is_file()), None)


def record_original_targets(results, study):
    phase, version = study.split('-')
    if version not in ('enriched','worked','counterexample'):
        return
    out = results/'english_blind_verifier'/AREA/study
    score = base.read(out/'readout.json')
    original, _, roots = prepare(results,phase+'-claims')
    target = {f'{sid}/{rid}' for sid, ids in roots.items() for rid in ids}
    receipt = dict(readout=base.sha(out/'readout.json'), original_freeze=base.sha(original/'freeze.json'),
                   released=score['formal_metrics_released'])
    if receipt['released']:
        details = base.read(out/'scoring/details.json')
        receipt['hits'] = {arm:sorted({m['root_id'] for row in details[arm] for m in row['matches']} & target)
                           for arm in base.ARMS}
    base.transport.immutable(out/'original_designated.json',receipt)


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

"""Prepare independent passage-level quality tests and compare the frozen pilot outputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from rule_framework import construction_quality as q


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen artifact changed: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp,path)
        except FileExistsError:
            if read(path)!=value:
                raise ValueError(f'Frozen artifact changed: {path}')
    finally:
        temp.unlink(missing_ok=True)


def source_views(root, stage):
    cohort = read(root / 'cohort.json')['items']
    results = {}
    selection = read(root/'selection.json') if (root/'selection.json').is_file() else {}
    for item in cohort:
        sid = item['id']
        path = root / stage / 'items' / sid / 'result.json'
        if not path.is_file():
            continue
        result = read(path)
        if result['state'] != 'ok':
            continue
        pack_path = root / 'sources' / (sid + '.json')
        if sha(pack_path) != item['file_sha256']:
            raise ValueError('Source no longer matches the cohort')
        output = dict(result['output'])
        basis_sha = None
        if selection.get('project_basis') and selection.get('stage') == stage and output['decision'] == 'established':
            basis_path = root/stage/'abstraction'/'items'/sid/'result.json'
            basis = read(basis_path)
            if basis['state'] != 'ok':
                continue
            output['check'] = q.check_from_basis(basis['output'])
            basis_sha = sha(basis_path)
        views = q.candidate_views(read(pack_path)['source'], item['root_id'], item['domain'], item['topic'], output)
        if views is not None:
            results[sid] = dict(views, model_output_sha256=sha(path), abstract_basis_sha256=basis_sha)
    return results


def prepare_transfer(root, stage):
    """Assign the pre-registered source to all three arms; the client never sees labels, arm names or IDs."""
    selection = read(root / 'selection.json')
    if selection['stage'] != stage or selection['build_spec_sha256'] != sha(root / stage / 'spec.json'):
        raise ValueError('No matching locked development selection')
    views = source_views(root, stage)
    freeze(root / 'mini_libraries' / 'development.json', views)
    qa = root / 'quality_qa'
    registry = read(qa / 'sealed_transfer.json')['tasks']
    cohort = read(root / 'cohort.json')['items']
    families = {i['family'] for i in cohort}
    targets = [v['target_family'] for v in registry]
    if len(set(targets)) != len(targets) or not families.isdisjoint(targets):
        raise ValueError('Transfer source families overlap')
    tasks, bindings, boundary = [], {}, []

    def add(mode, origin, target, expected, problem, passage, material):
        key = hashlib.sha256(f'{target}|{origin}|{mode}'.encode()).hexdigest()
        tasks.append(dict(id=key, input=dict(problem=problem, student_answer=passage, historical_material=material)))
        bindings[key] = dict(mode=mode, source=origin, target=target, expected=expected)
        if mode in ('apply', 'self_replay'):
            boundary.append(key)

    for record in registry:
        origin, target = record['source'], record['target']
        dest = read(qa / 'transfer_sources' / (target + '.json'))
        if dest['family'] != record['target_family'] or dest['source']['id'] != target:
            raise ValueError('Transfer target identity changed')
        row = dest['source']
        problem = row['question'] + ('\n' + row['context'] if row['context'] else '')
        passage = '\n'.join(row['prediction'].splitlines()[record['start'] - 1:record['end']])
        if hashlib.sha256(passage.encode()).hexdigest() != record['excerpt_sha256']:
            raise ValueError('Transfer passage changed')
        item = views.get(origin)
        if record['kind'] == 'comparison':
            old = read(qa / 'transfer_sources' / (origin + '.old_case.json'))
            if old['source_ids'] != [origin]:
                raise ValueError('Old case belongs to a different source')
            for arm, material in [('pure', ''), ('old_rag', old['text']), ('new_rag', item['rag'] if item else '')]:
                add(arm, origin, target, record['gold'], problem, passage, material)
        if item:
            add('apply', origin, target, record['gold'], problem, passage, item['skill']['text'])
    dev_gold = {r['id']:r['decision'] for r in read(qa/'sealed_source_judgments.json')['gold'] if r['stage'] == 'dev'}
    replay_gold = {'established':'violation', 'unsupported':'no_violation', 'unresolved':'unresolved'}
    for origin, item in views.items():
        row = read(root / 'sources' / (origin + '.json'))['source']
        problem = row['question'] + ('\n' + row['context'] if row['context'] else '')
        add('self_replay', origin, origin, replay_gold[dev_gold[origin]], problem, row['prediction'], item['skill']['text'])
    tasks.sort(key=lambda t: t['id'])
    freeze(qa/'transfer_binding.json', bindings)
    freeze(root/'transfer'/'spec.json', dict(kind='blind', tasks=tasks, application_ids=sorted(boundary),
           cohort_sha256=sha(root/'cohort.json'), prompt=q.PASSAGE_PROMPT, application_prompt=q.APPLICATION_PROMPT,
           schema=q.BLIND, max_tokens=8192))


def prepare_boundary(root):
    """Project the locked holdout outputs before opening the external synthetic test cases."""
    methods = source_views(root, 'hold')
    freeze(root/'mini_libraries'/'hold.json', methods)
    qa = root/'quality_qa'
    registered = read(qa/'sealed_boundary.json')['items']
    tasks, binding = [], []
    for row in registered:
        material = methods.get(row['source'])
        binding.append(dict(id=row['id'], source=row['source'], expected=row['expected'], covered=bool(material)))
        if material:
            tasks.append(dict(id=row['id'], input=dict(problem=row['problem'], student_answer=row['student_answer'],
                              historical_material=material['skill']['text'])))
    freeze(qa/'boundary_binding.json', binding)
    freeze(root/'boundary'/'spec.json', dict(kind='blind', tasks=sorted(tasks, key=lambda v:v['id']),
           cohort_sha256=sha(root/'cohort.json'), prompt=q.APPLICATION_PROMPT, schema=q.BLIND, max_tokens=8192))


def source_scores(root, stage, split):
    gold = read(root/'quality_qa'/'sealed_source_judgments.json')['gold']
    records = []
    for item in gold:
        if item['stage'] != split:
            continue
        if stage == 'frozen':
            pack = read(root / 'sources' / (item['id'] + '.json'))
            if pack['old']['semantic_audit']['status'] != 'error_found':
                raise ValueError('Baseline allegation not found')
            actual = 'established'
        else:
            result = read(root/stage/'items'/item['id']/'result.json')
            actual = result['output']['decision'] if result['state'] == 'ok' else result['state']
        records.append(dict(id=item['id'], gold=item['decision'], observed=actual))
    return dict(n=len(records), exact=sum(r['gold'] == r['observed'] for r in records),
                cross_table={k:dict(Counter(r['observed'] for r in records if r['gold'] == k))
                             for k in sorted({r['gold'] for r in records})}, items=records)


def transfer_scores(root):
    bindings = read(root/'quality_qa'/'transfer_binding.json')
    records = []
    for key, binding in bindings.items():
        folder = root/'transfer'/'items'/key
        result = read(folder/'result.json')
        delivery = read(folder/'delivery.json')
        actual = result['output']['decision'] if result['state'] == 'ok' else result['state']
        records.append(dict(binding, key=key, observed=actual, delivered=delivery['delivered'],
                            offered_tokens=delivery['offered_tokens'], over_budget=delivery['over_budget']))
    by_mode = {}
    for mode in sorted({r['mode'] for r in records}):
        group = [r for r in records if r['mode'] == mode]
        exact = sum(r['observed'] == r['expected'] or (r['expected'] == 'no_violation' and
                    r['observed'] in ('not_applicable','consistent')) for r in group)
        by_mode[mode] = dict(n=len(group), exact=exact,
             over_budget=sum(r['over_budget'] for r in group), delivered=sum(r['delivered'] for r in group),
             cross_table={g:dict(Counter(r['observed'] for r in group if r['expected'] == g))
                          for g in sorted({r['expected'] for r in group})})
    by_arm = {m:{r['target']:r for r in records if r['mode'] == m} for m in ('pure', 'old_rag', 'new_rag')}
    if not (by_arm['pure'].keys() == by_arm['old_rag'].keys() == by_arm['new_rag'].keys()):
        raise ValueError('Incomplete paired comparison')
    paired = [k for k in by_arm['pure'] if by_arm['old_rag'][k]['delivered'] and by_arm['new_rag'][k]['delivered']]
    both_delivered = {m:dict(n=len(paired), exact=sum(by_arm[m][k]['observed'] == by_arm[m][k]['expected'] for k in paired))
                      for m in by_arm}
    return dict(by_mode=by_mode, both_cases_delivered=both_delivered, items=records)


def export_native(root, stage):
    """Make isolated, retrieval-loadable views using the original domain/topic taxonomy."""
    from copy import deepcopy
    from rule_framework import review_fields
    from rule_framework.flat_skill_rag import FlatMemory, TreeMemory

    views = source_views(root, stage)
    out = root/'mini_libraries'/('dev' if stage != 'hold' else 'validation')
    taxa = deepcopy(read(root/'taxonomy.json'))
    topics = {(d['name'], t['name']):t for d in taxa['domains'] for t in d['topics']}
    cases, skills, bindings = [], [], {}
    for sid, view in views.items():
        pack = read(root/'sources'/(sid+'.json'))
        origin = root/stage/'abstraction/items'/sid/'result.json'
        result = read(origin)['output']
        check = q.check_from_basis(result)
        title = result['operation'].replace('_', ' ')
        cases.append(dict(id='case_'+sid, kind='case', title=pack['source']['question'][:160],
                          text=view['rag'], source_ids=[sid]))
        skills.append(dict(id='skill_'+sid, kind='skill', title=title, text=view['skill']['text'], source_ids=[sid]))
        leaf = view['tree_leaf']
        rule_id = 'rule_'+sid
        topic = topics[(leaf['domain'], leaf['topic'])]
        root_id = pack['root']['id']
        error = next(e for e in pack['old']['semantic_audit']['key_errors'] if e['id'] == root_id)
        topic.setdefault('rules', []).append(dict(rule_id=rule_id, title=title, summary=result['invariant'],
                              trigger=check['when'], check_logic=leaf['text'], error_type=error['type']))
        bindings[rule_id] = dict(source=sid, root=root_id, basis_sha256=sha(origin),
                                 case_id=cases[-1]['id'], skill_id=skills[-1]['id'])
    for domain in taxa['domains']:
        domain['topics'] = [t for t in domain['topics'] if t.get('rules')]
    taxa['domains'] = [d for d in taxa['domains'] if d['topics']]
    taxa['metadata'] = dict(rule_schema=review_fields.SCHEMA, pilot_only=True)
    memory = TreeMemory(taxa)
    if (set(memory.corpus.leaves) != set(bindings) or len(FlatMemory(skills).docs) != len(views)
            or len(FlatMemory(cases).docs) != len(views)):
        raise ValueError('The three native loaders disagree with the vetted source set')
    for name, obj in [('cases',cases),('skills',skills),('catalog',taxa),('source_roots',bindings)]:
        freeze(out/(name+'.json'),obj)
    return dict(sources=len(views), taxonomy_sha256=sha(root/'taxonomy.json'),
                files={name:sha(out/(name+'.json')) for name in ('cases','skills','catalog','source_roots')})


def admission_scores(root, stage, agreement, labels):
    """Score the same root before and after looking for independent supporting evidence."""
    records = []
    for item in labels:
        sid = item['id']
        source = read(root/stage/'items'/sid/'result.json')
        provisional = source['state']=='ok' and source['output']['decision']=='established'
        witness, supported = None, False
        if provisional:
            dest = root/agreement/'items'/sid
            result = read(dest/'result.json')
            if result['state']=='ok':
                public = json.loads(read(dest/'request.json')['messages'][1]['content'])['public_derivation']
                supported = q.confirmed_by_both(result['output'], public)
                witness = dict(decision=result['output']['decision'],
                               lines=[public[i-1][1] for i in result['output']['evidence_lines']])
        records.append(dict(id=sid,gold=item['decision'],first_decision=source['state'] if source['state']!='ok'
                            else source['output']['decision'],provisional=provisional,
                            independently_supported=supported,witness=witness))
    columns = {}
    for key in ('provisional','independently_supported'):
        kept = [r for r in records if r[key]]
        columns[key] = dict(admitted=len(kept),confirmed=sum(r['gold']=='established' for r in kept),
                            unsupported=sum(r['gold']=='unsupported' for r in kept),
                            unresolved=sum(r['gold']=='unresolved' for r in kept))
    return dict(sources=len(records),reviewed=dict(Counter(i['gold'] for i in records)),comparisons=columns,items=records)


def admission_report(root):
    qa = root/'quality_qa'
    primary = read(qa/'sealed_source_judgments.json')['gold']
    later = read(qa/'sealed_confirmation_judgments.json')
    if later['cohort_sha256']!=sha(root/'confirmation_cohort.json'):
        raise ValueError('Independent review belongs to a different confirmation set')
    splits = {}
    for name, stage, match, labels in [
        ('development','dev_e','agreement',[r for r in primary if r['stage']=='dev']),
        ('original_holdout','hold','agreement',[r for r in primary if r['stage']=='hold']),
        ('fresh_confirmation','confirmation','confirm_agreement',later['gold'])]:
        splits[name] = admission_scores(root, stage, match, labels)
    replay = read(qa/'repair_results.json')
    admitted = [r['id'] for r in splits['development']['items'] if r['independently_supported']
                and replay['source'].get(r['id'],{}).get('passed')]
    accepted = read(root/'mini_libraries/replay_passed.json')
    freeze(root/'mini_libraries/pilot_eligible.json',{sid:accepted[sid] for sid in admitted})
    inputs = root.parent/'full_reference_units/construction/inputs.json'
    originals = {r['id']:r for r in read(inputs)}
    contrasts = []
    for pair in read(qa/'sealed_repair_contrasts.json')['pairs']:
        row = originals[pair['id']]
        passage = '\n'.join(row['prediction'].splitlines()[pair['start']-1:pair['end']])
        if (passage != pair['original'] or row['question'] != pair['question']
                or row['context'] != pair['public_context']):
            raise ValueError('The registered comparison is not the original 30B passage')
        contrasts.append(dict(source=row['id'],start=pair['start'],end=pair['end'],sha256=pair['original_sha256']))
    stages = ['boundary','repair','agreement','repair_validation','confirmation','confirm_agreement']
    calls = {s:sum(1 for _ in (root/s).rglob('raw.json')) for s in stages}
    release = read(root/'finish_trial/release.json')
    if (release['gauges']!={'running':0, 'waiting':0} or release['owned_gpu_pids']
            or release['port_listeners'] or release['session_workers']):
        raise ValueError('The final GPU service has not been released')
    return dict(splits=splits,pilot_eligible=admitted,replay_sha256=sha(qa/'repair_results.json'),calls=calls,
                contrast_originals=dict(input_sha256=sha(inputs),passages=contrasts),
                study_inputs={name:sha(qa/name) for name in ('sealed_source_judgments.json',
                              'sealed_confirmation_judgments.json','sealed_transfer.json','sealed_repair_contrasts.json')},
                release_sha256=sha(root/'finish_trial/release.json'),human_gold=False)


def final_report(root):
    selection = read(root/'selection.json')
    release = read(root/'postselect'/'release.json')
    if (release['gauges'] != {'running':0, 'waiting':0} or release['owned_gpu_pids']
            or release['port_listeners'] or release['session_workers']):
        raise ValueError('Bundle service release not verified')
    source = {}
    for split, stages in [('dev', ('frozen', 'dev_a', 'dev_b', 'dev_c', 'dev_d', 'dev_e')),
                          ('hold', ('frozen', 'hold'))]:
        source[split] = {}
        for stage in stages:
            scores = source_scores(root, stage, split)
            views = source_views(root, stage) if stage != 'frozen' else None
            scores['projected_candidates'] = list(views) if views is not None else None
            source[split][stage] = scores
    boundary = []
    for record in read(root/'quality_qa'/'boundary_binding.json'):
        if record['covered']:
            result = read(root/'boundary'/'items'/record['id']/'result.json')
            actual = result['output']['decision'] if result['state'] == 'ok' else result['state']
        else:
            actual = 'uncovered'
        boundary.append(dict(record, observed=actual))
    calls = {}
    for stage in ('dev_a','dev_b','dev_c','dev_d','dev_e','hold','transfer','boundary'):
        folder = root/stage
        raw_count = sum(1 for _ in folder.rglob('raw.json'))
        reuse = sum(1 for _ in folder.rglob('reuse.json'))
        calls[stage] = dict(requests=raw_count-reuse, saved_responses=raw_count, reused_stage_responses=reuse)
    native = {s:export_native(root, s) for s in (selection['stage'], 'hold')}
    return dict(selection=selection, native_libraries=native, source=source, transfer=transfer_scores(root), boundary=boundary,
                requests=calls, release_sha256=sha(root/'postselect'/'release.json'))


def audit_requests(root):
    """Replay every saved response, including exact-request reuse, without starting inference."""
    from transformers import AutoTokenizer
    from rule_framework import verifier_english
    from scripts import gpt_oss_harmony_transport as transport
    from scripts import run_construction_quality_pilot as pilot
    from scripts.run_qwen30b_step_checks import validate_effective_input
    names = ('dev_a','dev_b','dev_c','dev_d','dev_e','transfer','hold','boundary','repair','agreement',
             'repair_validation','confirmation','confirm_agreement')
    tokenizer = AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    stages = {}
    for stage in names:
        counts = Counter()
        for raw_path in sorted((root/stage).rglob('raw.json')):
            parent = raw_path.parent
            result, raw, body = [read(parent/name) for name in ('result.json','raw.json','request.json')]
            if (sha(raw_path)!=result['raw_sha256'] or sha(parent/'request.json')!=result['request_sha256']
                    or raw['model']!=pilot.MODEL or body['reasoning_effort']!='medium'):
                raise ValueError(f'Changed request, response or model at {parent}')
            visible = validate_effective_input(raw, tokenizer, pilot.DATE)
            rendered = tokenizer.decode(raw['prompt_token_ids'],skip_special_tokens=False)
            verifier_english.verify_visible_users(rendered,body['messages'])
            if visible!=result['visible'] or body['messages'][0]['content'] not in rendered.split('<|start|>user<|message|>',1)[0]:
                raise ValueError(f'Actual prompt differs at {parent}')
            if result['state']=='ok':
                decoded = transport.decode_response(raw,model=pilot.MODEL,max_tokens=body['max_tokens'],native_tools=None)
                if json.loads(decoded['content'])!=result['output']:
                    raise ValueError(f'Published model content differs at {parent}')
            counts[result['state']] += 1
            counts['reused' if (parent/'reuse.json').is_file() else 'requests'] += 1
        stages[stage]=dict(counts)
    return dict(stages=stages,model=pilot.MODEL,reasoning='medium',effective_date=pilot.DATE,
                requests=sum(s.get('requests',0) for s in stages.values()),
                reused=sum(s.get('reused',0) for s in stages.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['transfer','score','transfer-score','final-report','audit-requests'])
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', nargs='?', default='hold')
    parser.add_argument('--split', choices=['dev','hold'], default='dev')
    args = parser.parse_args()
    if args.action == 'audit-requests':
        freeze(args.root/'quality_qa'/'request_replay.json',audit_requests(args.root))
    elif args.action == 'final-report':
        freeze(args.root/'quality_qa'/'results.json', final_report(args.root))
        if (args.root/'finish_trial/summary.json').is_file():
            freeze(args.root/'quality_qa'/'admission_results.json',admission_report(args.root))
    elif args.action == 'transfer':
        prepare_transfer(args.root, args.stage)
    elif args.action == 'transfer-score':
        print(json.dumps(transfer_scores(args.root), indent=2))
    else:
        print(json.dumps(source_scores(args.root, args.stage, args.split), indent=2))


if __name__ == '__main__':
    main()

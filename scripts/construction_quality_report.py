"""Prepare independent passage-level quality tests and compare the frozen pilot outputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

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
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def source_views(root, stage):
    cohort = read(root / 'cohort.json')['items']
    results = {}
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
        views = q.candidate_views(read(pack_path)['source'], item['root_id'], item['domain'], item['topic'],
                                  result['output'])
        if views is not None:
            results[sid] = dict(views, model_output_sha256=sha(path))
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
    for origin, item in views.items():
        row = read(root / 'sources' / (origin + '.json'))['source']
        problem = row['question'] + ('\n' + row['context'] if row['context'] else '')
        add('self_replay', origin, origin, 'violation', problem, row['prediction'], item['skill']['text'])
    tasks.sort(key=lambda t: t['id'])
    freeze(qa/'transfer_binding.json', bindings)
    freeze(root/'transfer'/'spec.json', dict(kind='blind', tasks=tasks, application_ids=sorted(boundary),
           cohort_sha256=sha(root/'cohort.json'), prompt=q.PASSAGE_PROMPT, application_prompt=q.APPLICATION_PROMPT,
           schema=q.BLIND, max_tokens=8192))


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
        by_mode[mode] = dict(n=len(group), exact=sum(r['observed'] == r['expected'] for r in group),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['transfer', 'score', 'transfer-score'])
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', nargs='?', default='hold')
    parser.add_argument('--split', choices=['dev','hold'], default='dev')
    args = parser.parse_args()
    if args.action == 'transfer':
        prepare_transfer(args.root, args.stage)
    elif args.action == 'transfer-score':
        print(json.dumps(transfer_scores(args.root), indent=2))
    else:
        print(json.dumps(source_scores(args.root, args.stage, args.split), indent=2))


if __name__ == '__main__':
    main()

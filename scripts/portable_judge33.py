"""Portable driver distributed as reproduce.py by scripts.package_local_judge33."""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path

from frozen import lines, runbook, entail
from frozen.utils import digest, require

ROOT = Path(__file__).resolve().parent


def read(path):
    return path.read_text(encoding='utf8')


def data(name):
    return json.loads(read(ROOT / name))


def load(custom=False):
    for relative, sha in data('manifest.json').items():
        if custom and relative in ('panel.json', 'verdicts.json', 'summary.json', 'prompt_digests.json',
                                   'exploration.json', 'proofs.json', 'fallback.json'):
            continue
        path = ROOT / relative
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, 'Changed release file: '+relative)
    plan = data('protocol.json')
    bench = data('bench.json')
    rows, cards = bench['labels'], bench['supplements']
    require(digest(rows)==plan['rows'] and digest(cards)==plan['cards'], 'Changed benchmark')
    if custom:
        return rows, None, cards, plan
    publications = data('panel.json')
    require(digest(publications)==plan['panel'], 'Changed panel')
    require(runbook.schedule(rows, publications, cards) == plan['schedule'], 'Changed requests')
    requests = [[k,sha] for k,_,_,_,sha in alternate(rows,publications,cards)]
    require(requests==data('exploratory_protocol.json')['schedule'], 'Changed criterion requests')
    return rows, publications, cards, plan


def alternate(rows, panel, cards):
    for k in sorted(panel['jobs'],key=lambda k:digest([runbook.SEED,k])):
        spec=panel['jobs'][k]
        row=rows[spec['i']-1]
        msg=entail.messages(row,spec,cards[row['id']])
        yield k,'entailment',row,msg,digest([row['id'],msg])


def validate(row, spec, cards, v):
    if cards is None:
        return lines.validate(row,v)
    return entail.validate(row,spec,cards[row['id']],v)


def unpack(rows, panel, raw, cards=None):
    require(set(raw) == set(panel['jobs']), 'Incomplete ballots')
    return {k: (runbook.fallback(v['failure']) if set(v) == {'failure'} else
                validate(rows[panel['jobs'][k]['i']-1],panel['jobs'][k],cards,v)) for k,v in raw.items()}


def close(x, y):
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(close(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(close(u, v) for u, v in zip(x, y))
    return math.isclose(x, y, rel_tol=0., abs_tol=1e-12) if isinstance(x, float) else x == y


def table(grades):
    for name, g in grades.items():
        for arm, totals in g['totals'].items():
            scores = totals['all_published']
            eligible = name!='fallback' and arm not in g['release']['groups_for_review']
            print(f"{name:10s} {arm:12s} {totals['hits']:3d}/{totals['published']:3d}"
                  f"   P {scores['precision']:7.2%}   R {scores['recall']:7.2%}   F1 {scores['f1']:7.2%}"
                  + ('' if eligible else '  [diagnostic only]'))


def replay(rows, panel, cards, plan, statistics):
    summary = data('summary.json')
    ballots = data('verdicts.json')
    values = {name: unpack(rows, panel, entries) for name, entries in ballots.items()}
    require(digest({k: values[k] for k in runbook.METHODS}) == summary['local'], 'Machine decisions differ')
    require(digest({k: ballots[k] for k in ('judge1', 'judge2')}) == summary['references'], 'Reference drift')
    if statistics:
        from frozen.analysis import analyze, exploration
        grades, numbers = analyze(rows, panel, values, plan)
        require(close(numbers, summary['outcomes']), 'Paired statistics differ')
        require(close(exploration(rows, panel, values, plan), summary['exploratory']), 'Secondary results differ')
        for name, result in numbers.items():
            print(name, {k: v['rate'] for k, v in result['scores'].items()}, result['gates'])
    else:
        grades = {name: runbook.grade(rows, panel, ds) for name, ds in values.items()}
    require(digest(grades) == summary['results_sha256'], 'Per-paper decisions or matches differ')
    extra = data('exploration.json')
    proofs = unpack(rows,panel,data('proofs.json'),cards)
    require(digest(proofs)==extra['answers'], 'Proposition judgments differ')
    grades['entailment'] = runbook.grade(rows,panel,proofs)
    require(digest(grades['entailment'])==extra['grades'], 'Exploratory grades differ')
    backup = data('fallback.json')
    merged, deferred = runbook.combine(proofs,values['detailed'])
    grades['fallback'] = runbook.grade(rows,panel,merged)
    require(digest(grades['fallback'])==backup['grades'] and deferred==backup['deferred'],
            'Secondary fallback grades differ')
    if statistics:
        from frozen.fallback import paired
        refs = {k: values[k] for k in ('judge1','judge2')}
        require(close(paired(rows,panel,plan,refs,values['detailed'],proofs),backup), 'Fallback drift')
        for base in runbook.METHODS:
            _, results = analyze(rows,panel,dict(values, base=values[base], detailed=proofs),plan)
            for result in results.values():
                for field in ('scores','comparisons','relative','release'):
                    result[field]={k.replace('detailed','entailment').replace('base',base):v
                                   for k,v in result[field].items()}
                del result['replace_supported']
            require(close(results,extra['compared_to'][base]), 'Exploratory statistics differ')
    table(grades)
    print('Verified', sum(len(v) for g in grades.values() for v in g['details'].values()), 'paper scores.')


def custom_panel(rows, src):
    """The checker supplies one entry per paper. No input gold or verdict keys accepted."""
    by_id = {a['id']: a for a in src}
    require(len(src) == len(by_id) == len(rows) and set(by_id) == {r['id'] for r in rows},
            'Need exactly one submission per paper, including empty diagnostic lists')
    jobs, groups = {}, []
    for i, row in enumerate(rows, 1):
        submission = by_id[row['id']]
        require(set(submission) == {'id', 'diagnostics'} and isinstance(submission['diagnostics'], list),
                'Expected id and diagnostics')
        keys = []
        for d in submission['diagnostics']:
            require(set(d) == {'message', 'quote'} and isinstance(d['quote'], str)
                    and isinstance(d['message'], str) and d['message'].strip(), 'Expected message and quote')
            entry = dict(i=i, diagnosis=d)
            k = digest([row['id'], runbook.messages(row, entry)])
            jobs[k] = dict(entry, base=k)
            keys.append(k)
        groups.append(dict(i=i, arm='submission', status='complete', failed=False, keys=keys))
    return dict(groups=groups, jobs=jobs)


def request(port, tokenizer, model, msg, expected, row, spec, cards, *, validator=None):
    from frozen import inference, codec
    timeout = model['limits']['request_timeout_seconds']
    body = {k: model[k] for k in ('model', 'temperature', 'top_p', 'reasoning_effort', 'max_tokens')}
    body.update(messages=msg, stream=False, return_token_ids=True)
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type':'application/json'})
        resp = conn.getresponse()
        require(resp.status == 200, f'Local service returned HTTP {resp.status}')
        raw = json.load(resp)
    finally:
        conn.close()
    receipt = inference.validate_effective_input(raw, tokenizer, model['fixed_harmony_date'])
    if expected is not None:
        require(receipt['sha256'] == expected, 'Local prompt tokens differ from the study')
    text = tokenizer.decode(raw['prompt_token_ids'], skip_special_tokens=False)
    usage = raw['usage']
    limit = model['max_tokens']
    require(raw['model'] == model['model'] and all(x['content'] in text for x in msg)
            and usage['prompt_tokens'] == receipt['token_count']
            and 0 < usage['completion_tokens'] <= limit
            and usage['prompt_tokens'] + limit <= model['limits']['context_window']
            and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], 'Invalid receipt')
    try:
        content = inference.decode_response(raw, model=model['model'], max_tokens=limit, native_tools=None)['content']
    except ValueError as exc:
        if raw['choices'][0]['finish_reason'] != 'length' and str(exc) not in (
                'Incomplete model output', 'No authoritative final/tool termination',
                'Incomplete Harmony message', 'Missing final message'):
            raise
        return dict(failure=str(exc)), receipt
    try:
        verdict = codec.parse_json(content)
        if validator is None:
            validate(row, spec, cards, verdict)
        else:
            validator(verdict)
    except (ValueError, KeyError, TypeError) as exc:
        verdict = dict(failure=type(exc).__name__+': '+str(exc))
    return verdict, receipt


def load_tokenizer(weights):
    import importlib.metadata
    runtime = data('runtime.json')
    for name, version in runtime['versions'].items():
        require(importlib.metadata.version(name) == version, 'Different inference library: '+name)
    for name, expected in runtime['weights'].items():
        path = weights / name
        require(path.stat().st_size == expected['bytes'], 'Different model file: '+name)
        sha = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(2**23), b''):
                sha.update(block)
        require(sha.hexdigest()==expected['sha256'], 'Changed model file: '+name)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(weights.resolve(strict=True)), local_files_only=True)


def infer(args, rows, panel, cards, plan):
    import fcntl
    tokenizer = load_tokenizer(args.weights)
    if args.submissions:
        panel = custom_panel(rows, json.loads(read(args.submissions)))
        runbook.ARMS = ('submission',)
    frozen = {} if args.submissions else data('prompt_digests.json')
    methods = runbook.METHODS if args.method == 'both' else (args.method,)
    ratings = {m:{} for m in methods}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = digest([plan, panel, methods, digest(data('manifest.json'))])
        identity = args.out/'binding.txt'
        if not identity.exists():
            identity.write_text(binding)
        require(read(identity) == binding, 'Use a different output directory for this run')

        def cached(k, row, msg, sha, rubric):
            path = args.out/(sha+'.json')
            if not path.exists():
                verdict, receipt = request(args.port, tokenizer, plan['model'], msg,
                                           None if args.submissions else frozen[sha], row, panel['jobs'][k],
                                           rubric)
                record = dict(binding=binding, request=sha, effective_input=receipt, verdict=verdict)
                path.with_suffix('.tmp').write_text(json.dumps(record), encoding='utf8')
                path.with_suffix('.tmp').replace(path)
            record = json.loads(read(path))
            require(record['binding'] == binding and record['request'] == sha, 'Changed cached result')
            return record['verdict']

        alt = args.method in ('entailment', 'fallback')
        jobs = alternate if alt else runbook.jobs
        for k, method, row, msg, sha in jobs(rows, panel, cards):
            if method not in methods and args.method != 'fallback':
                continue
            ratings[args.method if alt else method][k] = cached(k, row, msg, sha, cards if alt else None)
        values = {m: unpack(rows, panel, ds, cards if alt else None) for m, ds in ratings.items()}
        if args.method == 'fallback':
            first = values['fallback']
            backup = {}
            for k, method, row, msg, sha in runbook.jobs(rows, panel, cards):
                if method!='detailed' or first[k]['location_status']!='content_failure':
                    continue
                v = cached(k, row, msg, sha, None)
                backup[k] = runbook.fallback(v['failure']) if 'failure' in v else lines.validate(row,v)
            values['fallback'], deferred = runbook.combine(first, backup)
            print('Exploratory only. First-round failures retained:', len(deferred))
            (args.out/'first_pass.json').write_text(json.dumps(runbook.grade(rows,panel,first)),encoding='utf8')
        grades = {m: runbook.grade(rows, panel, ds) for m, ds in values.items()}
        table(grades)
        (args.out/'scores.json').write_text(json.dumps(grades, ensure_ascii=False), encoding='utf8')
        if not args.submissions and args.method!='fallback':
            baseline = data('verdicts.json')
            if alt:
                baseline['entailment'] = data('proofs.json')
            changes = {m: sum(raw != baseline[m][k] for k, raw in ds.items()) for m, ds in ratings.items()}
            print('Changed full responses (including reasons)', changes)
            if args.method == 'both':
                from frozen.analysis import analyze
                values.update({m: unpack(rows, panel, baseline[m]) for m in ('judge1', 'judge2')})
                _, stats = analyze(rows, panel, values, plan)
                (args.out/'comparison.json').write_text(json.dumps(stats), encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest='action')
    replay_args = commands.add_parser('replay')
    replay_args.add_argument('--statistics', action='store_true')
    local = commands.add_parser('local')
    local.add_argument('--weights', type=Path, required=True)
    local.add_argument('--port', type=int, default=18253)
    local.add_argument('--method', choices=('base', 'detailed', 'both', 'entailment', 'fallback'), default='both')
    local.add_argument('--out', type=Path, required=True)
    local.add_argument('--submissions', type=Path)
    args = p.parse_args()
    rows, panel, cards, plan = load(args.action == 'local' and args.submissions is not None)
    if args.action == 'replay':
        replay(rows, panel, cards, plan, args.statistics)
    else:
        infer(args, rows, panel, cards, plan)


if __name__ == '__main__':
    main()

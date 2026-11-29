"""Run a frozen construction-quality pilot on a separate node14 service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path

import httpx
from rule_framework import construction_quality as quality
from rule_framework.construction_arithmetic import receipts

from rule_framework import verifier_english
from scripts import gpt_oss_harmony_transport as transport
from scripts import run_corrected_extraction as extraction
from scripts import run_gpt_oss_selfcheck as requests
from scripts import serve_frozen_bm25 as node
from scripts.reference_review_pool import replica_service
from scripts.run_qwen30b_step_checks import validate_effective_input

vr, final, require = node.vr, node.host.final, node.require
ROOT = node.host.HOT / 'results/qwen30b_step_verifier/english_blind_verifier/construction_quality_pilot'
MODEL = final.base.r.EXPECTED_MODEL
DATE = '2026-11-07'
GPU, PORT = 7, 18337


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def construction_input(pack):
    row, root = pack['source'], pack['root']
    return dict(problem=row['question'], public_context=row['context'],
                student_answer_lines=list(enumerate(row['prediction'].splitlines(), 1)),
                construction_reference=extraction.reference_fields(row['official_reference']),
                claim_to_test={k: root[k] for k in ('message', 'line_start', 'line_end')})


def bodies(config):
    cohort = vr.read(ROOT / 'cohort.json')
    require(config['cohort_sha256'] == vr.sha(ROOT / 'cohort.json'), 'Cohort changed')
    kind = config['kind']
    if kind == 'build':
        positions = [r for r in cohort['items'] if r['stage'] == config['split']]
        require(positions and config['split'] in ('dev', 'hold'), 'Unknown cohort split')
        cases = {}
        for item in positions:
            path = ROOT / 'sources' / (item['id'] + '.json')
            require(vr.sha(path) == item['file_sha256'], 'Frozen source changed')
            pack = vr.read(path)
            require(pack['source']['id'] == item['id'] and pack['root']['id'] == item['root_id'],
                    'Source or root mismatch')
            cases[item['id']] = construction_input(pack)
    elif kind == 'blind':
        cases = {}
        for item in config['tasks']:
            data = item['input']
            require(set(data) == {'problem', 'student_answer', 'historical_material'}, 'Unexpected blind fields')
            require(re.fullmatch(r'[0-9a-f]{64}', item['id']) and item['id'] not in cases, 'Invalid or duplicate blind item')
            require(all(isinstance(v, str) for v in data.values()), 'Blind fields must be text')
            cases[item['id']] = data
    else:
        raise ValueError('Unknown job kind')
    if config.get('application_ids'):
        require(kind == 'blind' and set(config['application_ids']).issubset(cases), 'Unknown application task')
    return cases


def make_body(prompt, data, schema, limit):
    messages = [dict(role='system', content=prompt), dict(role='user', content=compact(data))]
    requests.assert_no_control_tokens(messages)
    body = requests.request_body(MODEL, messages, limit, backend='vllm')
    body.pop('stream_options')
    body.update(stream=False, return_token_ids=True, reasoning_effort='medium', structured_outputs={'json': schema})
    return body


def reconstruction_input(data):
    return dict(problem=data['problem'], public_context=data['public_context'],
                student_answer_lines=data['student_answer_lines'],
                highlighted_lines={k: data['claim_to_test'][k] for k in ('line_start', 'line_end')})


class MissingResponse(Exception):
    pass


def one(folder, job, client, service, tokenizer, kind, stop):
    key, body = job
    dest = folder / 'items' / key
    dest.mkdir(parents=True, exist_ok=True)
    final.immutable(dest / 'request.json', body)
    if not (dest / 'raw.json').exists():
        if not service:
            raise MissingResponse
        require(not stop.exists(), 'Stop requested')
        response = client.post(service + '/chat/completions', json=body, timeout=1200)
        response.raise_for_status()
        final.immutable(dest / 'raw.json', response.json())
    raw = vr.read(dest / 'raw.json')
    receipt = validate_effective_input(raw, tokenizer, DATE)
    rendered = tokenizer.decode(raw['prompt_token_ids'], skip_special_tokens=False)
    verifier_english.verify_visible_users(rendered, body['messages'])
    require(body['messages'][0]['content'] in rendered.split('<|start|>user<|message|>', 1)[0], 'System prompt changed')
    require(raw['model'] == MODEL, 'Unexpected model')
    try:
        decoded = transport.decode_response(raw, model=MODEL, max_tokens=body['max_tokens'], native_tools=None)
        data = json.loads(decoded['content'])
        if kind in ('reconstruct', 'facts', 'verdict', 'method'):
            quality.validate_stage(data, kind)
        else:
            quality.validate(data, kind)
        record = dict(state='ok', output=data)
    except (ValueError, RuntimeError) as exc:
        record = dict(state='content_failure', error=str(exc)[:500])
    final.immutable(dest / 'result.json', dict(record, source_key=key, visible=receipt,
                    request_sha256=vr.sha(dest / 'request.json'), raw_sha256=vr.sha(dest / 'raw.json')))
    return record['state']


def checked_source(folder, key, data, client, url, tokenizer, config, stop):
    limit = config['max_tokens']
    traces = {}

    def stage(name, payload, schema, kind):
        dest = folder / name
        body = make_body(config[name + '_prompt'], payload, schema, limit)
        one(dest, (key, body), client, url, tokenizer, kind, stop)
        path = dest / 'items' / key / 'result.json'
        traces[name] = vr.sha(path)
        return vr.read(path)

    facts = stage('facts', reconstruction_input(data), quality.FACTS, 'facts')
    output = None
    if facts['state'] == 'ok':
        numbers = receipts(facts['output']['arithmetic'])
        inputs = dict(data, independent_review=facts['output'], numeric_evaluations=numbers)
        verdict = stage('verdict', inputs, quality.VERDICT, 'verdict')
        if verdict['state'] == 'ok':
            review = verdict['output']
            normalized = {'confirmed':'established', 'rejected':'unsupported', 'indeterminate':'unresolved'}
            output = dict(decision=normalized[review['verdict']], source_check=review['evidence'], check=None)
            if review['verdict'] == 'confirmed':
                method_data = dict(problem=data['problem'], public_context=data['public_context'],
                                   student_answer_lines=data['student_answer_lines'], verified_finding=review['evidence'])
                method = stage('method', method_data, quality.METHOD, 'method')
                if method['state'] == 'ok':
                    methods = method['output']['methods']
                    output['check'] = methods[0] if methods else None
                else:
                    output = None
    record = dict(state='upstream_failure', source_key=key, phase_receipts=traces)
    if output is not None:
        quality.validate(output, 'build')
        record.update(state='ok', output=output)
    final.immutable(folder/'items'/key/'result.json', record)


def blind_jobs(folder, cases, config, tokenizer):
    representatives, duplicates, requests_by_key = {}, {}, {}
    application = set(config.get('application_ids', []))
    for key, data in cases.items():
        material = data['historical_material']
        count = len(tokenizer.encode(material, add_special_tokens=False)) if material else 0
        visible = dict(data, historical_material=material if count <= 8192 else '')
        prompt = config['application_prompt'] if key in application else config['prompt']
        body = make_body(prompt, visible, config['schema'], config['max_tokens'])
        digest = vr.digest(body)
        final.immutable(folder/'items'/key/'delivery.json', dict(offered_tokens=count,
                        delivered=bool(visible['historical_material']), over_budget=count > 8192))
        if digest in representatives:
            duplicates[key] = representatives[digest]
        else:
            representatives[digest] = key
            requests_by_key[key] = body
    return requests_by_key, duplicates


def run(folder):
    node.node()
    config = vr.read(folder / 'spec.json')
    two_pass = 'independent_prompt' in config
    expected = (quality.CONDITIONAL_BUILD if two_pass else quality.BUILD) if config['kind'] == 'build' else quality.BLIND
    require(config['schema'] == expected, 'Unexpected response schema')
    cases = bodies(config)
    signature = vr.sha(folder / 'spec.json')
    limit = config['max_tokens']
    stop = folder / 'STOP'
    with final.base.r.run_lock(folder / 'active.lock'):
        manifest_path = folder / 'manifest.json'
        header = dict(configuration_sha256=signature, model=MODEL, fixed_date=DATE, gpu=GPU, port=PORT)
        if manifest_path.exists() and 'requests' in vr.read(manifest_path):
            require(not two_pass and config['kind'] == 'build', 'Unexpected request manifest')
            manifest = dict(header, requests={k: vr.digest(make_body(config['prompt'], v, expected, limit))
                                               for k, v in cases.items()})
        else:
            manifest = dict(header, inputs={k: vr.digest(v) for k, v in cases.items()})
        final.immutable(manifest_path, manifest)
        if (folder / 'summary.json').is_file():
            require(vr.read(folder / 'summary.json')['configuration_sha256'] == signature
                    and all((folder/'items'/k/'result.json').is_file() for k in cases), 'Incomplete frozen results')
            return
        require(not stop.exists(), 'Stop requested')
        final.base.runtime.wait_detached(folder, signature)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)

        blind, duplicates = blind_jobs(folder, cases, config, tokenizer) if config['kind'] == 'blind' else ({}, {})

        def process(key, client, url):
            if config['kind'] == 'blind':
                one(folder, (key, blind[key]), client, url, tokenizer, 'blind', stop)
                return
            data = cases[key]
            if 'facts_prompt' in config:
                checked_source(folder, key, data, client, url, tokenizer, config, stop)
                return
            if two_pass:
                basis_folder = folder / 'reconstruction'
                body = make_body(config['independent_prompt'], reconstruction_input(data), quality.RECONSTRUCTION, limit)
                state = one(basis_folder, (key, body), client, url, tokenizer, 'reconstruct', stop)
                basis_path = basis_folder / 'items' / key / 'result.json'
                if state != 'ok':
                    final.immutable(folder/'items'/key/'result.json', dict(state='upstream_failure', source_key=key,
                                    reconstruction_sha256=vr.sha(basis_path)))
                    return
                data = dict(data, independent_reconstruction=vr.read(basis_path)['output'])
            body = make_body(config['prompt'], data, config['schema'], limit)
            one(folder, (key, body), client, url, tokenizer, config['kind'], stop)

        def offline(key):
            try:
                process(key, None, '')
            except MissingResponse:
                return key
            return None

        with httpx.Client(trust_env=False) as client, ThreadPoolExecutor(max_workers=4) as pool:
            pending = [k for k in pool.map(offline, [key for key in cases if key not in duplicates]) if k is not None]
            if pending:
                with replica_service(folder, GPU, PORT, stop, signature, DATE) as url:
                    list(pool.map(lambda k: process(k, client, url), pending))
        for key, canonical in duplicates.items():
            result_path = folder/'items'/canonical/'result.json'
            result = vr.read(result_path)
            final.immutable(folder/'items'/key/'result.json', dict(result, source_key=key,
                            reused_from=canonical, canonical_result_sha256=vr.sha(result_path)))
        states = [vr.read(folder / 'items' / k / 'result.json')['state'] for k in cases]
        final.immutable(folder / 'summary.json', dict(total=len(states), valid=states.count('ok'),
                        upstream_failures=states.count('upstream_failure'), content_failures=states.count('content_failure'),
                        configuration_sha256=signature))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'confirm'])
    parser.add_argument('round', choices=['dev_a', 'dev_b', 'dev_c', 'hold', 'transfer'])
    args = parser.parse_args()
    folder = ROOT / args.round
    if args.action == 'confirm':
        node.confirm(folder, vr.sha(folder / 'spec.json'))
    else:
        run(folder)


if __name__ == '__main__':
    main()

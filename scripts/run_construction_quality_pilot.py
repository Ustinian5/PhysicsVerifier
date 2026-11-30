"""Run a frozen construction-quality pilot on a separate node14 service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import contextmanager
import json
import os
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
        if config['split'] == 'confirm':
            require(config['confirmation_sha256'] == vr.sha(ROOT/'confirmation_cohort.json'), 'Confirmation set changed')
            cohort = vr.read(ROOT/'confirmation_cohort.json')
        positions = [r for r in cohort['items'] if r['stage'] == config['split']]
        require(positions and config['split'] in ('dev','hold','confirm'), 'Unknown cohort split')
        cases = {}
        for item in positions:
            path = ROOT / 'sources' / (item['id'] + '.json')
            require(vr.sha(path) == item['file_sha256'], 'Frozen source changed')
            pack = vr.read(path)
            require(pack['source']['id'] == item['id'] and pack['root']['id'] == item['root_id'],
                    'Source or root mismatch')
            cases[item['id']] = construction_input(pack)
    elif kind in ('agreement','repair'):
        from scripts import construction_quality_replay as replay
        cases = {item['id']:item['input'] for item in config['tasks']}
        require(len(cases)==len(config['tasks']), 'Duplicate source')
        if kind == 'agreement':
            stages = config['source_stages'] if 'source_stages' in config else None
            require(stages in (['dev_e','hold'], ['confirmation']), 'Unregistered agreement stage')
            require(config['tasks'] == replay.agreement_tasks(ROOT, stages), 'Agreement evidence changed')
        else:
            require(set(cases).issubset({v['id'] for v in cohort['items'] if v['stage']=='dev'}), 'Not a development source')
            require(all(set(v)=={'historical_problem','public_context','student_answer_lines','construction_reference',
                        'verified_finding','failed_method','application_on_this_historical_answer'} for v in cases.values()),
                    'Unexpected repair input')
            replay.prepare(ROOT)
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
        if callable(kind):
            kind(data)
        elif kind == 'agreement':
            quality.confirmed_by_both(data, json.loads(body['messages'][1]['content'])['public_derivation'])
        elif kind in ('reconstruct', 'facts', 'verdict', 'grounded_verdict', 'method', 'abstraction'):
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
        if config.get('reuse_development') and config['split'] == 'dev':
            prior_stage = config.get('reuse_from', 'dev_c')
            require(prior_stage in ('dev_c', 'dev_d'), 'Invalid source for exact request reuse')
            prior = ROOT/prior_stage/name/'items'/key
            here = dest/'items'/key
            if (prior/'raw.json').is_file() and not (here/'raw.json').exists() and vr.read(prior/'request.json') == body:
                prior_result = vr.read(prior/'result.json')
                require(prior_result['request_sha256'] == vr.sha(prior/'request.json')
                        and prior_result['raw_sha256'] == vr.sha(prior/'raw.json'), 'Source response changed')
                here.mkdir(parents=True, exist_ok=True)
                final.immutable(here/'reuse.json', dict(source=str(prior), raw_sha256=prior_result['raw_sha256']))
                os.link(prior/'raw.json', here/'raw.json')
        one(dest, (key, body), client, url, tokenizer, kind, stop)
        path = dest / 'items' / key / 'result.json'
        traces[name] = vr.sha(path)
        return vr.read(path)

    facts = stage('facts', reconstruction_input(data), quality.FACTS, 'facts')
    output = None
    if facts['state'] == 'ok':
        numbers = receipts(facts['output']['arithmetic'], equations=config.get('evaluate_equalities', False))
        inputs = dict(data, independent_review=facts['output'], numeric_evaluations=numbers)
        if config.get('grounded_verdict'):
            verdict = stage('verdict', inputs, quality.GROUNDED_VERDICT, 'grounded_verdict')
        else:
            verdict = stage('verdict', inputs, quality.VERDICT, 'verdict')
        if verdict['state'] == 'ok':
            review = verdict['output']
            decision = review['verdict']
            if config.get('grounded_verdict') and decision == 'confirmed':
                if review['basis'] == 'missing_deliverable':
                    quote = ' '.join((review['public_requirement'] or '').split())
                    public = ' '.join((data['problem'] + ' ' + data['public_context']).split())
                    if not quote or quote not in public:
                        decision = 'indeterminate'
                        traces['binding'] = 'Missing verbatim public requirement'
                elif review['basis'] != 'contradiction':
                    decision = 'indeterminate'
                    traces['binding'] = 'No demonstrated basis for confirmation'
            normalized = {'confirmed':'established', 'rejected':'unsupported', 'indeterminate':'unresolved'}
            output = dict(decision=normalized[decision], source_check=review['evidence'], check=None)
            if decision == 'confirmed':
                method_data = dict(problem=data['problem'], public_context=data['public_context'],
                                   student_answer_lines=data['student_answer_lines'], verified_finding=review['evidence'])
                if config.get('finding_only'):
                    method_data = dict(verified_finding=review['evidence'])
                if 'abstraction_prompt' in config:
                    masked = quality.mask_case_values(review['evidence'])
                    basis = stage('abstraction', dict(verified_finding=masked), quality.ABSTRACTION, 'abstraction')
                    method_data = dict(transfer_basis=basis['output']) if basis['state'] == 'ok' else None
                if method_data is None:
                    output = None
                elif config.get('project_basis'):
                    output['check'] = quality.check_from_basis(method_data['transfer_basis'])
                else:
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


def run(folder, *, shared=None):
    node.node()
    config = vr.read(folder / 'spec.json')
    two_pass = 'independent_prompt' in config
    expected = {'build':quality.CONDITIONAL_BUILD if two_pass else quality.BUILD, 'blind':quality.BLIND,
                'agreement':quality.AGREEMENT, 'repair':quality.METHOD}[config['kind']]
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
        if shared is None:
            final.base.runtime.wait_detached(folder, signature)
        else:
            proof = shared['proof']
            require(proof['stages'].get(folder.name) == signature, 'Bundle input changed')
            accepted = folder/'bundle_acceptance.json'
            if accepted.exists():
                prior = vr.read(accepted)
                require(prior['bundle_config_sha256']==proof['bundle_config_sha256'] and
                        prior['stages'].get(folder.name)==signature, 'Previous bundle or input changed')
            else:
                final.immutable(accepted, proof)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(node.host.HOT / 'models/gpt-oss-120b', local_files_only=True)

        blind, duplicates = blind_jobs(folder, cases, config, tokenizer) if config['kind'] == 'blind' else ({}, {})

        def process(key, client, url):
            if config['kind'] == 'blind':
                one(folder, (key, blind[key]), client, url, tokenizer, 'blind', stop)
                return
            data = cases[key]
            if config['kind'] in ('agreement','repair'):
                body = make_body(config['prompt'], data, expected, limit)
                one(folder, (key,body), client, url, tokenizer, 'method' if config['kind']=='repair' else 'agreement', stop)
                return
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
                if shared is None:
                    with replica_service(folder, GPU, PORT, stop, signature, DATE) as url:
                        list(pool.map(lambda k: process(k, client, url), pending))
                else:
                    url = shared['service']()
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


@contextmanager
def bundled_service(folder, signature):
    connection = folder/'disconnect_acceptance.json'
    final.immutable(folder/'connections'/(vr.sha(connection)+'.json'),vr.read(connection))
    with ExitStack() as stack:
        url = None
        def service():
            nonlocal url
            require(not (folder/'STOP').exists(), 'Bundle stop requested')
            if url is None:
                url = stack.enter_context(replica_service(folder, GPU, PORT, folder/'STOP', signature, DATE))
            return url
        yield service


def post_selection(folder):
    """Run two already frozen, independent tests on one GPU, releasing it after the last request."""
    node.node()
    selection = vr.read(ROOT/'selection.json')
    stage = selection['stage']
    dev = vr.read(ROOT/stage/'spec.json')
    held = vr.read(ROOT/'hold/spec.json')
    require(held == dict(dev, split='hold', project_basis=selection['project_basis']) and dev['split'] == 'dev',
            'Holdout protocol differs')
    stages = {name: vr.sha(ROOT/name/'spec.json') for name in ('transfer', 'hold')}
    spec = dict(stages=stages, selection_sha256=vr.sha(ROOT/'selection.json'), gpu=GPU, port=PORT,
                boundary_fixture_sha256=vr.sha(ROOT/'quality_qa/sealed_boundary.json'),
                boundary_prompt_sha256=vr.digest(quality.APPLICATION_PROMPT))
    folder.mkdir(parents=True, exist_ok=True)
    final.immutable(folder/'spec.json', spec)
    signature = vr.sha(folder/'spec.json')
    with final.base.r.run_lock(folder/'active.lock'):
        if (folder/'summary.json').exists():
            return
        final.base.runtime.wait_detached(folder, signature)
        proof = dict(stages=stages, bundle_config_sha256=signature,
                     disconnect_sha256=vr.sha(folder/'disconnect_acceptance.json'))
        with bundled_service(folder, signature) as service:
            for name in stages:
                require(not (folder/'STOP').exists(), 'Bundle stop requested')
                run(ROOT/name, shared=dict(proof=proof, service=service))
            from scripts.construction_quality_report import prepare_boundary
            prepare_boundary(ROOT)
            bound = dict(stages, boundary=vr.sha(ROOT/'boundary/spec.json'))
            run(ROOT/'boundary', shared=dict(proof=dict(proof,stages=bound),service=service))
        final.immutable(folder/'summary.json', dict(proof=proof,
                        stage_summaries={name:vr.sha(ROOT/name/'summary.json') for name in (*stages, 'boundary')}))


def finish_trial(folder):
    from scripts import construction_quality_replay as replay
    from scripts.construction_quality_report import prepare_boundary
    node.node()
    prepare_boundary(ROOT)
    replay.prepare(ROOT)
    replay.prepare_agreement(ROOT,'agreement',['dev_e','hold'])
    confirmation = dict(vr.read(ROOT/'hold/spec.json'),split='confirm',confirmation_sha256=vr.sha(ROOT/'confirmation_cohort.json'))
    final.immutable(ROOT/'confirmation/spec.json',confirmation)
    known = {k:vr.sha(ROOT/k/'spec.json') for k in ('boundary','repair','agreement','confirmation')}
    prereg = dict(stages=known, selection_sha256=vr.sha(ROOT/'selection.json'),
                  contrast_sha256=vr.sha(ROOT/'quality_qa/sealed_repair_contrasts.json'),
                  original_tasks_sha256=vr.sha(ROOT/'transfer/spec.json'),
                  application_prompt_sha256=vr.digest(quality.APPLICATION_PROMPT),
                  passage_prompt_sha256=vr.digest(quality.PASSAGE_PROMPT),
                  admission='Each method must detect its source error, reject the out-of-scope passage, accept both fresh originals and flag both edited counterparts.',
                  confirmation='Frozen public and reference passes; a same-error witness in the independent public derivation is necessary for admission.')
    folder.mkdir(parents=True,exist_ok=True)
    final.immutable(folder/'spec.json',prereg)
    signature = vr.sha(folder/'spec.json')
    with final.base.r.run_lock(folder/'active.lock'):
        if (folder/'summary.json').exists():
            return
        final.base.runtime.wait_detached(folder,signature)
        proof = dict(bundle_config_sha256=signature,disconnect_sha256=vr.sha(folder/'disconnect_acceptance.json'))
        signatures = dict(known)
        with bundled_service(folder,signature) as service:
            for name in ('boundary','repair','agreement','repair_validation','confirmation','confirm_agreement'):
                require(not (folder/'STOP').exists(),'Bundle stop requested')
                if name == 'repair_validation':
                    replay.prepare_validation(ROOT)
                if name == 'confirm_agreement':
                    replay.prepare_agreement(ROOT,name,['confirmation'])
                signatures[name] = vr.sha(ROOT/name/'spec.json')
                run(ROOT/name,shared=dict(proof=dict(proof,stages=dict(signatures)),service=service))
        replay.acceptance(ROOT)
        final.immutable(folder/'summary.json',dict(proof=proof,stages=signatures,
                        stage_summaries={k:vr.sha(ROOT/k/'summary.json') for k in signatures}))
        previous = ROOT/'postselect'
        if not (previous/'summary.json').exists():
            prior = vr.read(previous/'spec.json')
            require(prior['boundary_fixture_sha256']==vr.sha(ROOT/'quality_qa/sealed_boundary.json') and
                    prior['boundary_prompt_sha256']==vr.digest(quality.APPLICATION_PROMPT),'Boundary test changed')
            final.immutable(previous/'summary.json',dict(stages=prior['stages'],boundary_execution=vr.sha(folder/'summary.json'),
                            stage_summaries={k:vr.sha(ROOT/k/'summary.json') for k in (*prior['stages'],'boundary')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'confirm'])
    parser.add_argument('round', choices=['dev_a','dev_b','dev_c','dev_d','dev_e','hold','transfer','postselect','finish_trial'])
    args = parser.parse_args()
    folder = ROOT / args.round
    if args.action == 'confirm':
        node.confirm(folder, vr.sha(folder / 'spec.json'))
    elif args.round == 'postselect':
        post_selection(folder)
    elif args.round == 'finish_trial':
        finish_trial(folder)
    else:
        run(folder)


if __name__ == '__main__':
    main()

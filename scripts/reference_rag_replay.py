"""Run a released RAG arm with the native checker and replay identical archived requests."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import full_reference_evaluation as paired
from scripts import run_aligned_step_evaluation as step
from scripts import step_check_format

vr, require, base = step.vr, step.require, step.base
ARM = 'case_rag'
PREFIXES = paired.step_prefixes
CONDITIONS = (
    'protocol', 'api_base', 'model', 'model_files', 'fixed_harmony_date', 'online_reference_visible',
    'controls', 'sample_ids', 'cohort', 'limits', 'budget_limits', 'query_max_tokens', 'prompt_profile',
    'pure_prompt', 'check_prompt', 'prepare_instruction', 'reference_token_cap', 'max_items', 'tree_branches',
    'step_match_judge', 'step_benchmark', 'judge_location_policy', 'judge_release_policy', 'reuse_pure',
)


def bind_arm(out, previous, cases, receipt):
    require(vr.sha(previous/'plan.json') == paired.STEP_PLAN, 'Different benchmark release')
    old = vr.read(previous/'plan.json')['configuration']
    cfg = {k:old[k] for k in CONDITIONS}
    require(not cfg['online_reference_visible'] and cfg['judge_location_policy'] == 'lines_once'
            and len(cfg['controls']) == 6 and len(cfg['sample_ids']) == 99, 'Different blind test')
    for name, source in [('inputs', previous/'inputs.json'), ('cases', cases)]:
        paired.link_frozen(out/(name+'.json'), source)
    cfg.update(arms=['pure', ARM], prepare_arms=[ARM], planned_checks=99, human_gold=False,
               inputs_sha256=vr.sha(out/'inputs.json'), cases_sha256=vr.sha(cases),
               parent_step_plan_sha256=paired.STEP_PLAN, rag_source_acceptance_sha256=vr.sha(receipt))
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    paired.final.immutable(out/'plan.json', plan)
    PREFIXES(out, previous, plan)
    return plan


def input_body(kwargs):
    require(not kwargs.get('force_tool'), 'Unexpected forced tool in a blind CHECK')
    body = base.r.request_body(kwargs['model'], kwargs['messages'], kwargs['max_tokens'],
                               kwargs.get('backend', 'vllm'), kwargs.get('native_tools'))
    body.update(stream=False, return_token_ids=True, reasoning_effort='medium')
    body.pop('stream_options', None)
    return body


@contextmanager
def recorded_transport(out, archive, *, strict):
    """Play an identical HTTP response through the actual Harmony decoder and accounting."""
    send = base.runtime.transport.chat_response

    def dispatch(client, **kwargs):
        relative = Path(kwargs['request_path']).relative_to(out)
        require(relative.parts[:2] in (('controls', ARM), ('formal', ARM))
                and relative.parent.name in ('turn_02', 'turn_03'), 'Unexpected RAG inference stage')
        source = archive/relative.parent
        body = input_body(kwargs)
        path = source/'request.json'
        if path.is_file():
            old = vr.read(path)
            require(old['request_sha256'] == base.r.sha256_value(old['request']), 'Archived request changed')
        if not path.is_file() or old['request'] != body:
            require(not strict, f'No byte-equivalent archived request for {relative}')
            return send(client, **kwargs)
        raw, response = source/'response.sse', vr.read(source/'response.json')
        require(response['http_status'] == 200 and response['raw_sse_sha256'] == vr.sha(raw)
                and vr.read(raw)['model'] == body['model'] == base.r.EXPECTED_MODEL, 'Archived response mismatch')

        def deliver(request):
            require(json.loads(request.content) == body, 'Generated HTTP request differs from archive')
            return httpx.Response(200, content=raw.read_bytes())

        with httpx.Client(transport=httpx.MockTransport(deliver), trust_env=False) as offline:
            target = Path(kwargs['response_path'])
            try:
                decoded = send(offline, **kwargs)
            finally:
                if target.is_file():
                    saved = vr.read(target)
                    saved['elapsed_seconds'] = response['elapsed_seconds']
                    base.r.write_json(target, saved)
            decoded['elapsed_seconds'] = response['elapsed_seconds']
        return decoded

    with patch.object(base.runtime.transport, 'chat_response', dispatch):
        yield


def confirm_response(out, archive, row, phase, value, strict):
    dest = base.path_for(out, phase, ARM, row).parent
    src = base.path_for(archive, phase, ARM, row).parent
    matches = {}
    for req in sorted(dest.glob('turn_*/request.json')):
        origin = src/req.parent.name
        if (origin/'request.json').exists() and vr.read(origin/'request.json') == vr.read(req):
            require(vr.sha(req.parent/'response.sse') == vr.sha(origin/'response.sse'),
                    'An identical CHECK did not reuse its recorded response')
            matches[req.parent.name] = vr.sha(origin/'response.sse')
        elif strict:
            raise ValueError(f'Changed CHECK in {req}')
    if strict:
        require({p.parent.name for p in src.glob('turn_*/request.json')} == set(matches),
                'Different number of CHECK requests')
        original = vr.read(src/'result.json')
        # The historical decoder amendment kept its raw response and saved the
        # accepted result separately. Honor exactly its published receipt.
        correction = archive/'check_format_case_release.json'
        if correction.exists():
            receipt = vr.read(correction)
            if (phase, ARM, row['id']) == ('formal', receipt['group'], receipt['id']):
                original = vr.read(archive/receipt['replay_result'])
        control_release = archive/'check_format_protocol.json'
        if phase == 'controls' and control_release.is_file():
            receipt = vr.read(control_release)
            amended = archive/receipt['replay_result']
            if amended.relative_to(archive/'check_format_replay') == src.relative_to(archive)/'result.json':
                require(vr.sha(amended) == receipt['retained_files'][receipt['replay_result']],
                        'Changed approved control replay')
                original = vr.read(amended)
        for key in ('id', 'status', 'checker_status', 'diagnostics', 'failure_stage', 'protocol_audit'):
            require(original.get(key) == value.get(key), f'Different replayed {key} in {dest}')
        for key in ('model_requests', 'input_tokens', 'output_token_limit_reserved', 'read_rule_ids'):
            require(original['trace'].get(key) == value['trace'].get(key), f'Different accounting for {key}')
    return matches


def run_checks(out, plan, tokenizer, client, archive, *, strict):
    c = plan['configuration']
    rows = [r for r in vr.read(out/'inputs.json') if r['id'] in c['sample_ids']]
    require([r['id'] for r in rows] == c['sample_ids'] and len(rows) == 99, 'Different formal population')
    memory = base.p.FlatMemory(vr.read(out/'cases.json'))
    records = []
    with step.a.configured(out, tokenizer), recorded_transport(out, archive, strict=strict), \
            step_check_format.checks(out, dict(phase=None, group=None, id=None), None):
        for phase, items in [('controls', c['controls']), ('formal', rows)]:
            for row in items:
                require(not (out/'STOP').exists(), 'STOP requested')
                value = step.check_published(out, row, phase, ARM, memory, plan, tokenizer, client)
                step.verify_blind_delivery(out, phase, row, ARM, memory, tokenizer, value)
                if phase == 'controls':
                    require(base.runtime.healthy_result(value) and value['protocol_audit']['passed'],
                            'Original engineering control failed: '+row['id'])
                matches = confirm_response(out, archive, row, phase, value, strict)
                path = base.path_for(out, phase, ARM, row)
                records.append(dict(phase=phase, id=row['id'], result_sha256=vr.sha(path),
                                    check_turns=len(list(path.parent.glob('turn_*/request.json'))),
                                    identical_archived_raw=matches))
                vr.atomic(out/'rag_progress.json', dict(phase=phase, completed=len(records), id=row['id']))
            if phase == 'controls':
                paired.final.immutable(out/'rag_controls.json', dict(passed=True, scope='RAG only',
                    configuration_sha256=plan['configuration_sha256'], checks=records.copy()))
    turns = sum(r['check_turns'] for r in records)
    hits = sum(len(r['identical_archived_raw']) for r in records)
    receipt = dict(configuration_sha256=plan['configuration_sha256'], source=str(archive),
                   controls=6, formal=len(rows), check_turns=turns, reused_raw=hits,
                   changed_check_turns=turns-hits, records=records)
    paired.final.immutable(out/'rag_check_replay.json', receipt)
    return receipt

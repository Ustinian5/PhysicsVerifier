"""Compare two material budgets on the released full-reference RAG step benchmark."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from scripts import resume_aligned_step_evaluation as recovery
from scripts import run_reference_rag_priority as prior

replay, step, judge = prior.replay, prior.replay.step, prior.judge
base, node, vr = replay.base, prior.workflow.node, prior.vr
require, write, ARM = prior.require, prior.write, prior.ARM
SOURCE = prior.EARLY
OUT = SOURCE.with_name('step_full_reference_rag_context')
SOURCE_PLAN = '7f56d9dde4d6e5605644a8b11387178790a1e64319c2bf4a855427f7a1c6089b'
SOURCE_SCORE = '3406b9be446f52b14f0c79f561401cc77688ace0ee53c0d72d091b91fe5cf546'


def bind():
    require(vr.sha(SOURCE/'plan.json') == SOURCE_PLAN and vr.sha(SOURCE/'paired_comparison.json') == SOURCE_SCORE,
            'Different full-reference RAG release')
    old = vr.read(SOURCE/'plan.json')['configuration']
    require(old['model']['model'] == base.r.EXPECTED_MODEL and old['reference_token_cap'] == 8192
            and old['max_items'] == 6 and old['prepare_arms'] == [ARM]
            and old['online_reference_visible'] is False, 'Unexpected baseline conditions')
    for name in ('cases', 'inputs'):
        path = SOURCE/(name+'.json')
        require(vr.sha(path) == old[name+'_sha256'], 'Changed frozen '+name)
        replay.paired.link_frozen(OUT/path.name, path)
    source_acceptance = prior.WORK/'libraries/rag_source_acceptance.json'
    require(vr.sha(source_acceptance) == old['rag_source_acceptance_sha256']
            and vr.read(source_acceptance)['cases_sha256'] == old['cases_sha256'], 'RAG release changed')
    cfg = dict(old, reference_token_cap=None, material_policy='whole BM25 top six within model context after output reserve',
               source_plan_sha256=SOURCE_PLAN, source_score_sha256=SOURCE_SCORE,
               source_checks_sha256=vr.sha(SOURCE/'rag_check_replay.json'))
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    write(OUT/'plan.json', plan)
    replay.PREFIXES(OUT, prior.HISTORY, plan)
    return plan


def cohort(cfg):
    accepted = set(cfg['sample_ids'])
    rows = [row for row in vr.read(OUT/'inputs.json') if row['id'] in accepted]
    require(len(rows) == len(accepted) == 99 and [r['id'] for r in rows] == cfg['sample_ids'],
            'Different formal population')
    return rows


def preview(plan, rows, memory, tokenizer):
    """Bind all new messages to the previous rankings before looking at new diagnoses."""
    cfg = plan['configuration']
    limits = cfg['limits']
    old_records = {r['id']: r for r in vr.read(SOURCE/'rag_check_replay.json')['records'] if r['phase']=='formal'}
    require(set(old_records) == set(cfg['sample_ids']), 'Missing archived formal check')
    records = {}
    def count(messages):
        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    for row in rows:
        sid = row['id']
        path = base.path_for(SOURCE, 'formal', ARM, row)
        require(vr.sha(path) == old_records[sid]['result_sha256'], 'Archival check changed')
        original = vr.read(path.with_name('reference_packet.json'))['packet']
        if vr.read(path).get('failure_stage') == 'prepare':
            require(original['retrieval']['status'] == 'not_executed_prepare_failure', 'Unexpected query failure')
            records[sid] = dict(query_failed=True)
            continue
        queries = base.query(OUT, row, plan, tokenizer, None)['queries']
        packet = base.p.reference_packet(row, ARM, queries, memory, count, english=True)
        old, new = original['retrieval'], packet['retrieval']
        require(new['ranked'] == old['ranked'] and new['query'] == old['query'], 'BM25 ranking changed')
        ranked = [item['id'] for item in new['ranked']]
        body = vr.read(path.parent/'turn_02/request.json')['request']
        require(body['messages'] == original['messages'], 'Archived CHECK and recorded delivery differ')
        previous_raw = vr.read(path.parent/'turn_02/response.sse')
        # Account for the service's fixed Harmony system header using this exact archived request.
        input_tokens = previous_raw['usage']['prompt_tokens'] + count(packet['messages']) - count(original['messages'])
        require(input_tokens + limits['output_tokens_per_sample'] <= limits['context_window'],
                'Full CHECK would exceed the served context')
        records[sid] = dict(query_failed=False, ranked=ranked, old=old['provided_complete_ids'],
                            new=new['provided_complete_ids'], input_tokens=input_tokens,
                            material_tokens=new['reference_tokens'], messages_sha256=vr.digest(packet['messages']))
    receipt = dict(configuration_sha256=plan['configuration_sha256'], records=records)
    write(OUT/'delivery_plan.json', receipt)
    return records


def delivery(records, key):
    valid = [r for r in records.values() if not r['query_failed']]
    return dict(formal=len(records), retrieved=len(valid), query_failures=len(records)-len(valid),
                candidates=sum(len(r['ranked']) for r in valid), supplied=sum(len(r[key]) for r in valid),
                top1=sum(r['ranked'][0] in r[key] for r in valid), all_six=sum(len(r[key])==6 for r in valid),
                any_material=sum(bool(r[key]) for r in valid))


def retain_query_failure(row, plan, *, out=OUT):
    """Republish only this arm's status from its unchanged raw PREPARE."""
    receipt = recovery.inspect_preparation(out, row, plan)
    folder = out/'queries'/vr.digest(row['id'])[:24]
    write(folder/recovery.FAILURE, receipt)
    value = recovery.failure_result(out, row, ARM, plan, receipt)
    path = base.path_for(out, 'formal', ARM, row)
    write(path.with_name('reference_packet.json'), dict(configuration_sha256=plan['configuration_sha256'],
          input_sha256=vr.digest(row), preparation_failure_sha256=vr.sha(folder/recovery.FAILURE),
          packet=dict(references=[], retrieval=dict(status='not_executed_prepare_failure',
                                                     provided_complete_ids=[], reference_tokens=0))))
    write(path, value)
    base.runtime.audit_result(value)
    return value


def retained_invalid_diagnosis(path, plan):
    """Keep an already failed CHECK when its recorded final fails the original schema identically."""
    value = vr.read(path)
    require(value['configuration_sha256'] == plan['configuration_sha256'] and value['status'] == 'failed'
            and value['diagnostics'] == [] and not (path.parent/'turn_03').exists(), 'Not a failed initial CHECK')
    base.runtime.audit_result(value)
    folder = path.parent/'turn_02'
    raw = folder/'response.sse'
    response = vr.read(folder/'response.json')
    last = value['trace']['response_evidence'][-1]
    require(last['raw_sse_path'] == str(raw) and last['raw_sse_sha256'] == response['raw_sse_sha256'] == vr.sha(raw)
            and response['http_status'] == 200 and not response.get('error') and response['finish_reasons'] == ['stop']
            and response['model_ids'] == [base.r.EXPECTED_MODEL], 'CHECK response is incomplete or unbound')
    decoded = base.r.parse_json(response['content'])
    try:
        base.r.validate_diagnostics(decoded)
    except ValueError as exc:
        require(value['failure_reason'] == 'ValueError: '+str(exc), 'Original schema failure did not replay')
        write(path.with_name('schema_failure.json'), dict(reason=value['failure_reason'], result_sha256=vr.sha(path),
              raw_sha256=vr.sha(raw), published_diagnoses=0, additional_calls=0))
        return value
    raise ValueError('A valid diagnosis cannot be recorded as a schema failure')


def checks(plan, rows, memory, tokenizer, client, expected, *, out=OUT, source=SOURCE, phase='formal'):
    trace = {}
    with step.a.configured(out, tokenizer), replay.recorded_transport(out, source, strict=False), \
            replay.step_check_format.checks(out, dict(phase=None, group=None, id=None), None):
        for row in rows:
            sid = row['id']
            require(not (out/'STOP').exists(), 'STOP requested')
            path = base.path_for(out, phase, ARM, row)
            item = expected[sid]
            if item['query_failed']:
                require(phase == 'formal', 'A fixed engineering control has no query')
                value = retain_query_failure(row, plan, out=out)
            else:
                try:
                    value = step.check_published(out, row, phase, ARM, memory, plan, tokenizer, client)
                except ValueError:
                    if phase != 'formal' or not path.is_file():
                        raise
                    value = retained_invalid_diagnosis(path, plan)
                here = path.parent/'turn_02'
                sent = vr.read(here/'request.json')['request']
                old = vr.read(base.path_for(source, phase, ARM, row).parent/'turn_02/request.json')['request']
                require(dict(sent, messages=old['messages']) == old and vr.digest(sent['messages']) == item['messages_sha256'],
                        'CHECK differs from the frozen packet or sampling contract')
                raw = vr.read(here/'response.sse')
                require(raw['usage']['prompt_tokens'] == item['input_tokens'] == len(raw['prompt_token_ids']),
                        'Token count differs from the actual served CHECK')
            step.verify_blind_delivery(out, phase, row, ARM, memory, tokenizer, value)
            if phase == 'controls':
                require(base.runtime.healthy_result(value) and value['protocol_audit']['passed'],
                        'Fixed RAG engineering control failed: '+sid)
            matches = replay.confirm_response(out, source, row, phase, value, strict=False)
            trace[sid] = dict(result_sha256=vr.sha(path), reused=len(matches),
                              turns=len(list(path.parent.glob('turn_*/request.json'))))
            vr.atomic(out/'progress.json', dict(stage='checks' if phase == 'formal' else phase,
                      completed=len(trace), total=len(rows), id=sid))
    if phase == 'controls':
        require(len(trace) == 6, 'Incomplete control population')
        write(out/'controls_acceptance.json', dict(passed=True, configuration_sha256=plan['configuration_sha256'],
                                                  delivery_plan_sha256=vr.sha(out/'delivery_plan.json'), checks=trace))
    else:
        write(out/'checks.json', trace)
    return trace


def publish(records):
    before = prior.amended.replay_step(SOURCE, include_details=True)
    after = prior.amended.replay_step(OUT, include_details=True)
    left, right = before.pop('details'), after.pop('details')
    require(before == vr.read(SOURCE/'paired_comparison.json')['full_reference'] and left['pure'] == right['pure']
            and before['coverage'] == after['coverage'] and after['coverage']['evaluated_active_roots'] == 163,
            'Different archived result, baseline or benchmark')
    old_hits = prior.matched_roots(left[ARM])
    new_hits = prior.matched_roots(right[ARM])
    report = dict(configuration_sha256=vr.read(OUT/'plan.json')['configuration_sha256'],
                  delivery_plan_sha256=vr.sha(OUT/'delivery_plan.json'), checks_sha256=vr.sha(OUT/'checks.json'),
                  old_delivery=delivery(records, 'old'), new_delivery=delivery(records, 'new'),
                  old_scores=before['scores'][ARM], new_scores=after['scores'][ARM], pure_scores=after['scores']['pure'],
                  coverage=after['coverage'], judge=after['revised'][ARM], raw_judge=after['original_first_pass'][ARM],
                  accepted=after['accepted'][ARM], delta=prior.paired_f1(left[ARM],right[ARM]),
                  versus_pure=prior.paired_f1(right['pure'], right[ARM]),
                  gained=[list(hit) for hit in sorted(new_hits-old_hits)],
                  lost=[list(hit) for hit in sorted(old_hits-new_hits)], published_decisions_sha256=after['publication_sha256'])
    write(OUT/'comparison.json', report)
    return report


def run(gpu):
    node.node()
    OUT.mkdir(parents=True, exist_ok=True)
    with base.r.run_lock(OUT/'active.lock'):
        plan = bind()
        cfg, sig = plan['configuration'], plan['configuration_sha256']
        base.runtime.wait_detached(OUT, sig)
        try:
            tok = prior.tokenizer()
            rows = cohort(cfg)
            memory = base.p.FlatMemory(vr.read(OUT/'cases.json'))
            # Only this isolated RAG process changes the limit. The native packer still enforces
            # context_window minus the full output reserve for each proposed complete item.
            with patch.object(base.p, 'REFERENCE_TOKEN_CAP', cfg['limits']['context_window']):
                records = preview(plan, rows, memory, tok)
                if not (OUT/'step_judge_first_pass/first_pass.json').exists():
                    with node.service(OUT, gpu, OUT/'STOP', sig, fixed_date=cfg['fixed_harmony_date']) as endpoint, \
                            httpx.Client(trust_env=False) as client:
                        response = client.get(endpoint+'/models')
                        response.raise_for_status()
                        models = response.json()['data']
                        model_id = cfg['model']['model']
                        require(endpoint == cfg['api_base'] and len(models) == 1 and models[0]['id'] == model_id
                                and models[0]['max_model_len'] == cfg['limits']['context_window'], 'Wrong served context')
                        write(OUT/'served_context.json', dict(model=model_id, context_window=models[0]['max_model_len'],
                              output_reserve=cfg['limits']['output_tokens_per_sample'], fixed_date=cfg['fixed_harmony_date']))
                        if not (OUT/'checks.json').exists():
                            checks(plan, rows, memory, tok, client, records)
                        vr.atomic(OUT/'progress.json', dict(stage='one_pass_judge', completed_checks=len(rows)))
                        prior.workflow.release.frozen_pure(OUT.parent/'step_judge_lines')
                        judge.comparison(OUT, plan, tokenizer=tok, client=client)
            result = publish(records)
            vr.atomic(OUT/'exit.json', dict(stage='complete' if result['accepted'] else 'judge_review',
                      result_sha256=vr.sha(OUT/'comparison.json'), unix=time.time()))
        except BaseException as exc:
            vr.atomic(OUT/'exit.json', dict(stage='stopped', reason=str(exc), unix=time.time()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','confirm'])
    parser.add_argument('--gpu', type=int, choices=[4,5,6,7], default=4)
    args = parser.parse_args()
    if args.action == 'run':
        run(args.gpu)
    else:
        node.node()
        node.confirm(OUT, vr.read(OUT/'plan.json')['configuration_sha256'])

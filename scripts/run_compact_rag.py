"""Run compact, source-anchored presentations of the frozen BM25 cases on node14."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from rule_framework import verifier_english as en
from scripts.reference_review_pool import replica_service
from scripts import run_rag_context_ablation as full

base, node, prior, replay, vr = full.base, full.node, full.prior, full.replay, full.vr
require, write, ARM = full.require, full.write, full.ARM
SOURCE = full.OUT
OUT = SOURCE.with_name('step_full_reference_rag_compact')
SOURCE_PLAN = 'cf8fbb9c710332c0a9aaaf81e2d658daa8e1b8296160d937c8c5ddcf9082709b'
SOURCE_SCORE = 'c85cc5449e7443119443ab38a09eec5e011d20f2037758be8a37739b3baf57a3'
FEASIBILITY = '0324f49ec6e8c5feb4108787282e455b060709e340033fd26887ea6a08a182db'


class CompactCases(base.p.FlatMemory):
    """Search the original complete texts. Only the view delivered to CHECK changes."""
    def view(self, sid):
        item = super().view(sid)
        require(item['text'].startswith(en.QUESTION), 'Missing historical problem')
        question, body = item['text'][len(en.QUESTION):].split(en.ANSWER, 1)
        answer, review = body.rsplit(en.REVIEW, 1)
        passages = []
        for error in json.loads(review)['key_errors']:
            start, end = error['start'], error['end']
            require(type(start) is int and type(end) is int and 0 <= start < end <= len(answer)
                    and answer[start:end] == error['evidence'] and error['message'].strip()
                    and error['correction'].strip(), 'Unbound historical finding')
            passages.append('Historical student passage\n' + answer[start:end]
                            + '\nFinding on this historical passage\n' + error['message']
                            + '\nCorrection in this historical problem\n' + error['correction'])
        require(passages, 'No source findings')
        return dict(item, text=en.QUESTION + question + '\n\n' + '\n\n'.join(passages))


def bind():
    feasibility = SOURCE/'compact_case_feasibility.json'
    require(vr.sha(SOURCE/'plan.json') == SOURCE_PLAN and vr.sha(SOURCE/'comparison.json') == SOURCE_SCORE
            and vr.sha(feasibility) == FEASIBILITY, 'The frozen six-case baseline or preview changed')
    old = vr.read(SOURCE/'plan.json')['configuration']
    require(old['online_reference_visible'] is False and old['prepare_arms'] == [ARM] and old['max_items'] == 6
            and old['reference_token_cap'] is None, 'Different full-context RAG condition')
    for name in ('cases', 'inputs'):
        path = SOURCE/(name+'.json')
        require(vr.sha(path) == old[name+'_sha256'], 'Frozen source changed: '+name)
        replay.paired.link_frozen(OUT/path.name, path)
    receipt = prior.WORK/'libraries/rag_source_acceptance.json'
    require(vr.sha(receipt) == old['rag_source_acceptance_sha256'] and vr.read(receipt)['passed'],
            'Unverified library release')
    cfg = dict(old, api_base=f'http://127.0.0.1:{full.judge.PORT}/v1',
               material_policy='whole source-anchored compact cases, same frozen full-text BM25 top six',
               full_context_plan_sha256=SOURCE_PLAN, full_context_score_sha256=SOURCE_SCORE,
               compact_feasibility_sha256=FEASIBILITY)
    plan = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    write(OUT/'plan.json', plan)
    replay.PREFIXES(OUT, prior.HISTORY, plan)
    return plan


def population(cfg):
    ids = set(cfg['sample_ids'])
    rows = [r for r in vr.read(OUT/'inputs.json') if r['id'] in ids]
    controls = cfg['controls']
    require([r['id'] for r in rows] == cfg['sample_ids'] and len(rows) == 99
            and len({r['id'] for r in rows + controls}) == 105, 'Different fixed controls or test questions')
    return {'controls': controls, 'formal': rows}


def preview(plan, groups, memory, tokenizer):
    spec = vr.read(SOURCE/'compact_case_feasibility.json')['preview_per_successful_query']
    previous_delivery = vr.read(SOURCE/'delivery_plan.json')['records']
    expected = {}
    def count(messages):
        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    for phase, rows in groups.items():
        archive = full.SOURCE if phase == 'controls' else SOURCE
        for row in rows:
            sid = row['id']
            if phase == 'formal' and previous_delivery[sid]['query_failed']:
                require(sid not in spec, 'Original PREPARE disposition differs')
                expected[sid] = {'query_failed': True}
                continue
            old = base.path_for(archive, phase, ARM, row).parent
            original = vr.read(old/'reference_packet.json')['packet']
            sent = vr.read(old/'turn_02/request.json')['request']['messages']
            require(sent == original['messages'], 'Archived input differs from delivery')
            queries = base.query(OUT, row, plan, tokenizer, None)['queries']
            packet = base.p.reference_packet(row, ARM, queries, memory, count, english=True)
            retrieval, messages = packet['retrieval'], packet['messages']
            ids = [r['id'] for r in original['retrieval']['ranked']]
            require(retrieval['ranked'] == original['retrieval']['ranked']
                    and retrieval['query'] == original['retrieval']['query']
                    and len(set(ids)) == len(ids) == 6 and retrieval['provided_complete_ids'] == ids
                    and messages[:-1] == sent[:-1] and messages[-1]['role'] == sent[-1]['role'],
                    'Changed CHECK prefix, query, BM25 order or incomplete delivery: '+sid)
            header, instruction = messages[-1]['content'].split('\n', 1)
            old_header, old_instruction = sent[-1]['content'].split('\n', 1)
            body, old_body = json.loads(header), json.loads(old_header)
            new_items = body.pop('Reference material')
            old_items = old_body.pop('Reference material')
            require(body == old_body and instruction == old_instruction and new_items == packet['references']
                    and [r['id'] for r in new_items] == ids, 'CHECK changed outside historical material')
            originals = {r['id']:r for r in old_items}
            for item in new_items:
                original_item = base.p.FlatMemory.view(memory, item['id'])
                require(dict(item, text=original_item['text']) == original_item
                        and originals.get(item['id'], original_item) == original_item,
                        'Source identity or title changed')
            if phase == 'formal':
                require(len(old_items) == 6 and hashlib.sha256(messages[-1]['content'].encode()).hexdigest()
                        == spec[sid]['compact_last_user_message_sha256']
                        and retrieval['reference_tokens'] == spec[sid]['compact_material_tokens'],
                        'Compact CHECK differs from the approved offline preview')
            previous_usage = vr.read(old/'turn_02/response.sse')['usage']['prompt_tokens']
            actual = previous_usage + count(messages) - count(sent)
            limits = plan['configuration']['limits']
            require(actual + limits['output_tokens_per_sample'] <= limits['context_window'], 'Context exceeded')
            expected[sid] = dict(query_failed=False, phase=phase, ranked=ids, provided=ids,
                                 input_tokens=actual, material_tokens=retrieval['reference_tokens'],
                                 messages_sha256=vr.digest(messages))
    require(len(spec) == 95 and sum(v['query_failed'] for v in expected.values()) == 4, 'Different coverage')
    write(OUT/'delivery_plan.json', dict(configuration_sha256=plan['configuration_sha256'], records=expected))
    return expected


def publish(plan, delivery):
    results = prior.amended.replay_step(OUT, include_details=True)
    frozen = vr.read(SOURCE/'comparison.json')
    old = prior.amended.replay_step(full.SOURCE, include_details=True)
    complete = prior.amended.replay_step(SOURCE, include_details=True)
    details = results['details'][ARM]
    hits = prior.matched_roots(details)
    require(results['details']['pure'] == old['details']['pure'] == complete['details']['pure']
            and old['scores'][ARM] == frozen['old_scores'] and complete['scores'][ARM] == frozen['new_scores']
            and results['scores']['pure'] == frozen['pure_scores'] and results['coverage'] == frozen['coverage'],
            'Frozen baseline or cohort changed')
    comparisons = {}
    for name, reference, arm in [('pure', complete, 'pure'), ('full_six', complete, ARM),
                                 ('full_8192', old, ARM)]:
        baseline = reference['details'][arm]
        previous = prior.matched_roots(baseline)
        comparisons[name] = dict(scores=reference['scores'][arm], shared=len(hits & previous),
                                 gained=sorted(hits-previous), lost=sorted(previous-hits),
                                 paired=prior.paired_f1(baseline, details))
    controls = vr.read(OUT/'controls_acceptance.json')
    require(controls['passed'] and len(controls['checks']) == 6 and len(vr.read(OUT/'checks.json')) == 99,
            'Incomplete engineering or formal checks')
    items = [v for v in delivery.values() if v.get('phase') == 'formal']
    report = dict(configuration_sha256=plan['configuration_sha256'], controls_sha256=vr.sha(OUT/'controls_acceptance.json'),
                  checks_sha256=vr.sha(OUT/'checks.json'), delivery_sha256=vr.sha(OUT/'delivery_plan.json'),
                  published_decisions_sha256=results['publication_sha256'], formal=len(details), valid_queries=len(items),
                  supplied_cases=sum(len(v['provided']) for v in items), material_tokens=sum(v['material_tokens'] for v in items),
                  scores=results['scores'][ARM], comparisons=comparisons, coverage=results['coverage'],
                  judge=results['revised'][ARM], raw_judge=results['original_first_pass'][ARM],
                  accepted=results['accepted'][ARM])
    write(OUT/'comparison.json', report)
    return report


def completed_checks(plan, groups):
    if not (OUT/'checks.json').is_file():
        return False
    controls = vr.read(OUT/'controls_acceptance.json')
    require(controls['passed'] and controls['configuration_sha256'] == plan['configuration_sha256']
            and controls['delivery_plan_sha256'] == vr.sha(OUT/'delivery_plan.json'), 'Control checkpoint changed')
    for phase, rows in groups.items():
        recorded = controls['checks'] if phase == 'controls' else vr.read(OUT/'checks.json')
        require(set(recorded) == {row['id'] for row in rows}, 'Incomplete CHECK checkpoint')
        for row in rows:
            path = base.path_for(OUT, phase, ARM, row)
            require(vr.sha(path) == recorded[row['id']]['result_sha256'], 'CHECK checkpoint changed')
            base.runtime.audit_result(vr.read(path))
    return True


@contextmanager
def available_service(gpu, signature, cfg):
    with ExitStack() as stack:
        while True:
            require(not (OUT/'STOP').exists(), 'STOP requested')
            try:
                endpoint = stack.enter_context(replica_service(
                    OUT, gpu, full.judge.PORT, OUT/'STOP', signature, cfg['fixed_harmony_date']))
                break
            except RuntimeError as exc:
                if str(exc) != 'Another runner holds the experiment lock':
                    raise
                vr.atomic(OUT/'service_status.json', dict(state='waiting_for_service_lock', gpu=gpu, unix=time.time()))
                time.sleep(20)
        yield endpoint


def run(gpu):
    node.node()
    OUT.mkdir(parents=True, exist_ok=True)
    with base.r.run_lock(OUT/'active.lock'):
        plan = bind()
        cfg, sig = plan['configuration'], plan['configuration_sha256']
        base.runtime.wait_detached(OUT, sig)
        try:
            groups = population(cfg)
            tok = prior.tokenizer()
            memory = CompactCases(vr.read(OUT/'cases.json'))
            with patch.object(base.p, 'REFERENCE_TOKEN_CAP', cfg['limits']['context_window']):
                delivery = preview(plan, groups, memory, tok)
                if not (OUT/'step_judge_first_pass/first_pass.json').exists():
                    already_checked = completed_checks(plan, groups)
                    # The original pure archive binds its port in its immutable plan.
                    # New judgments are independently routed to the live endpoint in cfg.
                    archive_port = node.host.PORT
                    prior.workflow.release.frozen_pure(OUT.parent/'step_judge_lines')
                    with available_service(gpu, sig, cfg) as endpoint, \
                            httpx.Client(trust_env=False) as client:
                        models = client.get(endpoint+'/models').raise_for_status().json()['data']
                        require(endpoint == cfg['api_base'] and len(models) == 1 and models[0]['id'] == cfg['model']['model']
                                and models[0]['max_model_len'] == cfg['limits']['context_window'], 'Different served model')
                        if not already_checked:
                            full.checks(plan, groups['controls'], memory, tok, client, delivery,
                                        out=OUT, source=full.SOURCE, phase='controls')
                            full.checks(plan, groups['formal'], memory, tok, client, delivery, out=OUT, source=SOURCE)
                        vr.atomic(OUT/'progress.json', dict(stage='one_pass_judge', completed_checks=99))
                        with patch.object(node.host, 'PORT', archive_port):
                            full.judge.comparison(OUT, plan, tokenizer=tok, client=client)
            result = publish(plan, delivery)
            vr.atomic(OUT/'exit.json', dict(stage='complete' if result['accepted'] else 'judge_review',
                                            result_sha256=vr.sha(OUT/'comparison.json'), unix=time.time()))
        except BaseException as exc:
            vr.atomic(OUT/'exit.json', dict(stage='stopped', reason=str(exc), unix=time.time()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'confirm'])
    parser.add_argument('--gpu', type=int, choices=[4, 5, 6, 7], default=4)
    args = parser.parse_args()
    if args.action == 'run':
        run(args.gpu)
    else:
        node.node()
        node.confirm(OUT, vr.read(OUT/'plan.json')['configuration_sha256'])

"""Public-input manual retrieval ablation; preserve the frozen step checking protocol."""
import argparse
import copy
import json
import multiprocessing
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from scripts import run_full_reference_ablation as engine
from scripts import step_check_format as fmt

base, vr, require, final = engine.base, engine.vr, engine.require, engine.final
WORK = engine.BASE
HISTORY = WORK/'step_formal'
OUT = WORK/'manual_retrieval_pilot_20261130'
GPUS = (6, 7)
ARMS = ('pure', 'case_rag_bm25', 'case_rag_manual', 'flat_skills_bm25',
        'flat_skills_manual', 'rule_tree_bm25', 'rule_tree_manual')


def public(row):
    return {k: row[k] for k in ('id', 'question', 'prediction', 'context')}


def stores():
    return {'case_rag': base.p.FlatMemory(vr.read(OUT/'cases.json')),
            'flat_skills': base.p.FlatMemory(vr.read(OUT/'skills.json')),
            'rule_tree': base.p.TreeMemory(vr.read(OUT/'catalog.json'))}


def prefix(row):
    folder = HISTORY/'queries'/vr.digest(row['id'])[:24]
    request = vr.read(folder/'request.json')['request']
    response = vr.read(folder/'response.json')
    require(request['messages'] == base.p.query_messages(public(row), english=True)
            and request['model'] == base.r.EXPECTED_MODEL and not request.get('tools')
            and response['model_ids'] == [base.r.EXPECTED_MODEL], 'Different frozen public PREPARE')
    if not (folder/'result.json').exists():
        path = base.path_for(HISTORY, 'formal', 'case_rag', row)
        failed = vr.read(path)
        require(failed['failure_stage'] == 'prepare' and failed['diagnostics'] == [],
                'Absent PREPARE is not a registered content failure')
        return None, path
    value = vr.read(folder/'result.json')
    require(value['queries'] == base.p.validate_queries(base.r.parse_json(response['content']), english=True),
            'Frozen query changed')
    return value, folder


def packet_for(row, variant, memories, selection, tokenizer):
    if variant == 'pure':
        return None, None
    prepared, _ = prefix(row)
    if prepared is None:
        return None, None
    arm, mode = variant.rsplit('_', 1)
    memory = memories[arm]
    count = lambda messages: len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    if mode == 'manual':
        ids = selection['selections'][row['id']][arm]['ids']
        flat = memory.memory if arm == 'rule_tree' else memory
        require(len(ids) <= 6 and len(set(ids)) == len(ids) and set(ids) <= set(flat.docs),
                'Manual selection is outside the existing frozen library')
        hits = [dict(id=sid, title=flat.docs[sid]['title'], score=float(len(ids)-i)) for i, sid in enumerate(ids)]
        if arm == 'rule_tree':
            detail = dict(algorithm='manual_existing_tree_leaf_selection', routes=[],
                          eligible_leaf_count=len(ids), total_leaf_count=len(flat.docs), flat_fallback=False,
                          hierarchy_bypassed_for_retrieval_ablation=True)
            scope = patch.object(memory, 'retrieve', return_value=(hits, detail))
        else:
            scope = patch.object(memory, 'search', return_value=hits)
        with scope:
            packet = base.p.reference_packet(public(row), arm, prepared['queries'], memory, count, english=True)
        packet['retrieval']['algorithm'] = 'manual_existing_library_selection'
    else:
        require(mode == 'bm25', 'Unknown retrieval mode')
        packet = base.p.reference_packet(public(row), arm, prepared['queries'], memory, count, english=True)
    require(packet['retrieval']['reference_tokens'] <= 8192 and len(packet['references']) <= 6,
            'Changed material budget')
    ordinary = base.p.continuation_messages(public(row), prepared['queries'], [], arm=arm, english=True)
    require(packet['messages'][:-1] == ordinary[:-1]
            and packet['messages'][-1]['content'].split('\n', 1)[1] == ordinary[-1]['content'].split('\n', 1)[1],
            'Prompt changed outside reference payload')
    return packet, prepared


def prepare():
    from transformers import AutoTokenizer
    require(not (OUT/'plan.json').exists(), 'Never overwrite a frozen trial')
    cohort = vr.read(OUT/'cohort_public.json')
    selection = vr.read(OUT/'manual_selection.json')
    require(selection['cohort_sha256'] == vr.sha(OUT/'cohort_public.json')
            and set(selection['selections']) == set(cohort['sample_ids']), 'Manual selection/cohort mismatch')
    original = vr.read(HISTORY/'plan.json')
    cfg0 = original['configuration']
    require(not cfg0['online_reference_visible'] and cfg0['reference_token_cap'] == 8192
            and cfg0['max_items'] == 6, 'Different online protocol')
    rows, _ = engine.lines.judge.benchmark(Path(cfg0['step_benchmark']))
    rows = [r for r in rows if r['id'] in cohort['sample_ids']]
    require([r['id'] for r in rows] == cohort['sample_ids'] and len(rows) == 20
            and [public(r) for r in rows] == cohort['public_inputs'], 'Frozen public cohort or answers differ')
    acceptance = WORK/'formal/libraries/construction_acceptance.json'
    require(vr.read(acceptance)['passed'], 'Unreleased historical library')
    for name in ('cases', 'skills', 'catalog'):
        require(vr.sha(OUT/(name+'.json')) == vr.sha(HISTORY/(name+'.json'))
                == vr.read(acceptance)['files']['materials/'+name+'.json'], 'Different material release')
    tok = AutoTokenizer.from_pretrained(engine.structured.node.host.HOT/'models/gpt-oss-120b', local_files_only=True)
    memories = stores()
    preview = {}
    dependencies = {str(p): vr.sha(p) for p in [OUT/'cohort_public.json', OUT/'manual_selection.json',
                    HISTORY/'plan.json', acceptance, WORK/'formal/libraries/material_isolation.json',
                    *(OUT/(n+'.json') for n in ('cases', 'skills', 'catalog'))]}
    for row in rows:
        prepared, folder = prefix(row)
        source = HISTORY/'queries'/vr.digest(row['id'])[:24]
        for f in source.iterdir():
            if f.is_file():
                dependencies[str(f)] = vr.sha(f)
        if prepared is None:
            dependencies[str(folder)] = vr.sha(folder)
        preview[row['id']] = {}
        for arm in ARMS:
            packet, _ = packet_for(row, arm, memories, selection, tok)
            if arm == 'pure':
                preview[row['id']][arm] = dict(messages_sha256=vr.digest(base.p.direct_messages(public(row))),
                                               provided=[], material_tokens=0)
            elif packet is None:
                preview[row['id']][arm] = dict(prepare_failure=True, provided=[], material_tokens=0)
            else:
                preview[row['id']][arm] = dict(messages_sha256=vr.digest(packet['messages']),
                    provided=packet['retrieval']['provided_complete_ids'],
                    ranked=[h['id'] for h in packet['retrieval']['ranked']],
                    omitted=packet['retrieval']['omitted'], material_tokens=packet['retrieval']['reference_tokens'])
    final.immutable(OUT/'inputs_private.json', rows)
    final.immutable(OUT/'delivery_plan.json', preview)
    dependencies[str(OUT/'inputs_private.json')] = vr.sha(OUT/'inputs_private.json')
    dependencies[str(OUT/'delivery_plan.json')] = vr.sha(OUT/'delivery_plan.json')
    names = ['scripts/run_manual_retrieval_pilot.py', 'scripts/run_full_reference_ablation.py',
        'scripts/run_aligned_organization.py', 'scripts/run_organization_comparison.py',
        'scripts/run_gpt_oss_selfcheck.py', 'scripts/gpt_oss_harmony_transport.py',
        'rule_framework/flat_skill_rag.py', 'rule_framework/verifier_english.py',
        'rule_framework/step_match_lines.py', 'scripts/step_check_format.py',
        'scripts/release_label_only_results.py', 'scripts/repair_step_judge_locations.py']
    cfg = dict(model=base.r.EXPECTED_MODEL, limits=cfg0['limits'], fixed_harmony_date=cfg0['fixed_harmony_date'],
        online_reference_visible=False, prompt_profile=cfg0['prompt_profile'], reference_token_cap=8192,
        max_items=6, query_max_tokens=2048, arms=list(ARMS), gpus=list(GPUS), human_gold=False,
        sample_ids=cohort['sample_ids'], roots=sum(len(r['gt']) for r in rows), dependencies=dependencies,
        code={n:vr.sha(engine.structured.node.host.ROOT/n) for n in names},
        fresh_check_generation=True, reused_checker_outputs=0,
        design='Seven paired groups; same frozen 20 public inputs and original PREPARE. Only retrieval output '
               'changes within each representation. Manual chooses unchanged existing cards and may abstain; '
               'no current answers, benchmark roots or selector rationale enter CHECK. Original whole-item '
               '8192-token/6-item limits, checker/quote repair and independent line judge remain unchanged. '
               'Preserve original invalid PREPARE as common failures; no retries or replacement questions.',
        judge_policy='Original blind same-cause same-direction line judge; identical requests within a shard '
                     'share the same saved decision. Primary scores unchanged by later assistant review.')
    final.immutable(OUT/'plan.json', dict(configuration=cfg, configuration_sha256=vr.digest(cfg)))
    return verify()


def verify():
    plan = vr.read(OUT/'plan.json'); cfg = plan['configuration']
    require(vr.digest(cfg) == plan['configuration_sha256'], 'Configuration drift')
    for path, digest in cfg['dependencies'].items():
        require(vr.sha(Path(path)) == digest, 'Dependency drift: '+path)
    for path, digest in cfg['code'].items():
        actual = vr.sha(engine.structured.node.host.ROOT/path)
        if actual != digest and path == 'scripts/run_manual_retrieval_pilot.py':
            repair = vr.read(OUT/'technical_recovery.json')
            require(repair['original_configuration_sha256'] == plan['configuration_sha256']
                    and repair['original_code_sha256'] == digest and repair['repaired_code_sha256'] == actual,
                    'Unregistered retrieval-runner repair')
        else:
            require(actual == digest, 'Code drift: '+path)
    return plan


def check_one(folder, row, variant, plan, memories, selection, tok, client):
    arm = 'pure' if variant == 'pure' else variant.rsplit('_', 1)[0]
    packet, prepared = packet_for(row, variant, memories, selection, tok)
    if variant != 'pure' and prepared is None:
        _, path = prefix(row)
        return path, vr.read(path), dict(reused_prepare_failure=True)
    target = base.path_for(folder, 'formal', arm, row)
    expected = copy.deepcopy(base.p.direct_messages(public(row)) if arm == 'pure' else packet['messages'])
    preview = vr.read(OUT/'delivery_plan.json')[row['id']][variant]
    require(vr.digest(expected) == preview['messages_sha256'], 'CHECK delivery differs from frozen preview')
    if packet is not None:
        final.immutable(target.with_name('reference_packet.json'), dict(packet=packet,
            configuration_sha256=plan['configuration_sha256']))
    if not target.exists():
        provided = [] if packet is None else packet['retrieval']['provided_complete_ids']
        with engine.aligned.configured(folder, tok):
            with base.checking(public(row), arm, packet, prepared, english=True), fmt.label_decoder(provided):
                base.r.run_sample(public(row), arm='C0p', catalog={'domains':[]}, tokenizer=tok, client=client,
                    endpoint=plan['configuration']['api_base']+'/chat/completions', model=base.r.EXPECTED_MODEL,
                    root=folder/'formal'/arm, signature=plan['configuration_sha256'], limits=plan['configuration']['limits'])
    result = vr.read(target)
    base.runtime.audit_result(result)
    require(result['configuration_sha256'] == plan['configuration_sha256'], 'Mixed trial results')
    initial = target.parent/('turn_01' if arm == 'pure' else 'turn_02')
    req = vr.read(initial/'request.json')['request']
    require(req['messages'] == expected and req['reasoning_effort'] == 'medium'
            and req['temperature'] == 0 and req['top_p'] == 1 and not req.get('tools'), 'Actual CHECK drift')
    raw = vr.read(initial/'response.sse')
    engine.en.verify_visible_users(tok.decode(raw['prompt_token_ids'], skip_special_tokens=False), expected)
    return target, result, dict(reused_prepare_failure=False, delivery=preview)


def worker(gpu):
    from transformers import AutoTokenizer
    plan = verify(); folder = OUT/f'gpu{gpu}'; folder.mkdir(exist_ok=True)
    stop = folder/'STOP'
    if not stop.is_symlink(): stop.symlink_to(OUT/'STOP')
    port = 18400+gpu
    cfg = dict(plan['configuration'], api_base=f'http://127.0.0.1:{port}/v1')
    local = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    tok = AutoTokenizer.from_pretrained(engine.structured.node.host.HOT/'models/gpt-oss-120b', local_files_only=True)
    memories, selection = stores(), vr.read(OUT/'manual_selection.json')
    rows = vr.read(OUT/'inputs_private.json')[GPUS.index(gpu)::len(GPUS)]
    jobs = []
    if (folder/'complete.json').exists(): return
    with patch.object(engine.structured, 'OUT', folder), patch.object(engine.structured, 'PORT', port), \
            engine.structured.service(local, gpu), httpx.Client(trust_env=False) as client:
        for index, row in enumerate(rows):
            order = ARMS[index%len(ARMS):]+ARMS[:index%len(ARMS)]
            for variant in order:
                require(not (OUT/'STOP').exists(), 'STOP requested')
                work = folder/variant; record = work/'records'/(vr.digest(row['id'])+'.json')
                if record.exists():
                    saved = vr.read(record)
                    require(vr.sha(saved['path']) == saved['sha256'], 'Saved output drift')
                else:
                    path, result, meta = check_one(work, row, variant, local, memories, selection, tok, client)
                    saved = engine.score_step_one(folder/'blind_scoring', row, path, result, local, tok, client)
                    final.immutable(record, dict(saved, experiment_variant=variant, **meta))
                jobs.append(dict(variant=variant, id=row['id'], record=str(record)))
                vr.atomic(folder/'progress.json', dict(completed=len(jobs), total=len(rows)*len(ARMS),
                    last=jobs[-1], unix=time.time()))
    final.immutable(folder/'complete.json', dict(jobs=jobs, configuration_sha256=local['configuration_sha256']))


def score():
    from collections import Counter
    plan = verify(); rows = vr.read(OUT/'inputs_private.json')
    records = {a:{} for a in ARMS}; locations = {a:Counter() for a in ARMS}
    for gpu in GPUS:
        for job in vr.read(OUT/f'gpu{gpu}/complete.json')['jobs']:
            saved = vr.read(job['record']); require(vr.sha(saved['path']) == saved['sha256'], 'Output drift')
            a, sid = job['variant'], job['id']
            require(sid not in records[a], 'Duplicate result')
            records[a][sid] = saved
            locations[a].update(saved['judge_locations'])
    details = {a:[records[a][r['id']]['detail'] for r in rows] for a in ARMS}
    scores = {a:engine.lines.judge.match.summarize(ds) for a,ds in details.items()}
    comparisons = {}
    pairs = [(a, 'pure') for a in ARMS if a != 'pure'] + [
        (a+'_manual', a+'_bm25') for a in ('case_rag','flat_skills','rule_tree')]
    roots = lambda ds:{(d['id'], m['root_id']) for d in ds for m in d['matches']}
    for treatment, control in pairs:
        now, before = roots(details[treatment]), roots(details[control])
        comparisons[treatment+'__vs__'+control] = dict(
            paired=engine.stepstats.paired_f1(details[control], details[treatment]),
            shared=len(now & before), gained=sorted(now-before), lost=sorted(before-now))
    acceptance = {}
    for arm,c in locations.items():
        failures=sum(c[k] for k in ('invalid_range','missing_match_evidence','content_failure'))
        total=sum(c.values())
        acceptance[arm]=dict(total=total, technical_failures=failures,
            passed=(failures/total <= .05 if total else True), locations=dict(c))
    report=dict(configuration_sha256=plan['configuration_sha256'], questions=len(rows),
        roots=plan['configuration']['roots'], scores=scores, comparisons=comparisons,
        judge_acceptance=acceptance, human_gold=False, selected_before_new_CHECK=True,
        reused_checker_outputs=0, reused_original_prepare_failures={a:sum(
            records[a][r['id']]['reused_prepare_failure'] for r in rows) for a in ARMS})
    final.immutable(OUT/'details.json', details)
    final.immutable(OUT/'summary.json', json.loads(json.dumps(report)))
    return report


def run():
    plan=verify()
    with base.r.run_lock(OUT/'active.lock'):
        base.runtime.wait_detached(OUT, plan['configuration_sha256']); code=1
        try:
            ctx=multiprocessing.get_context('spawn')
            workers=[ctx.Process(target=worker,args=(g,)) for g in GPUS]
            for p in workers:p.start()
            for p in workers:p.join()
            require(all(p.exitcode==0 for p in workers), 'Shard failed; preserve original requests')
            score();code=0
        finally: vr.atomic(OUT/'exit.json',dict(code=code,unix=time.time()))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','confirm','score'))
    args=parser.parse_args();engine.structured.node.node()
    if args.action == 'prepare':print(json.dumps(prepare()['configuration'],ensure_ascii=False))
    elif args.action == 'confirm':engine.structured.node.confirm(OUT, verify()['configuration_sha256'])
    elif args.action == 'score':score()
    else:run()

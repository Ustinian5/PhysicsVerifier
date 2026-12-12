"""Matched direct 120B checks with source references; frozen blind controls are read-only."""
import argparse
import copy
import json
import multiprocessing
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import httpx

from rule_framework import verifier_english as en
from scripts import run_step_line_judge as lines
from scripts import run_structured_final as structured
from scripts import run_corrected_extraction as extract
from scripts import run_step_exam_reference as oldrefs
from scripts import release_label_only_results as amended
from scripts import score_step_exam_reference as stepstats
from scripts import score_final_exam_reference as finalstats
from scripts import run_aligned_organization as aligned
from scripts.combined_language_io import iter_rollout_batches
from scripts.combined_language_samples import extract_question
from rule_framework.oss120b_construction import question_key

final, base, vr, require = structured.final, lines.judge.base, lines.vr, lines.require
BASE = lines.WORK
OUT = BASE/'pure_full_reference_ablation_20261130'
GPUS = (4,5,6,7)
REFERENCE_NOTE = ('The additional fields contain this problem source\'s official answers, background, '
                  'marking criteria and available units. Use them as reference evidence. Accept physically '
                  'equivalent methods; do not treat a reference conflict or missing premise as an established '
                  'student error. The benchmark annotations and correctness labels are not supplied.')


def public(row):
    return {k:row[k] for k in ('id','question','prediction','context')}


def augmented(row, reference, kind):
    messages = (base.p.direct_messages(public(row)) if kind=='step' else final.p.direct_messages(public(row)))
    payload = json.loads(messages[1]['content'])
    require(set(payload)=={'question','prediction','context'}, 'Unexpected public payload')
    payload.update(reference['fields'])
    payload['Reference use'] = REFERENCE_NOTE
    messages[1]['content'] = json.dumps(payload,ensure_ascii=False).replace('<|','\\u003c|')
    return messages


def prepare():
    structured.node.node()
    require(not (OUT/'plan.json').exists(), 'Prepared trial is immutable')
    step_rows,coverage = lines.judge.benchmark(Path(vr.read(BASE/'step_pure/plan.json')['configuration']['step_benchmark']))
    fcfg = vr.read(structured.OUT/'plan.json')['configuration']
    final_rows = final.eligible_inputs(vr.read(structured.OUT/'inputs.json'),fcfg)
    require(len(step_rows)==99 and len(final_rows)==467, 'Different frozen populations')
    oldstep = vr.read(oldrefs.ROOT/oldrefs.TRIAL/'source_answers.json')['answers']
    oldfinal = vr.read(oldrefs.ROOT/'final_exam_reference/source_answers.json')['rows']
    pending = defaultdict(list)
    groups = {'step':step_rows,'final':final_rows}
    for kind, rows in groups.items():
        for row in rows:
            ref = oldstep[row['id']] if kind=='step' else oldfinal[row['id']]
            loc = (dict(rollout_id=ref['rollout'],sample_index=ref['index'],sample_position=ref['position'])
                   if kind=='step' else ref['original_location'])
            expected = ref['label'] if kind=='step' else ref['answer']
            pending[loc['rollout_id']].append((kind,public(row),loc,expected))
    source = structured.node.host.ROOT/'data/combined_language_only.json'
    require(vr.sha(source)==oldrefs.DATA_SHA,'Source dataset changed')
    refs = {'step':{},'final':{}}
    for batch in iter_rollout_batches(source):
        for kind,row,loc,expected in pending.pop(batch['rollout_id'],[]):
            sample = batch['samples'][loc['sample_position']]
            require(sample['index']==loc['sample_index'] and sample['label']==expected and
                    question_key(extract_question(sample))==question_key(row['question']), 'Incorrect source binding')
            meta = sample['metadata']
            ref = dict(label=sample['label'],context=meta.get('context'),marking=meta.get('marking'))
            if isinstance(meta.get('unit'),list) and any(u.strip() for u in meta['unit']):
                ref['unit'] = meta['unit']
            refs[kind][row['id']] = dict(fields=extract.reference_fields(ref),location=loc,
                                         public_input_sha256=vr.digest(row),raw_reference=ref)
        if not pending:
            break
    require(not pending and all(len(refs[k])==len(v) for k,v in groups.items()),'Incomplete source binding')
    files = {}
    controls = {'step':{},'final':{}}
    for row in step_rows:
        p = base.path_for(BASE/'step_pure','formal','pure',row)
        original = vr.read(p)
        require(vr.read(p.parent/'turn_01/request.json')['request']['messages']==base.p.direct_messages(public(row)),
                'Blind step baseline is not the current direct prompt')
        controls['step'][row['id']] = dict(path=str(p),sha256=vr.sha(p))
    for row in final_rows:
        p = structured.OUT/'formal/pure'/vr.digest(row['id'])[:24]/'check/result.json'
        req = vr.read(p.with_name('request.json'))['request']
        require(req['messages']==final.p.direct_messages(public(row)), 'Blind final baseline differs')
        controls['final'][row['id']] = dict(path=str(p),sha256=vr.sha(p))
    baseline = amended.replay_step(include_details=True)
    require(baseline['scores']['pure']['hits']==41,'Current pure step release differs')
    payloads = dict(step_inputs=step_rows,final_inputs=final_rows,references=refs,controls=controls,
                    pure_step_details=baseline['details']['pure'],labels_private=vr.read(structured.OUT/'labels_private.json'))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in payloads.items():
        final.immutable(OUT/(name+'.json'),data)
        files[name+'.json'] = vr.sha(OUT/(name+'.json'))
    cfg = dict(model=base.r.EXPECTED_MODEL,limits=fcfg['limits'],fixed_harmony_date=fcfg['fixed_harmony_date'],
               online_reference_visible=True,source_sha256=oldrefs.DATA_SHA,coverage=coverage,
               files=files,runner_sha256=vr.sha(__file__),gpus=list(GPUS),
               baseline_step=vr.sha(BASE/'step_formal/label_only_release.json'),
               baseline_final=vr.sha(structured.OUT/'metrics.json'),
               comparison='Same direct checker system prompt and student response. Add source label/context/marking/unit '
                          'and reference-use instruction to the user payload. No library, PREPARE, rule extraction or bench labels.',
               reason_for_not_using_audit_output='Preserve the tested task and output schema; compare reference-assisted checking.',
               human_gold=False,seed=stepstats.SEED)
    final.immutable(OUT/'plan.json',dict(configuration=cfg,configuration_sha256=vr.digest(cfg)))
    return verify()


def verify():
    plan = vr.read(OUT/'plan.json');c=plan['configuration']
    require(vr.digest(c)==plan['configuration_sha256'],'Trial configuration drift')
    live = vr.sha(__file__)
    if live != c['runner_sha256']:
        repair=vr.read(OUT/'runtime_repair.json')
        require(repair['original_runner']==c['runner_sha256'] and repair['executing_runner']==live
                and repair['new_model_calls_before_repair']==0,'Unregistered runtime repair')
    require(all(vr.sha(OUT/n)==h for n,h in c['files'].items()),'Frozen input drift')
    return plan


@contextmanager
def final_grammar():
    transport = final.base.runtime.transport
    send = transport.chat_response
    build = transport.r.request_body
    def request(*args,**kwargs):
        return dict(build(*args,**kwargs),structured_outputs={'json':structured.fmt.VERDICT})
    def response(*args,**kwargs):
        with patch.object(transport.r,'request_body',request):
            return send(*args,**kwargs)
    with patch.object(transport,'chat_response',response):
        yield


def step_check(folder,row,reference,plan,tok,client):
    from scripts import step_check_format as fmt
    messages = augmented(row,reference,'step')
    with aligned.configured(folder,tok), \
            patch.object(base.p,'direct_messages',return_value=copy.deepcopy(messages)), \
            base.checking(public(row),'pure',None,None,english=True),fmt.label_decoder([]):
        result = base.r.run_sample(public(row),arm='C0p',catalog={'domains':[]},tokenizer=tok,client=client,
            endpoint=plan['configuration']['api_base']+'/chat/completions',model=base.r.EXPECTED_MODEL,
            root=folder/'checks',signature=plan['configuration_sha256'],limits=plan['configuration']['limits'])
    base.runtime.audit_result(result)
    paths = list((folder/'checks').glob('samples/C0p/*/result.json'))
    p, = [p for p in paths if vr.read(p)['id']==row['id']]
    req = vr.read(p.parent/'turn_01/request.json')['request']
    require(req['messages']==messages and not req.get('tools'),'Unexpected step request')
    raw = vr.read(p.parent/'turn_01/response.sse')
    en.verify_visible_users(tok.decode(raw['prompt_token_ids'],skip_special_tokens=False),messages)
    return p,result


def score_step_one(folder,row,path,result,plan,tok,client):
    decisions,spans,categories = [],[],[]
    for diagnosis in result['diagnostics']:
        messages = lines.lines.messages(row,diagnosis)
        key = vr.digest([row['id'],messages])
        target = folder/'judgments'/key
        value = final.request_once(folder,target,messages,lines.judge.MAX_OUTPUT,partial(lines.lines.validate,row),plan,tok,client,
                                   available=plan['configuration']['limits']['request_timeout_seconds'])
        if value['status']=='complete':
            decision = value['value']
        else:
            corrected = amended.revise_empty_root(row,value,target)
            decision = corrected or dict(location_status='content_failure',span=None,effective_decision=dict(
                disposition='unclear',root_ids=[],source_quote='',rationale='No usable first-pass judgment'))
        decisions.append(decision['effective_decision']);spans.append(decision['span']);categories.append(decision['location_status'])
    record = dict(diagnostics=result['diagnostics'],failed=not base.runtime.healthy_result(result),status=result['status'])
    detail = lines.reuse.location.score_row(row,record,decisions,spans)
    return dict(path=str(path),sha256=vr.sha(path),detail=detail,judge_locations=categories)


def worker(gpu):
    from transformers import AutoTokenizer
    plan=verify();folder=OUT/f'gpu{gpu}';folder.mkdir(exist_ok=True)
    stop=folder/'STOP'
    if not stop.is_symlink():stop.symlink_to(OUT/'STOP')
    port=18260+gpu
    cfg=dict(plan['configuration'],api_base=f'http://127.0.0.1:{port}/v1')
    local=dict(configuration=cfg,configuration_sha256=vr.digest(cfg))
    refs=vr.read(OUT/'references.json')
    step_rows=vr.read(OUT/'step_inputs.json')
    finals=vr.read(OUT/'final_inputs.json')
    jobs=([('step',r) for r in step_rows]+[('final',r) for r in finals])[GPUS.index(gpu)::len(GPUS)]
    tok=AutoTokenizer.from_pretrained(structured.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    done=[]
    with patch.object(structured,'OUT',folder),patch.object(structured,'PORT',port),structured.service(local,gpu), \
            httpx.Client(trust_env=False) as client:
        for kind,row in jobs:
            require(not (OUT/'STOP').exists(),'STOP requested')
            ref=refs[kind][row['id']]
            require(ref['public_input_sha256']==vr.digest(public(row)),'Reference input drift')
            dest=folder/'records'/kind/(vr.digest(row['id'])+'.json')
            if dest.exists():
                saved=vr.read(dest)
                require(vr.sha(saved['path'])==saved['sha256'],'Saved result drift')
            elif kind=='step':
                path,result=step_check(folder,row,ref,local,tok,client)
                saved=score_step_one(folder,row,path,result,local,tok,client)
            else:
                messages=augmented(row,ref,'final')
                target=folder/'final_checks'/vr.digest(row['id'])/'check'
                with final_grammar():
                    value=final.request_once(folder,target,messages,cfg['limits']['max_tokens_per_response'],
                        final.p.original.validate_verdict,local,tok,client,available=cfg['limits']['wall_seconds_per_sample'])
                require(vr.read(target/'request.json')['request']['structured_outputs']=={'json':structured.fmt.VERDICT},
                        'Different final output grammar')
                saved=dict(path=str(target/'result.json'),sha256=vr.sha(target/'result.json'),status=value['status'])
            final.immutable(dest,saved)
            done.append(dict(kind=kind,id=row['id'],record=str(dest)))
            vr.atomic(folder/'progress.json',dict(completed=len(done),total=len(jobs),last=done[-1],unix=time.time()))
    final.immutable(folder/'complete.json',dict(configuration_sha256=local['configuration_sha256'],jobs=done))


def score():
    from collections import Counter
    plan=verify();controls=vr.read(OUT/'controls.json');labels=vr.read(OUT/'labels_private.json')
    collected={'step':{},'final':{}}
    for gpu in GPUS:
        complete=vr.read(OUT/f'gpu{gpu}/complete.json')
        for item in complete['jobs']:
            saved=vr.read(item['record']);require(vr.sha(saved['path'])==saved['sha256'],'Result drift')
            collected[item['kind']][item['id']]=saved
    rows=vr.read(OUT/'step_inputs.json');details=[collected['step'][r['id']]['detail'] for r in rows]
    pure=vr.read(OUT/'pure_step_details.json')
    categories=Counter(x for v in collected['step'].values() for x in v['judge_locations'])
    rootset=lambda ds:{(d['id'],m['root_id']) for d in ds for m in d['matches']}
    failed=sum(categories[k] for k in ('content_failure','invalid_range','missing_match_evidence'))
    total=sum(categories.values())
    step_report=dict(pure=lines.judge.match.summarize(pure),with_reference=lines.judge.match.summarize(details),
        paired=stepstats.paired_f1(pure,details),gained=sorted(rootset(details)-rootset(pure)),lost=sorted(rootset(pure)-rootset(details)),
        judge_categories=dict(categories),technical_failures=failed,published=total,judge_accepted=bool(total) and failed/total<=.05)
    final_rows=vr.read(OUT/'final_inputs.json');truth={r['id']:labels[r['id']]['verdict'] for r in final_rows}
    pairs={}
    for r in final_rows:
        sid=r['id'];control=controls['final'][sid]
        require(vr.sha(control['path'])==control['sha256'],'Blind final output drift')
        pairs[sid]={'pure':vr.read(control['path']),'with_exam_answer':vr.read(collected['final'][sid]['path'])}
    final_report=finalstats.analyze(truth,pairs,'incorrect')
    summary=dict(configuration_sha256=plan['configuration_sha256'],step=step_report,final=final_report,
                 same_questions=True,step_count=99,final_count=467,human_gold=False)
    final.immutable(OUT/'step_details.json',details)
    final.immutable(OUT/'summary.json',summary)
    return summary


def run():
    plan=verify()
    with base.r.run_lock(OUT/'active.lock'):
        base.runtime.wait_detached(OUT,plan['configuration_sha256'])
        code=1
        try:
            ctx=multiprocessing.get_context('spawn')
            workers=[ctx.Process(target=worker,args=(g,)) for g in GPUS]
            for p in workers:p.start()
            for p in workers:p.join()
            require(all(p.exitcode==0 for p in workers),'A shard failed; inspect saved evidence before resuming')
            score();code=0
        finally:vr.atomic(OUT/'exit.json',dict(code=code,unix=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','confirm','score']);a=p.parse_args()
    structured.node.node()
    if a.action=='prepare':prepare()
    elif a.action=='confirm':structured.node.confirm(OUT,verify()['configuration_sha256'])
    elif a.action=='score':score()
    else:run()

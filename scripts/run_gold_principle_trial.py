"""Node14 paired single-pass step evaluation with exactly one preassigned historical rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import httpx
from scripts import prepare_gold_principle_trial as source
from scripts import run_expert_case_controls as previous

cross, old, line, judge, study = previous.cross, previous.old, previous.line, previous.judge, previous.study
read, sha, digest, freeze, require = source.read, source.sha, source.digest, source.freeze, source.require
OUT = previous.ROOT.with_name('gold_principle_trial')
SPEC = source.REPO/'experiments/gold_principle_trial.json'
CODE = (*previous.CODE, Path(source.__file__), Path(__file__), SPEC)
ARMS = ['pure','expert']
PROMPT = cross.en.STEP_DIRECT.replace('Check the complete physics solution in the first user message.',
    'Check the complete student solution in target_submission.prediction against its question and context. '
    'If a reference principle is supplied, test its conditions and use it where applicable to the student solution.')


def messages(row, principle=None):
    packet = {} if principle is None else {'reference_principle':principle}
    packet['target_submission'] = {k:row[k] for k in ('question','context','prediction')}
    return [dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(packet,ensure_ascii=False).replace('<|','\\u003c|'))]


def prepare():
    study.t.node.node()
    reg, assignment = read(OUT/'registration.json'), read(OUT/'assigned.json')
    spec=read(SPEC)
    require(spec['registration_sha256']==sha(OUT/'registration.json') and
            spec['pre_inference_batch_manifest_sha256']==sha(OUT/'batches.json') and
            spec['checker_system_prompt_sha256']==digest(PROMPT) and spec['selection_prompt_sha256']==digest(reg['selection']) and
            spec['distillation_prompt_sha256']==digest(reg['distil']), 'Pre-inference registration changed')
    require(assignment['registration']==sha(OUT/'registration.json') and assignment['analysis']==source.ANALYSIS,
            'Assignment does not bind its registered protocol')
    bench = {r['id']:r for r in cross.benchmark()}
    public, principles = {}, {}
    choices = assignment['selections']
    applicability = read(OUT/'applicability_review.json')
    require(applicability['assignment_sha256']==sha(OUT/'assigned.json') and set(applicability['assessments'])==set(choices)
            and all(v['grade'] in ('direct','conditional','disputed') and v['reason'].strip() for v in applicability['assessments'].values()),
            'Missing pre-check assessment of transfer assumptions')
    require(choices and set(choices) | set(assignment['excluded']) == set(reg['pairs']) and
            not set(choices).intersection(assignment['excluded']), 'Assignment coverage differs')
    screen = study.t.audit.FamilyScreen([old.public_row(bench[s]) for s in choices])
    for sid, selection in choices.items():
        row = bench[sid]
        public[sid] = old.public_row(row)
        src = selection['source']
        require(any(e['source']==src and e['root']==selection['root'] for e in reg['pairs'][sid]), 'Unregistered pair')
        require(row['gt'] and all(x['heldout_id']==sid for x in screen.matches(public[sid])), 'Target family repeated')
        historical = read(OUT/'source_inputs'/(src+'.json'))
        require(digest(historical)==selection['source_packet']==reg['history'][src], 'Historical packet changed')
        card = read(OUT/'authors'/src/'cards.json')['cards'][selection['source_card_index']]
        require(all(card[k]==selection[k] for k in ('conditions','check','support_quote')), 'Source card differs')
        principles[sid] = {k:card[k] for k in ('conditions','check')}
        require(not source.SENSITIVE.search(str(public[sid])+str(historical)+str(card)), 'Ineligible content')
        hist = historical['historical_submission']
        require(not screen.matches(dict(id=src,question=hist['question'],prediction=''.join(x['text'] for x in hist['prediction_lines'])))
                and not screen.matches(dict(id=src,question='',prediction=str(principles[sid]))),'Historical family overlaps target')
    freeze(OUT/'public.json',public)
    freeze(OUT/'principles.json',principles)
    cfg = read(old.PURE/'plan.json')['configuration']
    tok = tokenizer()
    budgets={}
    for sid,row in public.items():
        budgets[sid]={}
        for arm in ARMS:
            msg=messages(row,principles[sid] if arm=='expert' else None)
            rendered=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,reasoning_effort='medium')
            n=len(tok.encode(rendered,add_special_tokens=False))
            require(n+cfg['limits']['max_tokens_per_response']<=cfg['limits']['context_window'],'Input would be truncated')
            budgets[sid][arm]=n
    freeze(OUT/'plan.json',dict(code={f.name:sha(f) for f in CODE},public=sha(OUT/'public.json'),assignment=sha(OUT/'assigned.json'),
           registration=sha(OUT/'registration.json'),applicability=sha(OUT/'applicability_review.json'),principles=sha(OUT/'principles.json'),base=sha(old.PURE/'plan.json'),
           judge=line.contract(),arms=ARMS,prompt=PROMPT,input_tokens=budgets,max_tokens=cfg['limits']['max_tokens_per_response'],
           order=list(public),human_gold=False))
    print('Prepared',len(choices),'paired papers',flush=True)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(study.t.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)


def initialize(online):
    global tok, client
    tok=tokenizer()
    client=httpx.Client(trust_env=False) if online else None


def check(job):
    sid,arm,row,principle,max_tokens=job
    msg=messages(row,principle if arm=='expert' else None)
    original=read(old.PURE/'plan.json')['configuration']
    cfg=dict(original,model=original['model']['model'],api_base=cross.ENDPOINT)
    opts=dict(configuration=cfg,configuration_sha256=digest(cfg))
    path=OUT/'checks'/arm/sid
    args=(path,msg,max_tokens,old.validate,opts)
    timeout=cfg['limits']['request_timeout_seconds']
    if (path/'result.json').is_file():
        result=judge.transport.saved_request(*args,available=timeout)
    else:
        require(client is not None,'Missing original check during replay')
        result=judge.transport.request_once(OUT,*args,tok,client,available=timeout)
    body=read(path/'request.json')['request']
    raw=read(path/'raw.json')
    actual=tok.decode(raw['prompt_token_ids'],skip_special_tokens=False)
    judge.transport.validate_effective_input(raw,tok,original['fixed_harmony_date'])
    cross.en.verify_visible_users(actual,msg)
    require(PROMPT in actual and body['messages']==msg and body['max_tokens']==max_tokens and
            body['reasoning_effort']=='medium' and body['temperature']==0 and body['top_p']==1,'Real check input differs')
    return sid,arm,dict(status=result['status'],failed=result['status']!='complete',diagnostics=result['value'] or [],reason=result['reason'],
                        request=sha(path/'request.json'),raw=sha(path/'raw.json'),input_tokens=result['effective_input']['token_count'])


def decide(item):
    key,(row,msg),cfg=item
    shared=OUT/'blind_judge'
    require(line.request(shared,key,row,msg,cfg,cross.ENDPOINT,client,tok) is not None,'Missing original judgment')
    return key


def execute(pool, func, items, stage):
    futures=[pool.submit(func,i) for i in items]
    for n,f in enumerate(as_completed(futures),1):
        value=f.result()
        if n==len(items) or n%5==0:
            print(stage,n,'/',len(items),flush=True)
        yield value


def verify_pairs(order, principles):
    receipts={}
    for sid in order:
        bodies={a:read(OUT/'checks'/a/sid/'request.json')['request'] for a in ARMS}
        users={a:json.loads(req['messages'][1]['content']) for a,req in bodies.items()}
        material=users['expert'].pop('reference_principle')
        options={a:{k:v for k,v in req.items() if k!='messages'} for a,req in bodies.items()}
        require(users['pure']==users['expert'] and set(users['pure'])=={'target_submission'} and
                material==principles[sid] and options['pure']==options['expert'] and
                bodies['pure']['messages'][0]==bodies['expert']['messages'][0], 'Actual arm inputs differ beyond the assigned rule')
        receipts[sid]=dict(target=digest(users['pure']),principle=digest(material),parameters=digest(options['pure']))
    freeze(OUT/'pairing.json',dict(pairs=receipts,system_prompt=digest(PROMPT),returned_prompt_tokens_checked=True))


def measure(plan,online):
    rows={r['id']:r for r in cross.benchmark()}
    ordered=[rows[s] for s in plan['order']]
    pri, public=read(OUT/'principles.json'),read(OUT/'public.json')
    pub={s:{} for s in plan['order']}
    tasks=[(s,a,public[s],pri[s],plan['max_tokens']) for s in plan['order'] for a in ARMS]
    tasks.sort(key=lambda job:digest(['rule_trial',job[0],job[1]]))
    with ProcessPoolExecutor(3, initializer=initialize, initargs=(online,), mp_context=multiprocessing.get_context('spawn')) as pool:
        for sid,arm,value in execute(pool,check,tasks,'checks'):
            pub[sid][arm]=value
        verify_pairs(plan['order'],pri)
        freeze(OUT/'publication.json',pub)
        records={(s,a):dict(v,sha256=digest(v)) for s,arms in pub.items() for a,v in arms.items()}
        data=(ordered,records,dict(evaluated_questions=len(ordered),evaluated_active_roots=sum(len(r['gt']) for r in ordered)),
              dict(arms=ARMS,trial=sha(OUT/'plan.json'),publication=sha(OUT/'publication.json')))
        shared, scoring=OUT/'blind_judge',OUT/'scoring'
        cfg,_,jobs=line.bind(scoring,data,shared)
        for _ in execute(pool,decide,[(key,val,cfg) for key,val in jobs.items()],'blind judgments'):
            pass
    report=line.evaluate(scoring,data,shared)
    details=read(scoring/'details.json')
    choices=read(OUT/'assigned.json')['selections']
    catalog=read(study.prior.PARENT/'catalog.json')
    grades=read(OUT/'applicability_review.json')['assessments']
    subsets={'all':plan['order'],'new_to_single_pass':[s for s in plan['order'] if not choices[s]['prior_single_pass']],
             'previous_single_pass':[s for s in plan['order'] if choices[s]['prior_single_pass']],
             'direct_without_extra_assumption':[s for s in plan['order'] if grades[s]['grade']=='direct']}
    output={}
    for name,ids in subsets.items():
        if not ids:
            continue
        groups={a:[r for r in details[a] if r['id'] in ids] for a in ARMS}
        hits={a:{m['root_id'] for r in group for m in r['matches']} for a,group in groups.items()}
        designated={s+'/'+choices[s]['root'] for s in ids}
        gains=hits['expert']-hits['pure']; losses=hits['pure']-hits['expert']
        comparison=old.paired.paired_f1(groups['pure'],groups['expert'])
        by_history={a:{} for a in ARMS}
        for arm,items in groups.items():
            for row in items:
                family=catalog[choices[row['id']]['source']]['family']
                bucket=by_history[arm].setdefault(family,dict(id=family,hits=0,locatable=0,gt=0))
                for k in ('hits','locatable','gt'):
                    bucket[k]+=row[k]
        history_comparison=old.paired.paired_f1(*[[by_history[arm][k] for k in sorted(by_history[arm])] for arm in ARMS])
        output[name]=dict(metrics={a:judge.match.summarize(group) for a,group in groups.items()},comparison=comparison,
                          designated={a:sorted(h&designated) for a,h in hits.items()}, gained=sorted(gains),lost=sorted(losses),
                          designated_gained=sorted(gains&designated),designated_lost=sorted(losses&designated),
                          historical_families=len(by_history['pure']),historical_family_sensitivity=history_comparison)
    freeze(OUT/'readout.json',dict(subsets=output,first_pass=report['first_pass'],unique=report['unique'],
           judge_passed={a:c['total']>0 and c['technical_failure_rate']<=.05 for a,c in report['first_pass'].items()},
           checked=2*len(ordered),human_gold=False))


def run(online):
    study.t.node.node()
    plan=read(OUT/'plan.json')
    require(plan['code']=={f.name:sha(f) for f in CODE} and plan['base']==sha(old.PURE/'plan.json') and
            plan['assignment']==sha(OUT/'assigned.json') and plan['registration']==sha(OUT/'registration.json') and
            plan['applicability']==sha(OUT/'applicability_review.json') and
            plan['public']==sha(OUT/'public.json') and plan['principles']==sha(OUT/'principles.json') and plan['judge']==line.contract(),
            'Frozen trial changed')
    with ExitStack() as stack:
        if online:
            stack.enter_context(patch.object(study.merge.trial,'TRIAL_FILES',CODE))
            _,start=stack.enter_context(study.merge.trial.runtime(OUT,(4,6,5,7),old.PORT))
            if not (OUT/'readout.json').exists():
                start()
        measure(plan,online)
    if not online:
        path=max(OUT.glob('service_run_*/release.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
        receipt=read(path)
        require(receipt['gauges'] and not any(receipt['gauges'].values()) and not receipt['owned_gpu_pids'] and
                not receipt['session_workers'] and not receipt['port_listeners'],'Service release incomplete')
        freeze(OUT/'verification.json',dict(node='node14',gpu=read(path.parent/'deployment.json')['gpu_index'],
               released_unix=receipt['unix'],release=sha(path),readout=sha(OUT/'readout.json'),publication=sha(OUT/'publication.json'),
               pairing=sha(OUT/'pairing.json'),plan=sha(OUT/'plan.json'),offline_replay=True))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','run','confirm','verify'))
    args=cli.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='confirm':
        study.t.p.final.confirm(OUT,sha(OUT/'plan.json'))
    else:
        run(args.action=='run')

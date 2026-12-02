"""Node14 full-corpus, question-only 120B retrieval and offline response replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
import time
from unittest.mock import patch

import httpx
from scripts import compare_question_retrieval as study
from scripts import run_two_level_blind_trial as trial
from scripts import run_structured_final as structured

read, freeze, require, digest, sha = study.read, study.freeze, study.require, study.digest, study.sha
node, transport = structured.node, structured.final
BASE = node.host.HOT/'results/qwen30b_step_verifier'
OUT = study.location(BASE)
PORT = 18463
LIMIT = 4096
CARDS = (7,6,5,4)
FILES = tuple(Path(mod.__file__) for mod in (study,trial,structured,transport,study.memory))
FILES += (Path(__file__),)
POOL_CONFIG = BASE/'english_blind_verifier/step_pure/plan.json'


def check_plan():
    plan=read(OUT/'plan.json')
    require(plan['code']=={p.name:sha(p) for p in FILES} and plan['parent']==sha(POOL_CONFIG) and
            plan['registration']==sha(OUT/'registration.json') and plan['public']==sha(OUT/'public.json')
            and plan['bm25']==sha(OUT/'bm25.json'), 'Frozen inputs or code changed')
    return plan


def prepare():
    node.node()
    study.register(BASE)
    reg=read(OUT/'registration.json')
    require(reg['ranking_prompt']==study.RANK_PROMPT,'Ranker prompt changed')
    freeze(OUT/'plan.json', dict(code={p.name:sha(p) for p in FILES},registration=sha(OUT/'registration.json'),
           public=sha(OUT/'public.json'),bm25=sha(OUT/'bm25.json'),parent=sha(POOL_CONFIG),max_tokens=LIMIT,
           first_stage='Read the full statements of every candidate, in eight balanced index shards. Select three per shard.',
           final_stage='Read complete statements of all first-stage selections in shuffled order and return an ordered top three.',
           port=PORT,model=read(POOL_CONFIG)['configuration']['model']['model'],reasoning_effort='medium'))


def initialize(online):
    from transformers import AutoTokenizer
    global public, registration, tok, client, cfg
    public=read(OUT/'public.json')
    registration=read(OUT/'registration.json')
    tok=AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    client=httpx.Client(trust_env=False) if online else None
    original=read(POOL_CONFIG)['configuration']
    config=dict(original,model=original['model']['model'],api_base=f'http://127.0.0.1:{PORT}/v1')
    cfg=dict(configuration=config,configuration_sha256=digest(config))


def select(job):
    sid,stage,aliases=job
    use=[dict(id=a,question=public['candidates'][a]) for a in aliases]
    payload=dict(candidates=use,target_question=public['targets'][sid])
    messages=[dict(role='system',content=study.RANK_PROMPT),dict(role='user',content=json.dumps(
        payload,ensure_ascii=False,separators=(',',':')).replace('<|','\\u003c|'))]
    schema=dict(type='object',properties={'ids':{'type':'array','minItems':study.K,'maxItems':study.K,
                'items':{'type':'string','enum':aliases}}},required=['ids'],additionalProperties=False)
    def validate(value):
        require(isinstance(value,dict) and set(value)=={'ids'},'Expected a ranked ID list')
        ids=value['ids']
        require(isinstance(ids,list) and all(isinstance(a,str) for a in ids)
                and len(set(ids))==len(ids)==study.K and set(ids)<=set(aliases), 'Invalid or repeated candidate ID')
        return ids
    folder=OUT/'requests'/stage/sid
    with patch.object(structured,'schema_for',return_value=schema), structured.constrained_transport():
        args=(folder,messages,LIMIT,validate,cfg)
        if (folder/'result.json').exists():
            result=transport.saved_request(*args)
        else:
            require(client is not None,'Missing recorded ranker request')
            result=transport.request_once(OUT,*args,tok,client)
    raw=read(folder/'raw.json')
    study.en.verify_visible_users(tok.decode(raw['prompt_token_ids'],skip_special_tokens=False),messages)
    require(raw['model']==cfg['configuration']['model'] and
            read(folder/'request.json')['request'].get('structured_outputs')=={'json':schema},
            'Returned model or candidate grammar differs')
    return sid, dict(selected=result['value'] or [], status=result['status'],reason=result['reason'],
                     input_tokens=result['usage']['prompt_tokens'],output_tokens=result['usage']['completion_tokens'],
                     effective_input=result['effective_input']['sha256'],raw=sha(folder/'raw.json'))


def measure(online):
    reg=read(OUT/'registration.json')
    order=reg['target_order']
    by_target={s:{} for s in order}
    rank={}
    with ProcessPoolExecutor(3,initializer=initialize,initargs=(online,),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        def stage(name, tasks):
            for sid,decision in pool.map(select,tasks):
                by_target[sid][name]=decision
            if online:
                trial.vr.atomic(OUT/'retrieval_progress.json',dict(last_stage=name,
                        completed=sum(len(x) for x in by_target.values()),unix=time.time()))
                print(name,'complete',flush=True)
        for i,group in enumerate(reg['shards']):
            name=f'group_{i+1}'
            stage(name,[(s,name,group) for s in order])
        tasks=[]
        for sid in order:
            shortlisted=[a for d in by_target[sid].values() for a in d['selected']]
            require(len(shortlisted)==len(set(shortlisted)),'Candidate appears in two shards')
            if len(shortlisted)>=study.K:
                shortlisted.sort(key=lambda a:digest([study.SEED,'final',sid,a]))
                tasks.append((sid,'final',shortlisted))
        stage('final',tasks)
        rank={sid:row.get('final',{}).get('selected',[]) for sid,row in by_target.items()}
    freeze(OUT/'model.json',rank)
    freeze(OUT/'retrieval_trace.json',by_target)


def run(online):
    node.node()
    check_plan()
    with ExitStack() as stack:
        if online:
            stack.enter_context(patch.object(trial,'TRIAL_FILES',FILES))
            _,start=stack.enter_context(trial.runtime(OUT,CARDS,PORT))
            if not (OUT/'model.json').is_file():
                start()
        measure(online)
    if not online:
        release=max(OUT.glob('service_run_*/release.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
        proof=read(release)
        require(proof['gauges'] and not any(proof['gauges'].values()) and not proof['owned_gpu_pids']
                and not proof['session_workers'] and not proof['port_listeners'], 'Owned inference service remains active')
        trace=read(OUT/'retrieval_trace.json')
        decisions=[x for row in trace.values() for x in row.values()]
        freeze(OUT/'verification.json',dict(node='node14',gpu=read(release.parent/'deployment.json')['gpu_index'],
               release=sha(release),released_unix=proof['unix'],model=sha(OUT/'model.json'),
               offline_replay=True,actual_calls=len(decisions),content_failures=sum(x['status']!='complete' for x in decisions),
               input_tokens=sum(x['input_tokens'] for x in decisions),output_tokens=sum(x['output_tokens'] for x in decisions)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','run','confirm','verify'])
    action=cli.parse_args().action
    if action=='prepare':
        prepare()
    elif action=='confirm':
        transport.confirm(OUT,sha(OUT/'plan.json'))
    else:
        run(action=='run')

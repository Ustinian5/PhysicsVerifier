"""Detached expert API and 120B workers for the same-source RAG comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
from cryptography.fernet import Fernet
from dotenv import dotenv_values

from scripts import run_expert_rag_on_node13 as bridge
from scripts.response_stream import read_response_stream

host, read, require = bridge.host, bridge.read, bridge.require
NAME = 'expert_rag_paired'
LOCAL13, LOCAL14 = bridge.NODE13.with_name(NAME), bridge.NODE14.with_name(NAME)
REQUESTS, RESPONSES = bridge.REQUESTS.with_name(NAME), bridge.RESPONSES.with_name(NAME)
EXPERT = 'gpt-6.2-astra'
API_LIMIT = 1200


def master_setup():
    from scripts import paired_rag_study as study
    study.freeze()
    plan = study.verify()
    area = LOCAL14/'node13_handoff'
    area.mkdir(parents=True, exist_ok=True, mode=0o700)
    old = read(bridge.NODE14/'node13_handoff/manifest.json')
    files = dict(old['files'])
    for file in ('scripts/run_paired_rag_workers.py','scripts/run_expert_rag_on_node13.py',
                 'scripts/response_stream.py','rule_framework/rank_output.py'):
        files[file]=host.vr.sha(host.ROOT/file)
    manifest=dict(old,design=study.sha(LOCAL14/'plan.json'),files=files,
                  author_allowlist=read(LOCAL14/'author_allowlist.json'), expert=plan['expert_model'])
    study.write(area/'manifest.json',manifest)
    key=area/'transport.key'
    if not key.exists():
        with key.open('xb') as f:
            os.fchmod(f.fileno(),0o600)
            f.write(Fernet.generate_key())
    REQUESTS.mkdir(parents=True,exist_ok=True)


def worker_setup():
    prior=read(bridge.NODE13/'weights_verified.json')
    previous=read(bridge.NODE13/'manifest.json')
    current=read(LOCAL13/'manifest.json')
    require(prior['manifest']==host.vr.sha(bridge.NODE13/'manifest.json') and
            current['weights']==previous['weights'], 'Changed baseline checkpoint')
    for name, (size,mtime) in prior['stats'].items():
        stat=(Path(current['model'])/name).stat()
        require((stat.st_size,stat.st_mtime_ns)==(size,mtime),'Rehash changed checkpoint before use')
    host.vr.atomic(LOCAL13/'weights_verified.json',dict(prior,manifest=host.vr.sha(LOCAL13/'manifest.json'),
                   prior_verified_manifest=prior['manifest']))
    RESPONSES.mkdir(parents=True,exist_ok=True)


def ask(exchange, body):
    key=host.vr.digest(body)
    exchange.put(REQUESTS/('author-'+key+'.bin'),body)
    response=RESPONSES/('author-'+key+'.bin')
    started=time.monotonic()
    while not response.exists():
        terminal=exchange.terminal(RESPONSES)
        if terminal.exists():
            raise RuntimeError('Expert worker exited: '+str(exchange.get(terminal)))
        require(time.monotonic()-started<3*API_LIMIT,'No expert response in allotted time')
        time.sleep(1)
    return exchange.get(response)


def record_incomplete(dest, file, key):
    journal=read(file)
    events=file.with_suffix('.events.jsonl')
    require(journal.get('request_sha256')==key and not journal.get('response') and
            not (dest/'raw.json').exists(), 'Completed response cannot be a transport failure')
    receipt=dict(transport_status='no_terminal_response', request=key, journal_sha256=host.vr.sha(file),
                 events_sha256=host.vr.sha(events) if events.exists() else None,
                 last_event=journal.get('last_stream_event'),provider_id=journal.get('stream_response_id'))
    host.final.immutable(dest/'incomplete.json',receipt)
    return receipt


def fetch_expert(exchange, path, client, endpoint):
    body=exchange.get(path)
    key=host.vr.digest(body)
    require(path.name=='author-'+key+'.bin' and body['model']==EXPERT and body['reasoning']=={'effort':'medium'}
            and body['tools']==[] and body['stream'] and not body['store'], 'Unknown expert request')
    messages=[dict(role='system',content=body['instructions']), *body['input']]
    sid=json.loads(messages[1]['content'])['sample_id']
    require(exchange.manifest['author_allowlist'].get(sid)==host.vr.digest(messages[:2])
            and [v['role'] for v in messages] in (['system','user'],['system','user','assistant','user']),
            'Expert request does not match its original historical first review')
    dest=LOCAL13/'expert_api'/key
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    target=dest/'raw.json'
    host.final.immutable(dest/'request.json',body)
    if (dest/'incomplete.json').exists():
        exchange.put(RESPONSES/path.name, read(dest/'incomplete.json'))
        return
    if not target.exists():
        journals=sorted(dest.glob('attempt-*.json'))
        for saved in journals:
            rec=read(saved)
            if rec.get('response') and rec['response'].get('status') in ('completed','incomplete'):
                host.final.immutable(target,rec['response'])
                break
            require(rec.get('retryable'), 'Uncertain or rejected expert API call: '+str(saved))
    for attempt in range(len(list(dest.glob('attempt-*.json')))+1,7):
        if target.exists():
            break
        file=dest/f'attempt-{attempt:02}.json'
        start=time.monotonic()
        rec=dict(request_sha256=key, started_unix=time.time(), endpoint='/responses')
        host.vr.atomic(file,rec)
        with client.stream('POST',endpoint,json=body,timeout=API_LIMIT) as res:
            rec['http_status']=res.status_code
            if not res.is_success:
                content=res.read()
                try:
                    error=json.loads(content).get('error',{})
                except ValueError:
                    error={}
                rec['error_code']=error.get('code') if isinstance(error,dict) else None
                rec['retryable']=(res.status_code==429 and rec['error_code'] in
                                  ('account_rate_limit_exceeded','rate_limit_exceeded'))
                host.vr.atomic(file,rec)
                require(rec['retryable'], f'Expert API returned {res.status_code} ({rec["error_code"]})')
                time.sleep(60)
                continue
            try:
                result=read_response_stream(res,rec,file,started=start,timeout=API_LIMIT,save=host.vr.atomic)
            except (RuntimeError,httpx.TransportError) as exc:
                if not isinstance(exc,httpx.TransportError) and str(exc)!='stream ended without terminal response; no automatic retry':
                    raise
                exchange.put(RESPONSES/path.name,record_incomplete(dest,file,key))
                return
            require(result.get('model')==EXPERT and result.get('id') and
                    (result.get('reasoning') or {}).get('effort')=='medium','Unexpected provider model or effort')
            host.final.immutable(target,result)
    require(target.exists(),'Rolling request limit still active after six attempts')
    exchange.put(RESPONSES/path.name,read(target))


def author_worker(exchange):
    settings=dotenv_values(bridge.REPO13/'.env')
    base=settings['OPENAI_BASE_URL'].rstrip('/')
    require(urlsplit(base).scheme=='https' and urlsplit(base).hostname=='yeysai.com','Unknown project API endpoint')
    with httpx.Client(headers={'Authorization':'Bearer '+settings['OPENAI_API_KEY']}) as client, \
         ThreadPoolExecutor(max_workers=3) as pool:
        running={}
        while not exchange.terminal(REQUESTS).exists():
            for path,job in list(running.items()):
                if job.done():
                    job.result()
                    del running[path]
            for path in sorted(REQUESTS.glob('author-*.bin')):
                if len(running)>=3:
                    break
                if path not in running and not (RESPONSES/path.name).exists():
                    running[path]=pool.submit(fetch_expert,exchange,path,client,base+'/responses')
            time.sleep(1)


def coordinate(exchange, offline=False):
    from transformers import AutoTokenizer
    from scripts import paired_rag_study as study
    require(study.sha(LOCAL14/'plan.json')==exchange.design,'Study manifest mismatch')
    study.verify()
    def expert(body):
        if offline:
            return exchange.get(RESPONSES/('author-'+host.vr.digest(body)+'.bin'))
        return ask(exchange,body)
    study.build(expert)
    tokenizer=AutoTokenizer.from_pretrained(host.HOT/'models/gpt-oss-120b',local_files_only=True)
    ctx=SimpleNamespace(client=None if offline else exchange,url='' if offline else bridge.BASE+'/v1',tokenizer=tokenizer)
    with patch.object(study.t,'OUT',study.OUT),patch.object(study.t.wire,'DATE',study.t.node.CHECK_DATE):
        study.generate(ctx)
        study.score(ctx)


def run(is_worker, action, attempt):
    area=LOCAL13 if is_worker else LOCAL14/'node13_handoff'
    work=area/f'attempt-{attempt}'
    work.mkdir(parents=True,exist_ok=True)
    exchange=bridge.Exchange(area,attempt)
    worker_patch=area/'worker_patch.json'
    if is_worker and worker_patch.exists():
        proof=read(worker_patch)
        key='scripts/run_paired_rag_workers.py'
        require(proof['design']==exchange.design and exchange.manifest['files'][key]==proof['before'] and
                host.vr.sha(bridge.REPO13/key)==proof['after'],'Worker patch drift')
        exchange.manifest['files'][key]=proof['after']
    if action=='confirm':
        ready=read(work/'disconnect_ready.json')
        require(ready['configuration_sha256']==exchange.design and time.time()-ready['unix']>=5 and
                host.final.base.runtime.process_identity(ready['pid'])==ready['process_start'],'Reconnect required')
        host.vr.atomic(work/'disconnect_acceptance.json',dict(ready,passed=True,confirmed_unix=time.time()))
        return
    if action=='verify':
        require(not is_worker,'Replay on original evidence node')
        coordinate(exchange,True)
        release=exchange.get(RESPONSES/f'node13-release-{attempt}.bin')
        require(not any(release['gauges'].values()) and not release['owned_gpu_pids'] and
                not release['port_listeners'] and not release['session_workers'],'GPU not released')
        host.final.immutable(area/'verification.json',dict(design=exchange.design,release=release,
            offline_replay=True, expert_requests=len(list(REQUESTS.glob('author-*.bin'))),
            verifier_requests=len(list(REQUESTS.glob('request-*.bin'))),
            results_sha256=host.vr.sha(LOCAL14/'paired.json')))
        return
    box=RESPONSES if is_worker else REQUESTS
    with host.final.base.r.run_lock(area/'active.lock'),ExitStack() as patches:
        for key,value in dict(NODE13=LOCAL13,NODE14=LOCAL14,REQUESTS=REQUESTS,RESPONSES=RESPONSES).items():
            patches.enter_context(patch.object(bridge,key,value))
        host.final.base.runtime.wait_detached(work,exchange.design)
        try:
            if is_worker:
                # CPU-only historical authoring ends when the first real verifier request arrives.
                # Propagate author failures immediately, before waiting for a GPU request.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    task=pool.submit(author_worker,exchange)
                    try:
                        while not next(REQUESTS.glob('request-*.bin'),None) and not exchange.terminal(REQUESTS).exists():
                            if task.done():
                                task.result()
                                break
                            time.sleep(1)
                        if not exchange.terminal(REQUESTS).exists():
                            bridge.worker(exchange,work)
                    except BaseException as exc:
                        exchange.put(exchange.terminal(box),dict(state='failed',reason=str(exc)))
                        raise
                if (work/'release.json').exists():
                    bridge.export_release(exchange,work)
            else:
                coordinate(exchange)
        except BaseException as exc:
            exchange.put(exchange.terminal(box),dict(state='failed',reason=str(exc)))
            raise
        exchange.put(exchange.terminal(box),dict(state='complete'))
        host.vr.atomic(work/'complete.json',dict(design=exchange.design,unix=time.time()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['setup','run','confirm','verify'])
    cli.add_argument('--attempt',type=int,default=1)
    args=cli.parse_args()
    name=socket.gethostname().split('.')[0]
    require(name in ('node13','node14') and args.attempt>0,'Use an authorized server')
    if args.action=='setup':
        (worker_setup if name=='node13' else master_setup)()
    else:
        run(name=='node13',args.action,args.attempt)


if __name__=='__main__':
    main()

"""Replay construction-only Astra reviews for the one-pass, matched historical-case study."""
import argparse
import json
import re
import socket
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

from scripts import run_final_answer_revision as final
from scripts.response_stream import read_response_stream

read, sha, digest, require = final.vr.read, final.vr.sha, final.vr.digest, final.require
freeze = final.immutable
NAME = 'single_pass_expert_rag'
EXPERT = 'gpt-6.2-astra'
MASTER = Path('/data0/zengzheni/PhysicsVerifier-huhengyuan/results/qwen30b_step_verifier/english_blind_verifier') / NAME
AUTHOR = Path('/data2/visitor/huhengyuan/physicsverifier_results') / NAME
REPO = Path(__file__).resolve().parents[1]
QA = read(REPO/'experiments/verified_case_delivery.json')['review_instructions']


def final_text(result):
    outputs = [''.join(v['text'] for v in item['content']) for item in result['output']
               if item['type']=='message' and item['role']=='assistant' and item.get('phase') in (None,'final_answer')]
    outputs = [v.strip() for v in outputs if v.strip()]
    require(len(outputs)==1, 'Expected one final author message')
    return outputs[0]


def packet(sid, corpus, cfg, taxonomy, catalog):
    from scripts import run_small_rag_study as prior
    A=prior.prior
    require(sid in catalog, 'Expected a published historical error case')
    row = corpus[sid]
    _, messages, receipt = prior.historical_request(row, cfg, taxonomy)
    require(receipt['value']['semantic_audit']['status'] == 'error_found' and
            sha(A.SOURCE/'experiences'/(sid+'.json')) == catalog[sid]['experience_sha256'], 'Unbound source')
    body = A.api_request(messages, cfg)
    record = dict(source=sid, body=body, key=digest(body))
    # Reuse only real independent Astra responses, identified by the exact first historical request.
    for root in (prior.OUT, A.OUT):
        first = root/'expert_api'/record['key']/'response.json'
        if first.is_file():
            require(read(first.with_name('request.json')) == body, 'Historical author request drift')
            response = read(first)
            if response['status'] == 'completed':
                require(response['model'] == A.EXPERT and response['reasoning']['effort']=='medium', 'Author changed')
                record['first_archived'] = dict(raw=response, path=str(first), sha256=sha(first))
                break
    return record


def prepare(names, batch):
    from scripts import run_small_rag_study as prior
    A=prior.prior
    corpus = prior.t.historical.corpus()
    catalog = read(A.PARENT/'catalog.json')
    ids = read(names)
    require(len(ids)==len(set(ids)) and ids, 'Repeated or empty author source list')
    folder = MASTER/'author_inputs'/batch
    cfg, taxonomy = read(A.SOURCE/'plan.json')['configuration'], read(A.SOURCE/'taxonomy.json')
    jobs = {}
    for sid in ids:
        path = folder/(sid+'.json')
        freeze(path, packet(sid,corpus,cfg,taxonomy,catalog))
        jobs[sid] = sha(path)
    freeze(folder/'manifest.json', dict(jobs=jobs, code=sha(Path(__file__)), qa=QA, model=EXPERT, screen=prior.t.p.SENSITIVE.pattern))


def call(store, body, client, url):
    key = digest(body)
    out = store/key
    freeze(out/'request.json', body)
    resp = out/'response.json'
    if not resp.is_file():
        journal = out/'transport.json'
        if journal.is_file():
            record = read(journal)
            require(record.get('response',{}).get('status') in ('completed','incomplete'),
                    'Earlier API request has no usable terminal response: '+str(journal))
            result = record['response']
        else:
            clock = time.monotonic()
            rec = dict(request=key, started_unix=time.time())
            final.vr.atomic(journal,rec)
            with client.stream('POST', url, json=body, timeout=1200) as response:
                if not response.is_success:
                    try:
                        err = json.loads(response.read()).get('error',{})
                    except ValueError:
                        err = {}
                    code = err.get('code') if isinstance(err,dict) else None
                    final.vr.atomic(journal,dict(rec,http_status=response.status_code,error_code=code))
                    raise RuntimeError(f'Expert API: HTTP {response.status_code}, code {code}')
                result = read_response_stream(response,rec,journal,started=clock,timeout=1200,save=final.vr.atomic)
        freeze(resp,result)
    result = read(resp)
    require(result['model']==EXPERT and result['reasoning']['effort']=='medium' and result['id'], 'Wrong author')
    return result


def run(batch, confirm):
    require(socket.gethostname().split('.')[0]=='node13', 'Use the registered author server')
    jobs = AUTHOR/'author_inputs'/batch
    manifest = read(jobs/'manifest.json')
    require(sha(Path(__file__))==manifest['code'] and manifest['qa']==QA and manifest['model']==EXPERT,
            'Changed author implementation')
    out = AUTHOR/'author_runs'/batch
    out.mkdir(parents=True,exist_ok=True)
    if confirm:
        final.confirm(out,sha(jobs/'manifest.json'))
        return
    settings = dotenv_values(REPO/'.env')
    base = settings['OPENAI_BASE_URL'].rstrip('/')
    require(urlsplit(base).scheme=='https' and urlsplit(base).hostname=='yeysai.com','Unregistered expert endpoint')
    with final.base.r.run_lock(AUTHOR/'author.lock'), httpx.Client(headers={
            'Authorization':'Bearer '+settings['OPENAI_API_KEY']}) as client:
        final.base.runtime.wait_detached(out,sha(jobs/'manifest.json'))
        for sid, checksum in manifest['jobs'].items():
            f = jobs/(sid+'.json')
            require(sha(f)==checksum,'Changed construction source')
            item=read(f)
            body=item['body']
            require(item['key']==digest(body) and json.loads(body['input'][0]['content'])['sample_id']==sid,
                    'Wrong historical first review')
            stage=AUTHOR/'author_reviews'/(sid+'.json')
            if stage.exists():
                require(read(stage)['first_request']==item['key'],'Source changed on resume')
                continue
            archived=item.get('first_archived')
            first=archived['raw'] if archived else call(AUTHOR/'author_api',body,client,base+'/responses')
            result=dict(source=sid,first_request=item['key'],first_response=digest(first),archived=bool(archived),
                        model=EXPERT,first_status=first['status'])
            if first['status']=='completed':
                draft=final_text(first)
                require(not re.search(manifest['screen'],draft,re.I),'Ineligible draft')
                # This new session receives only the original historical user packet and the source author's draft.
                evidence=json.loads(body['input'][0]['content'])
                qa_body=dict(body,instructions=QA+' Return only the JSON object. Give a line range for each confirmed error.',
                             input=[dict(role='user',content=json.dumps(dict(historical_input=evidence,
                                        historical_first_review=draft), ensure_ascii=False))])
                checked=call(AUTHOR/'author_api',qa_body,client,base+'/responses')
                result.update(qa_request=digest(qa_body),qa_response=digest(checked),qa_status=checked['status'])
                if checked['status']=='completed':
                    value=final_text(checked).strip().removeprefix('```json').removesuffix('```').strip()
                    try:
                        obj=json.loads(value)
                        require(set(('status','summary','key_errors','uncertain'))<=set(obj),'Missing review fields')
                        require(not re.search(manifest['screen'],value,re.I),'Ineligible corrected review')
                        for e in obj['key_errors']:
                            require(1<=e['line_start']<=e['line_end']<=len(evidence['prediction_lines']) and
                                    e['message'].strip() and e['correction'].strip(),'Invalid cited source lines')
                        result['review']={k:obj[k] for k in ('status','summary','key_errors','uncertain')}
                    except (ValueError,KeyError,TypeError) as exc:
                        result['format_failure']=str(exc)
            freeze(stage,result)
        freeze(out/'done.json',dict(manifest=sha(jobs/'manifest.json'),sources=len(manifest['jobs'])))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','run','confirm'))
    cli.add_argument('batch');cli.add_argument('--sources',type=Path)
    args=cli.parse_args()
    if args.action=='prepare':
        require(socket.gethostname().split('.')[0]=='node14','Prepare in the authoritative checkout')
        prepare(args.sources,args.batch)
    else:
        run(args.batch,args.action=='confirm')

if __name__=='__main__':
    main()

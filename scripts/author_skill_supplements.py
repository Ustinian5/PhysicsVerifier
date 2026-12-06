"""Author supplemental skills from the six frozen historical records, without target data."""
import argparse
import json
from pathlib import Path
import time

import httpx
from dotenv import dotenv_values

from scripts import expert_skill_transfer_study as study
from scripts import run_expert_skill_single_pass_node13 as node
from scripts.response_stream import read_response_stream
from scripts.timed_retrieval_runtime import detached

base = study.base
MODEL = 'gpt-6.2-astra'
URL = 'https://yeysai.com/v1'


def register_request(out,job,source,history,prior,prompt):
    payload = dict(historical_record=history, existing_skill=prior)
    body = dict(model=MODEL, reasoning={'effort':'medium'}, tools=[], stream=True, store=False,
                max_output_tokens=8192, instructions=prompt, input=[dict(role='user',content=json.dumps(payload,ensure_ascii=False))])
    base.transport.immutable(out/'requests'/f'{job}.json',body)
    return dict(source=source,request=base.digest(body),errors=len(history['historical_audit']['key_errors']))


def prepare(results):
    folder = results/'english_blind_verifier'
    expert = folder/'expert_skill_trial'
    out = folder/study.AREA/'source-supplements'
    prompt = (study.DESIGN/'supplement_author.txt').read_text().strip()
    pairs = base.read(base.cohort.REGISTER)['pairs'] + base.read(base.DESIGN/'protocol.json')['additional_pairs']
    bank = base.read(expert/'banks.json')
    jobs = {}
    for pair in pairs:
        job = pair['skill_job']
        if job in jobs:
            continue
        packet = base.read(expert/'writer_inputs'/f'{job}.json')
        author = base.read(expert/'authoring/expert'/f'{job}.json')
        prior, = author['skills']
        if (base.digest(packet) != job or author != bank[job]['expert'] or author['model'] != MODEL
                or author['source'] != job or base.digest(prior) != pair['skill_sha256']):
            raise ValueError('Unverified source packet or previous skill')
        jobs[job] = register_request(out,job,pair['source_id'],packet['historical_record'],prior,prompt)
    base.transport.immutable(out/'freeze.json',dict(model=MODEL, jobs=jobs, prompt=base.sha(study.DESIGN/'supplement_author.txt')))
    return out, jobs


def prepare_new_sources(results):
    folder = results/'english_blind_verifier'
    previous = folder/'single_pass_expert_rag'
    out = folder/study.AREA/'additional-sources'
    prompt = (study.DESIGN/'supplement_author.txt').read_text().strip() + '\nThere is no existing skill for this historical source.'
    register = study.DESIGN/'additional_sources.json'
    allowed = {v['id'] for v in base.read(folder/'build_scope_audit.json')['source_rows'] if v['disposition']=='full_question'}
    excluded = base.read(folder/'gold_principle_trial/source_isolation_exclusions.json')
    bench,_ = base.cohort.benchmark(results/'aligned_old99/evaluation')
    screen = base.FamilyScreen(bench)
    jobs = {}
    for source,spec in base.read(register).items():
        old = base.read(previous/'historical_inputs'/f'{source}.json')
        audit = base.read(previous/spec['review_file'])
        if spec['review_file'].startswith('archived_'):
            audit = audit[source]
        if (source not in allowed or source in excluded or base.digest(old) != audit['first_request']
                or base.digest(audit['review']) != spec['review_sha256']):
            raise ValueError('Unverified historical source or expert review')
        sub = json.loads(old['input'][0]['content'])
        if screen.matches(dict(id=source,question=sub['question'],context=sub.get('Background from the construction problem source',''),
                prediction=''.join(x['text'] for x in sub['prediction_lines']),
                answer='\n'.join(sub['Official exam reference answer for the current problem']))):
            raise ValueError('Source family overlaps benchmark')
        history = dict(historical_audit=audit['review'],historical_submission=sub)
        jobs[source] = register_request(out,source,source,history,None,prompt)
    base.transport.immutable(out/'freeze.json',dict(model=MODEL,jobs=jobs,registry=base.sha(register)))
    return out,jobs


def prepare_operations(results):
    blind = results/'english_blind_verifier'
    out = blind/study.AREA/'operation-author'
    prompt = (study.DESIGN/'operation_author.txt').read_text().strip()
    cards = base.read(study.DESIGN/'operation_inputs.json')
    jobs = {}
    for signature, card in cards.items():
        if set(card) != {'title','text'} or base.digest(card)!=signature:
            raise ValueError('Unexpected historical method')
        body = dict(model=MODEL, reasoning={'effort':'medium'}, tools=[], stream=True, store=False,
                    max_output_tokens=8192, instructions=prompt,
                    input=[dict(role='user',content=json.dumps(card,ensure_ascii=False))])
        base.transport.immutable(out/'requests'/f'{signature}.json',body)
        jobs[signature] = dict(source=signature,request=base.digest(body),errors=1)
    base.transport.immutable(out/'freeze.json',dict(model=MODEL,jobs=jobs,prompt=base.digest(prompt)))
    return out,jobs


def request(out, job, spec, settings, *, quota_retries=0):
    body = base.read(out/'requests'/f'{job}.json')
    if base.digest(body) != spec['request']:
        raise ValueError('Author input changed')
    folder = out/'responses'/job
    for attempt in range(2*(quota_retries+1)):
        slot = ('OPENAI_API_KEY','BACKUP')[attempt % 2]
        suffix = '' if attempt<2 else '-retry'+str(attempt//2)
        path = folder/f'{slot}{suffix}.json'
        if not path.exists():
            if not settings.get(slot):
                continue
            if attempt>=2:
                time.sleep(min(120,10*2**(attempt//2)))
            rec = dict(body=spec['request'], slot=slot, started=time.time())
            base.transport.immutable(path,rec)
            with httpx.Client(headers={'Authorization':'Bearer '+settings[slot]}, follow_redirects=False) as client:
                try:
                    with client.stream('POST',URL+'/responses',json=body,timeout=1200) as response:
                        read_response_stream(response,rec,path,started=time.monotonic(),timeout=1200,save=node.host.vr.atomic)
                except httpx.HTTPStatusError:
                    pass
        saved = base.read(path)
        if saved['body'] != spec['request']:
            raise ValueError('Response belongs to a different request')
        result = saved.get('response') or {}
        if quota_retries and (saved.get('http_status')==429 or (result.get('error') or {}).get('code')=='rate_limit_exceeded'):
            continue
        if saved.get('http_status') in (402,429) and slot=='OPENAI_API_KEY':
            continue
        if (result.get('status') not in ('completed','incomplete') or result.get('model') != MODEL
                or (result.get('reasoning') or {}).get('effort') != 'medium'):
            raise ValueError('Unresolved author response: '+str(path))
        skills, reason = [], None
        try:
            if result['status'] != 'completed':
                raise ValueError(result['status'])
            parts = [p['text'] for m in result['output'] if m.get('type') == 'message'
                     for p in m.get('content',[]) if p.get('type') == 'output_text']
            parsed = base.checker.parse_json(''.join(parts))
            if not isinstance(parsed.get('skills'),list):
                raise ValueError('Missing skills list')
            for item in parsed['skills']:
                if (set(item) != {'source_error','title','text'} or type(item['source_error']) is not int
                        or not 1 <= item['source_error'] <= spec['errors']
                        or not all(isinstance(item[k],str) and item[k].strip() for k in ('title','text'))):
                    raise ValueError('Invalid source error or method')
            skills = parsed['skills']
        except (KeyError, TypeError, ValueError) as exc:
            reason = str(exc)
        base.transport.immutable(out/'cards'/f'{job}.json',dict(source=spec['source'], historical_job=job,
                request=spec['request'], receipt=base.sha(path), model=MODEL, skills=skills, reason=reason))
        return
    raise ValueError('No available project credential for this request')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run','confirm'))
    parser.add_argument('--attempt', type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--new-sources', action='store_true')
    mode.add_argument('--operations', action='store_true')
    args = parser.parse_args()
    node.check_host()
    prepare_batch = prepare_new_sources if args.new_sources else prepare
    if args.operations:
        prepare_batch = prepare_operations
    out, jobs = prepare_batch(node.RUNS/'skill_transfer_inputs')
    def run(folder):
        settings = dotenv_values(base.cohort.PROJECT/'.env',interpolate=False)
        if (settings.get('OPENAI_BASE_URL') or '').rstrip('/') != URL:
            raise ValueError('Unexpected project author endpoint')
        for job in sorted(jobs):
            request(out, job, jobs[job], settings)
        base.transport.immutable(out/'complete.json',{job:base.sha(out/'cards'/f'{job}.json') for job in jobs})
    detached(out,args.attempt,base.sha(out/'freeze.json'),run,args.action=='confirm',check_host=node.check_host)


if __name__ == '__main__':
    main()

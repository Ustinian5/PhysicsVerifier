"""Portable replay of the 20-paper audit-only RAG trial and a separate masked expert audit."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import httpx
from dotenv import dotenv_values

from scripts import author_skill_supplements as author
from scripts import expert_skill_single_pass as base
from scripts import run_expert_skill_single_pass_node13 as node
from scripts.timed_retrieval_runtime import detached

read, sha, digest = base.read, base.sha, base.digest
write, require = base.transport.immutable, node.host.require
DESIGN = base.cohort.PROJECT/'experiments/rag_trace'
AREA = 'rag_trace_20261205'
ARMS = ('pure', 'production', 'expert')


def evidence(folder):
    rec = read(folder/'result.json')
    for name, expected in rec['files'].items():
        require(sha(folder/Path(name).name) == expected, 'Archived file changed')
    req = read(folder/'request.json')
    body, raw = req['request'], read(folder/'raw.json')
    content = read(folder/'response.json')['content']
    require(req['request_sha256'] == digest(body) and rec['input_sha256'] == digest(body['messages'])
            and raw['model'] == body['model'] == base.judge.contract()['model']
            and digest(raw['prompt_token_ids']) == rec['effective_input']['sha256']
            and raw['choices'][0]['message']['content'] == content
            and 'Current date: 2026-11-03' in rec['effective_input']['system_header']
            and body['reasoning_effort'] == 'medium' and body['temperature'] == 0,
            'Archived request or response changed')
    return body, rec, content


def archive(results):
    old = results/'english_blind_verifier/single_pass_expert_rag/audit_only'
    for name, expected in read(DESIGN/'original.json').items():
        require(sha(old/name) == expected, 'Wrong RAG archive: '+name)
    public, routes, banks, published = [read(old/(k+'.json')) for k in ('public','routes','banks','publication')]
    bench, _ = base.cohort.benchmark(results/'aligned_old99/evaluation')
    rows = {r['id']:r for r in bench if r['id'] in public}
    require(set(rows) == set(routes) == set(published) == set(public) and len(rows)==20, 'Missing paper')
    for sid,row in rows.items():
        link = routes[sid]
        require(link['source_family'] != link['target_family'], 'Same family')
        for arm in ARMS:
            path = old/'checks'/arm/sid
            req, rec, content = evidence(path)
            item = published[sid][arm]
            raw_diags = base.checker.parse_json(content)['diagnostics']
            for diag in raw_diags:
                diag['evidence']['quote'] = diag['evidence']['quote'].strip()
                diag['message'] = diag['message'].strip()
            require(item['request']==sha(path/'request.json') and item['raw']==sha(path/'raw.json')
                    and item['diagnostics']==rec['value']==raw_diags
                    and rec['status']==item['status']=='complete', 'Checker publication drift')
            sys, case, target = req['messages']
            expected = None if arm=='pure' else {'historical_review':banks[link['source']][arm]['historical_review']}
            require(json.loads(case['content'])=={'historical_library_case':expected}, 'Case not delivered')
            current = json.loads(target['content'])['current_submission']
            require(current == dict(question=row['question'],context=row['context'],
                       answer_lines=[[i,s] for i,s in enumerate(row['prediction'].splitlines(True),1)]),
                    'Different submission')
            common = dict(req, messages=[sys,target])
            if arm=='pure':
                original = common
            require(common==original, 'Unpaired prompts')
    return old, rows, published


def replay(results):
    old, rows, pub = archive(results)
    original = read(old/'scoring/decisions.json')
    bindings = read(old/'scoring/publication.json')['bindings']
    details = {a:[] for a in ARMS}
    seen = set()
    for b in bindings:
        sid, arm = b['id'], b['arm']
        item, row = pub[sid][arm], rows[sid]
        require(b['result_sha256']==digest(item), 'Bad publication binding')
        verdicts = []
        for diag, key in zip(item['diagnostics'], b['keys'], strict=True):
            msgs = base.judge.lines.messages(row, diag)
            body, rec, content = evidence(old/'blind_judge/judgments'/key)
            require(body['messages']==msgs and digest([sid,msgs])==key, 'Judge input drift')
            if rec['status']=='complete':
                val = base.judge.lines.validate(row,base.checker.parse_json(content))
                require(val==original[key]==rec['value'], 'Judge output drift')
            else:
                require(original[key]['location_status']==rec['status']=='content_failure'
                        and original[key]['effective_decision']['disposition']=='unclear', 'Failure drift')
            seen.add(key)
            verdicts.append(original[key])
        detail = base.judge.reuse.location.score_row(row,item,[v['effective_decision'] for v in verdicts],
                                                     [v['span'] for v in verdicts])
        details[arm].append(detail)
    scores = {a:base.judge.judge.match.summarize(v) for a,v in details.items()}
    require(seen==set(original) and details==read(old/'scoring/details.json')
            and scores==read(old/'readout.json')['full']['metrics'], 'Historical scores drifted')
    return old, rows, pub, scores


def api_request(out, name, body, settings):
    path = out/'requests'/f'{name}.json'
    require(read(path)==body,'Request changed')
    for slot in ('OPENAI_API_KEY','BACKUP'):
        target = out/'responses'/name/f'{slot}.json'
        if not target.exists():
            if not settings.get(slot):
                continue
            rec = dict(body=digest(body),slot=slot,started=time.time())
            write(target,rec)
            with httpx.Client(headers={'Authorization':'Bearer '+settings[slot]},follow_redirects=False) as client:
                try:
                    with client.stream('POST',author.URL+'/responses',json=body,timeout=1200) as response:
                        author.read_response_stream(response,rec,target,started=time.monotonic(),timeout=1200,
                                                    save=node.host.vr.atomic)
                except httpx.HTTPStatusError:
                    pass
        saved = read(target)
        require(saved['body']==digest(body), 'Request changed')
        if saved.get('http_status') in (402,429) and slot=='OPENAI_API_KEY':
            continue
        resp = saved.get('response') or {}
        require(resp.get('status')=='completed' and resp.get('model')==author.MODEL
                and resp.get('reasoning',{}).get('effort')=='medium','Incomplete response: '+name)
        text = ''.join(p['text'] for m in resp['output'] if m['type']=='message'
                       for p in m['content'] if p['type']=='output_text')
        # The reviewer sometimes returns the items array without its object wrapper.
        if text.lstrip().startswith('['):
            return {'items':json.loads(text)}
        return base.checker.parse_json(text)
    raise ValueError('No available project credential')


def masked(row, pub):
    mapping, items = {}, []
    for arm, packet in pub.items():
        for i,d in enumerate(packet['diagnostics']):
            tag = digest([row['id'],arm,i,d])[:8]
            require(tag not in mapping, 'Duplicate tag')
            mapping[tag] = [arm,i]
            items.append(dict(id=tag,message=d['message'],quote=d['evidence']['quote']))
    return mapping, dict(question=row['question'],context=row['context'],answer=row['prediction'],
                         roots=row['roots'],candidates=sorted(items,key=lambda x:x['id']))


def response_body(prompt, data):
    return dict(model=author.MODEL, reasoning={'effort':'medium'}, tools=[], stream=True, store=False,
                max_output_tokens=8192, instructions=prompt,
                input=[dict(role='user',content=json.dumps(data,ensure_ascii=False,sort_keys=True))])


def audit_plan(results):
    old, rows, pub, scores = replay(results)
    out = old.parents[1]/AREA/'audit'
    jobs, index = {}, {}
    for sid,row in rows.items():
        index[sid], data = masked(row,pub[sid])
        if data['candidates']:
            jobs[sid] = response_body((DESIGN/'rejudge.txt').read_text(),data)
            write(out/'requests'/f'{sid}.json',jobs[sid])
    write(out/'freeze.json',dict(jobs={k:digest(v) for k,v in jobs.items()},index=index,
                                  archive=read(DESIGN/'original.json'),scores=scores))
    return out, rows, jobs, index


def sensitivity(out, rows, index, old_details):
    """Same 20 sheets and all published diagnoses on both sides, one credit per root."""
    report = read(out/'independent.json')
    by_arm, comparison = {}, {}
    for arm in ARMS:
        previous = {r['id']:r for r in old_details[arm]}
        cases = []
        changed = {}
        for sid in rows:
            old = previous[sid]
            before = {m['root_id'] for m in old['matches']}
            after = set()
            if index[sid]:
                for d in read(out/'decisions'/f'{sid}.json'):
                    if index[sid][d['id']][0]==arm and d['decision']=='match':
                        after.add(sid+'/'+d['root'])
            if before!=after:
                changed[sid] = dict(add=sorted(after-before),remove=sorted(before-after))
            cases.append(dict(id=sid,gt=old['gt'],hits=len(after),locatable=old['published']))
        summary = report[arm]
        n = sum(x['locatable'] for x in cases)
        g = sum(x['gt'] for x in cases)
        h = sum(x['hits'] for x in cases)
        require(n==summary['all_published'] and len(summary['distinct_hits'])==h
                and summary['f1_all']==2*h/(n+g),'Independent score discrepancy')
        by_arm[arm] = cases
        comparison[arm] = dict(n=n,gt=g,distinct_hits=h,precision=h/n,recall=h/g,f1=2*h/(n+g),
                               old_same_denominator_f1=2*sum(x['hits'] for x in previous.values())/(n+g),
                               changed=changed)
    return dict(scope='independent sensitivity only, all diagnoses',model=author.MODEL,
                arms=comparison,expert_vs_pure=base.paired_f1(by_arm['pure'],by_arm['expert']),
                inputs_sha256=sha(out/'freeze.json'),output_sha256=sha(out/'independent.json'),
                decisions={s:sha(out/'decisions'/f'{s}.json') for s in index if index[s]})


def fixed_locations(out, rows, index):
    """Change only the semantic verdict, preserving original locatability, assignment and denominators."""
    old = out.parents[1]/'single_pass_expert_rag/audit_only'
    publication = read(old/'publication.json')
    original = read(old/'scoring/decisions.json')
    previous = read(old/'scoring/details.json')
    details = {a:[] for a in ARMS}
    for binding in read(old/'scoring/publication.json')['bindings']:
        sid, arm = binding['id'], binding['arm']
        votes, spans = [], []
        if binding['keys']:
            items = {tuple(index[sid][d['id']]):d for d in read(out/'decisions'/f'{sid}.json')}
        for i,key in enumerate(binding['keys']):
            d = items[arm,i]
            loc = original[key]
            votes.append(dict(disposition='same_root' if d['decision']=='match' else 'other_claim',
                              root_ids=[d['root']] if d['decision']=='match' else [],
                              source_quote=loc['effective_decision']['source_quote'],rationale=d['reason']))
            spans.append(loc['span'])
        row = base.judge.reuse.location.score_row(rows[sid],publication[sid][arm],votes,spans)
        prior = previous[arm][len(details[arm])]
        require(all(row[k]==prior[k] for k in ('id','published','locatable','gt')), 'Denominator changed')
        details[arm].append(row)
    write(out/'fixed_details.json',details)
    return dict(scope='sensitivity only, keep original locations',model=author.MODEL,
                scores={arm:base.judge.judge.match.summarize(result) for arm,result in details.items()},
                expert_vs_pure=base.paired_f1(details['pure'],details['expert']),
                details=sha(out/'fixed_details.json'),review=sha(out/'sensitivity.json'))


def audit(out, rows, jobs, index):
    settings = dotenv_values(base.cohort.PROJECT/'.env',interpolate=False)
    require(settings['OPENAI_BASE_URL'].rstrip('/')==author.URL, 'Unexpected endpoint')
    def one(sid):
        result = api_request(out,sid,jobs[sid],settings)['items']
        require(len(result)==len(index[sid]) and {x['id'] for x in result}==set(index[sid]),'Incomplete audit')
        roots = {r['root_id'] for r in rows[sid]['roots']}
        for item in result:
            require(item['decision'] in ('match','reversed','other','uncertain') and item['reason'].strip()
                    and (item['decision']!='match' or item['root'] in roots),'Invalid decision')
        write(out/'decisions'/f'{sid}.json',result)
        print(sid,len(result),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,sorted(jobs)))
    report = {}
    for arm in ARMS:
        hits, decisions, weak = [], Counter(), []
        for sid in jobs:
            for item in read(out/'decisions'/f'{sid}.json'):
                if index[sid][item['id']][0]!=arm:
                    continue
                decisions[item['decision']]+=1
                if item['decision']=='match':
                    hits.append(sid+'/'+item['root'])
                    if not item['quote'].strip() or item['quote'] not in rows[sid]['prediction']:
                        weak.append([sid,item['id']])
        n = sum(decisions.values())
        gt = sum(len(row['gt']) for row in rows.values())
        report[arm] = dict(all_published=n, distinct_hits=sorted(set(hits)), evidence_to_review=weak,
                          decisions=dict(decisions),gt=gt,f1_all=2*len(set(hits))/(n+gt))
    write(out/'independent.json',report)
    previous = read(out.parents[1]/'single_pass_expert_rag/audit_only/scoring/details.json')
    write(out/'sensitivity.json',sensitivity(out,rows,index,previous))
    write(out/'fixed_scores.json',fixed_locations(out,rows,index))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','confirm'])
    p.add_argument('--attempt',type=int,default=1)
    args = p.parse_args()
    if args.action=='prepare':
        root = base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        node.check_host()
        root = node.RUNS/'skill_transfer_inputs'
    folder, bench, requests, keys = audit_plan(root)
    if args.action=='prepare':
        print(folder,len(requests))
    else:
        detached(folder,args.attempt,sha(folder/'freeze.json'),lambda _:audit(folder,bench,requests,keys),
                 args.action=='confirm',check_host=node.check_host)

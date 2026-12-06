"""Check one possible omission after a locked first review. Keep each trace outside the judge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import socket

import httpx
from dotenv import dotenv_values

from scripts import rag_evidence_audit as audit
from scripts import serve_frozen_bm25 as server
from scripts.timed_retrieval_runtime import detached

base, node = audit.base, audit.node
read, sha, digest, write, require = audit.read, audit.sha, audit.digest, audit.write, audit.require
# Purposeful mechanism examples, including weak matches. Not a fresh efficacy evaluation.
PILOT = ('cl_214_137777','trainphysics_11662','trainphysics_5578','trainphysics_11941',
         'trainphysics_5430','trainphysics_7865')
ARMS = ('empty','rag')


def turns(prompt, submission, first, case):
    def user(data):
        return dict(role='user',content=json.dumps(data,ensure_ascii=False,sort_keys=True).replace('<|','\\u003c|'))
    return [dict(role='system',content=prompt),user(dict(cases=[] if case is None else [dict(id='C1',review=case)])),
            user(dict(current_submission=submission,first_review=first))]


def prepare(results, demo=False):
    old, rows, pub = audit.archive(results)
    out = old.parents[1]/audit.AREA/('demo' if demo else 'pilot')
    prompt = (audit.DESIGN/'supplement.txt').read_text()
    jobs = {}
    for sid in PILOT:
        req = read(old/'checks/expert'/sid/'request.json')['request']
        _, history, target = req['messages']
        case = json.loads(history['content'])['historical_library_case']['historical_review']
        submission = json.loads(target['content'])['current_submission']
        for arm in ARMS:
            messages = turns(prompt,submission,pub[sid]['pure']['diagnostics'],case if arm=='rag' else None)
            name = sid+'-'+arm
            body = dict(req,messages=messages)
            if demo:
                body = audit.response_body(prompt,{})
                body['input'] = messages[1:]
            write(out/'requests'/f'{name}.json',body)
            jobs[name] = body
    write(out/'freeze.json',dict(sources=read(audit.DESIGN/'original.json'),sample=list(PILOT),
        requests={k:digest(v) for k,v in jobs.items()},prompt=digest(prompt),
        primary='mechanism only',matched_control='empty',mode=out.name))
    return out, jobs, old, rows, pub


def source_texts(review):
    yield review['summary']
    for error in review['key_errors']:
        yield error['message']
        yield error['correction']


def inspect_record(data, turns):
    """Keep missing or ungrounded traces distinct from intentional skips. Never reward self-report."""
    case = json.loads(turns[-2]['content'])['cases']
    lines = dict(json.loads(turns[-1]['content'])['current_submission']['answer_lines'])
    flags = []
    if not isinstance(data,dict):
        raise ValueError('No check object')
    use = data.get('use')
    if case:
        q = data.get('source_quote')
        if data.get('case_id')!='C1' or use not in ('applied','skipped'):
            flags.append('case_status')
        if not (isinstance(q,str) and len(q.strip())>=8 and any(q in s for s in source_texts(case[0]['review']))):
            flags.append('source_quote')
    elif use!='absent' or data.get('case_id') is not None or data.get('source_quote') is not None:
        flags.append('invented_case')
    for field in ('transfer','test'):
        if not isinstance(data.get(field),str) or not data[field].strip():
            flags.append(field)
    target = data.get('target')
    if not isinstance(target,dict):
        target = {}
    line,q = target.get('line'),target.get('quote')
    exact = isinstance(q,str) and len(q.strip())>=5
    found = [i for i,s in lines.items() if exact and q in s]
    if type(line) is not int or line not in found:
        flags.append('line_mismatch' if found else 'target_quote')
    verdict, additions = data.get('verdict'), data.get('diagnoses')
    if verdict not in ('new_error','already_reported','no_error','uncertain'):
        flags.append('verdict')
    if not isinstance(additions,list) or len(additions)>1 or any(
            not isinstance(m,str) or not m.strip() for m in additions):
        raise ValueError('Invalid diagnosis list')
    if bool(additions)!=(verdict=='new_error'):
        flags.append('verdict_conflict')
    if additions and (not isinstance(q,str) or not q.strip()):
        raise ValueError('Missing diagnostic evidence')
    return dict(record=data, flags=flags, matched_lines=found,
                diagnostics=[dict(message=m,evidence=dict(quote=q)) for m in additions])


def run_demo(batch):
    # Interface check only. This different model must never enter the 120B comparison.
    out, jobs, *_ = batch
    settings = dotenv_values(base.cohort.PROJECT/'.env',interpolate=False)
    require(out.name=='demo' and settings['OPENAI_BASE_URL'].rstrip('/')==audit.author.URL, 'Wrong demo')
    def one(name):
        value = audit.api_request(out,name,jobs[name],settings)
        trace = inspect_record(value,jobs[name]['input'])
        write(out/'records'/f'{name}.json',trace)
        print(name,trace['record'].get('use'),trace['flags'],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,sorted(jobs)))
    write(out/'complete.json',{n:sha(out/'records'/f'{n}.json') for n in jobs})


def measure(batch, endpoint, tokenizer=None, client=None):
    out, jobs, old, rows, pub = batch
    require(out.name=='pilot','Wrong model')
    plan = read(base.DESIGN/'protocol.json')
    cfg = {k:plan[k] for k in ('model','limits','fixed_harmony_date')}
    cfg.update(api_base=endpoint,online_reference_visible=False,freeze=read(out/'freeze.json'))
    plan = dict(configuration=cfg,configuration_sha256=digest(cfg))
    traces, extra = {}, {}
    for sid in PILOT:
        for arm in ARMS:
            name = sid+'-'+arm
            body = jobs[name]
            where = out/'checks'/name
            require(client is not None or (where/'result.json').is_file(),'Incomplete replay')
            result = base.transport.request_once(out,where,body['messages'],body['max_tokens'],
                lambda value:inspect_record(value,body['messages']),plan,tokenizer,client,
                available=cfg['limits']['request_timeout_seconds'])
            require(read(where/'request.json')['request']==body,'Supplement request mismatch')
            value = result['value']
            traces[name] = value if value else dict(flags=['invalid_output'],reason=result['reason'])
            extra[sid,arm] = dict(diagnostics=value['diagnostics'] if value else [], failed=not value,
                                  status=result['status'],sha256=sha(where/'result.json'))
            write(out/'records'/f'{name}.json',traces[name])
            print(name,traces[name]['flags'],flush=True)
    score_extra(batch,extra,endpoint,tokenizer,client)


def score_extra(batch,extra,endpoint,tokenizer,client):
    out, _, old, rows, pub = batch
    # Pass only the new diagnosis and target quote to the original blind judge.
    write(out/'published.json',[dict(id=sid,arm=a,**v) for (sid,a),v in extra.items()])
    coverage = dict(evaluated_questions=len(PILOT),evaluated_active_roots=sum(len(rows[s]['gt']) for s in PILOT))
    source = dict(arms=list(ARMS),checks=sha(out/'published.json'))
    data = ([rows[s] for s in PILOT],extra,coverage,source)
    first = base.judge.evaluate(out/'scoring',data,out/'blind_judge',endpoint=endpoint,tokenizer=tokenizer,client=client)
    new = read(out/'scoring/decisions.json')
    prior = read(old/'scoring/decisions.json')
    known = {b['id']:b['keys'] for b in read(old/'scoring/publication.json')['bindings'] if b['arm']=='pure'}
    merged = {a:[] for a in ('pure',*ARMS)}
    for sid in PILOT:
        for arm in merged:
            item = dict(pub[sid]['pure'])
            votes = [prior[k] for k in known[sid]]
            if arm!='pure':
                ds = extra[sid,arm]['diagnostics']
                item['diagnostics'] = item['diagnostics']+ds
                votes.extend(new[digest([sid,base.judge.lines.messages(rows[sid],d)])] for d in ds)
            merged[arm].append(base.judge.reuse.location.score_row(rows[sid],item,
                [v['effective_decision'] for v in votes],[v['span'] for v in votes]))
    write(out/'merged.json',merged)
    write(out/'readout.json',dict(scope='mechanism_only',supplement_judge=base.assess(first),
          provisional={a:base.judge.judge.match.summarize(v) for a,v in merged.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','confirm'])
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--demo',action='store_true')
    p.add_argument('--methods',action='store_true')
    args = p.parse_args()
    if args.methods:
        require(not args.demo,'Methods study is 120B only')
        from scripts import rag_methods
        build, evaluate = rag_methods.prepare, rag_methods.measure
    else:
        build, evaluate = lambda root:prepare(root,args.demo), measure
    on13 = socket.gethostname().split('.')[0]=='node13'
    check = node.check_host if on13 else server.node
    if args.action=='prepare':
        root = base.cohort.PROJECT/'results/qwen30b_step_verifier'
        print(build(root)[0])
        return
    check()
    root = node.RUNS/'skill_transfer_inputs' if on13 else server.host.HOT/'results/qwen30b_step_verifier'
    batch = build(root)
    out = batch[0]
    signature = sha(out/'freeze.json')

    def run(folder):
        if args.demo:
            return run_demo(batch)
        if (out/'readout.json').exists():
            return evaluate(batch,'http://127.0.0.1:'+('18253' if on13 else '18083')+'/v1')
        from transformers import AutoTokenizer
        snapshot = server.host.resources()
        if not on13:
            snapshot['gpus'] = [g for g in snapshot['gpus'] if int(g[0]) in (4,5,6,7)]
        card = server.host.idle_card(snapshot)
        require(card is not None,'No idle GPU')
        params = (folder,int(card[0]),out/'STOP',signature)
        if on13:
            model, script, protocol, proof = node.launcher()
            service = server.serve_verified_card(*params,model=protocol['model'],date=protocol['fixed_harmony_date'],
                    script=script,project=base.cohort.PROJECT,locks=node.RUNS,
                    cache=node.HOT/'physicsverifier_cache/oss120b_corrected',extra_env={},proof=proof)
        else:
            model = server.host.HOT/'models/gpt-oss-120b'
            service = server.service(*params)
        tokenizer = AutoTokenizer.from_pretrained(model,local_files_only=True)
        with service as url, httpx.Client(trust_env=False) as client:
            evaluate(batch,url,tokenizer,client)
        evaluate(batch,url)
        write(folder/'replay.json',dict(result=sha(out/'readout.json'),freeze=signature))
    detached(out,args.attempt,signature,run,args.action=='confirm',check_host=check)


if __name__=='__main__':
    main()

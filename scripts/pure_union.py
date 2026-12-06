"""Frozen no-material omission audit, with per-paper root unions and replay."""
import argparse
import json
import socket
import hashlib
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

from scripts import skill_append as a
from scripts import score_fixed_step_direct as old

runner, base, read, write, sha, digest, require = a.trial, a.base, a.read, a.write, a.sha, a.digest, a.require
NAME = 'pure_union_20261206'
DESIGN = a.DESIGN.parent / 'pure_union'
RAG = ['codex_case_crosscheck/scoring','expert_case_controls/transfer/scoring',
       'expert_rag_development','expert_rag_paired','expert_rag_small_library/verified_delivery',
       'rag_methods_20261206/scoring','single_pass_expert_rag/scoring'] + [
       'single_pass_expert_rag/'+key+'/scoring' for key in ('audit_only','complete_cohort','target_bound')]
BATCH = 16


def worker(item):
    return _job(item)


def dispatch(job, items, online):
    # SIGALRM in the transport requires the main thread of each process.
    if not online or not items:
        return list(map(job,items))
    global _job
    _job = job
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    with multiprocessing.get_context('fork').Pool(min(BATCH,len(items))) as pool:
        return pool.map(worker,items,chunksize=1)


def hits(rows):
    return {m['root_id'] for r in rows for m in r['matches']}


def archives(root):
    for name in old.EARLY + old.SINGLE + old.APPEND:
        data = read(root/name/'scoring/details.json')
        arm = 'expert' if 'expert' in data else 'skill'
        # Count only actual supplement diagnoses, never inherited first reviews.
        yield 'skill', name, arm, data[arm]
    for name in RAG:
        for arm, rows in read(root/name/'details.json').items():
            if arm.startswith('expert') or arm == 'rag':
                yield 'rag', name, arm, rows


def prepare(root, originals):
    out = root/NAME
    rows = base.cohort.benchmark(root.parent/'aligned_old99/evaluation')[0]
    extra = root/'fixed_direct_20261206'
    require(old.summarize(root,extra)==read(DESIGN.parent/'fixed_step_direct.json'), 'Historical drift')
    rows = rows + [x['row'] for x in read(root/old.STUDY/'fresh-operations/bundle.json')['papers']]
    by_id = {r['id']:r for r in rows}
    ids, inventory = set(), []
    for kind, name, arm, details in archives(root):
        require(all(r['gt']==len(by_id[r['id']]['gt']) for r in details), 'Changed roots '+name)
        ids.update(r['id'] for r in details)
        inventory.append(dict(kind=kind,name=name,arm=arm,hash=digest(details)))
    first = {}
    for b in read(root/'step_judge_lines/pure/publication.json')['bindings']:
        sid = b['id']
        path = originals / hashlib.sha256(sid.encode()).hexdigest()[:16] / 'result.json'
        require(sha(path)==b['result_sha256'] and read(path)['id']==sid, 'Original drift '+sid)
        result = read(path)
        first[sid] = result['diagnostics'] if result['status']=='completed' else []
    require(sha(extra/'published_checks.json')==read(extra/'scoring/publication.json')['source']['checks_sha256'],
            'Changed direct checks')
    first.update({x['id']:x['diagnostics'] for x in read(extra/'published_checks.json')})
    scores = read(root/'step_judge_lines/pure/details.json')['pure'] + read(extra/'scoring/details.json')['pure']
    rows = [r for r in rows if r['id'] in ids]
    scores = [r for r in scores if r['id'] in ids]
    require(len(scores)==len(rows)==len(ids) and all(len(first[r['id']])==r['published'] for r in scores),
            'Incomplete originals')
    cfg = read(base.DESIGN/'protocol.json')
    write(out/'data.json',dict(rows=rows,first={k:first[k] for k in sorted(ids)},scores=scores,
           settings={k:cfg[k] for k in ('model','limits','fixed_harmony_date','max_tokens')}))
    freeze = dict(input=sha(out/'data.json'),runner=sha(Path(__file__)),prompt=sha(DESIGN/'review.txt'),
                  inventory=inventory,judge=digest(base.judge.contract()),batch=BATCH,
                  min_reviews=6,max_reviews=10,max_last_two=1,papers=len(ids),roots=sum(r['gt'] for r in scores))
    write(DESIGN/'freeze.json',freeze)
    print(len(ids),freeze['roots'],len(hits(scores)),len(inventory))


def audit(out, endpoint, tokenizer=None, client=None):
    freeze = read(out/'freeze.json')
    data = read(out/'data.json')
    rows, prior = data['rows'], data['first']
    config = dict(data['settings'],api_base=endpoint,online_reference_visible=False,freeze=freeze)
    plan = dict(configuration=config,configuration_sha256=digest(config))
    prompt = (DESIGN/'review.txt').read_text()
    rounds = [sorted(hits(data['scores']))]
    found = set(rounds[0])
    counts = []
    for n in range(1,freeze['max_reviews']+1):
        folder = out/f'round{n:02}'
        def check(row):
            sid = row['id']
            public = {k:row[k] for k in ('question','context','prediction')}
            body = a.request(dict(row=public,first=dict(diagnostics=prior[sid])),'empty',config,
                             prompt.replace('ROUND_NUMBER',str(n)))
            target = folder/'checks'/sid
            require(not (out/'STOP').exists() and (client is not None or (target/'result.json').exists()),'Stopped or incomplete')
            result = base.transport.request_once(out,target,body['messages'],body['max_tokens'],a.validator(body),
                     plan,tokenizer,client,available=config['limits']['request_timeout_seconds'])
            require(read(target/'request.json')['request']==body,'Delivery mismatch')
            return dict(id=sid,arm='empty',diagnostics=result['value'] or [],failed=result['status']!='complete',
                        status=result['status'],sha256=sha(target/'result.json'))
        records = dispatch(check,rows,client is not None)
        write(folder/'published.json',records)
        items = {(x['id'],'empty'):x for x in records}
        packet = (rows,items,dict(papers=len(rows),roots=freeze['roots']),
                  dict(arms=['empty'],published=sha(folder/'published.json')))
        shared = out/'blind_judge'
        cfg,_,jobs = base.judge.bind(folder/'scoring',packet,shared)
        def judge(key):
            require(not (out/'STOP').exists(),'Stopped')
            return base.judge.request(shared,key,*jobs[key],cfg,endpoint,client,tokenizer)
        if client is not None:
            dispatch(judge,jobs,True)
        report = base.judge.evaluate(folder/'scoring',packet,shared,endpoint=endpoint,client=client,tokenizer=tokenizer)
        for x in records:
            history = prior[x['id']]
            for d in x['diagnostics']:
                if d not in history:
                    history.append(d)
        current = hits(read(folder/'scoring/details.json')['empty'])
        rounds.append(sorted(current-found))
        found.update(current)
        counts.append(dict(checked=len(records),failed=sum(x['failed'] for x in records),judge=report['unique'],
                           cumulative=len(found),new=len(rounds[-1])))
        print(n,counts[-1],flush=True)
        if n>=freeze['min_reviews'] and sum(map(len,rounds[-2:]))<=freeze['max_last_two']:
            break
    output = dict(increments=rounds,counts=counts,union=sorted(found),freeze=sha(out/'freeze.json'))
    write(out/'readout.json',output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','confirm','replay'])
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--originals',type=Path)
    args = p.parse_args()
    if args.action=='prepare':
        return prepare(Path('results/qwen30b_step_verifier/english_blind_verifier'),args.originals)
    on13 = socket.gethostname().split('.')[0]=='node13'
    check = runner.node.check_host if on13 else runner.server.node
    check()
    root = runner.node.RUNS/'skill_transfer_inputs' if on13 else runner.server.host.HOT/'results/qwen30b_step_verifier'
    out = root/'english_blind_verifier'/NAME
    f = read(DESIGN/'freeze.json')
    require(sha(out/'data.json')==f['input'] and sha(Path(__file__))==f['runner']
            and sha(DESIGN/'review.txt')==f['prompt'] and digest(base.judge.contract())==f['judge'],'Freeze drift')
    write(out/'freeze.json',f)
    original = runner.server.serve_verified_card
    def batched(*args,**kwargs):
        script = kwargs['script']
        require(script.count('--max-num-seqs 1 ')==1,'Unexpected service limits')
        kwargs['script'] = script.replace('--max-num-seqs 1 ',f'--max-num-seqs {BATCH} ')
        return original(*args,**kwargs)
    with patch.object(runner.server,'serve_verified_card',batched):
        runner.serve_batch(args,out,lambda *a:audit(out,*a),on13,check)


if __name__=='__main__':
    main()

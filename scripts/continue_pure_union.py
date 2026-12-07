"""Continue the verified ten-round search through the user-requested twentieth round."""
import argparse
import socket
import time
from pathlib import Path
from unittest.mock import patch

from scripts import pure_union as prev
from scripts.pure_union import a, base, runner, read, write, digest, require, sha, hits

PRIOR = 'pure_plateau_20261207'
NAME = 'pure_twenty_20261207'
D = prev.DESIGN
HOST = runner.server.host


def append(history, records):
    for rec in records:
        ds = history[rec['id']]
        for item in rec['diagnostics']:
            # Restore the initial in-memory order used to serialize all previous additions.
            d = dict(message=item['message'], evidence=item['evidence'])
            require(d==item,'Unexpected diagnosis schema')
            if d not in ds:
                ds.append(d)


def seed(old):
    comp = read(D/'comparison.json')
    cfg = read(D/'freeze.json')
    data = read(old/'data.json')
    report = read(D/'readout.json')
    require(sha(old/'data.json')==comp['data']==cfg['input'] and
            sha(D/'readout.json')==comp['raw']==read(D/'offline_replay.json')['result'] and
            sha(D/'review.txt')==cfg['prompt'] and digest(base.judge.contract())==cfg['judge'] and
            sha(Path(prev.__file__))==cfg['runner'], 'Original protocol drift')
    found = hits(data['scores'])
    require(len(comp['sources'])==10 and len(data['rows'])==len(data['first'])==85,'Changed sample')
    for n in range(1,11):
        p = old/f'round{n:02}'
        for k,h in comp['sources'][p.name].items():
            require(sha(p/k)==h,'Prior release drift')
        append(data['first'],read(p/'published.json'))
        found |= hits(read(p/'scoring/details.json')['empty'])
    require(found==set(report['union']) and len(found)==133,'Different initial union')
    previous = read(D/'plateau.json')
    require(sha(D/'plateau.json')==read(D/'plateau_replay.json')['result'],'Prior replay drift')
    for n in range(11,17):
        p = old.parent/PRIOR/f'round{n}'
        for k,h in previous['sources'][p.name].items():
            require(sha(p/k)==h,'Prior release drift')
        append(data['first'],read(p/'published.json'))
        found |= hits(read(p/'scoring/details.json')['empty'])
    require(found==set(previous['union']) and len(found)==142,'Incorrect continuation')
    report['increments'].extend(previous['increments'])
    report['union']=previous['union']
    return data,report


def register(old):
    data,_ = seed(old)
    return dict(seed=sha(D/'comparison.json'),history=digest(data['first']),
                original=sha(D/'freeze.json'),runner=sha(Path(__file__)),batch=prev.BATCH,
                prompt=sha(D/'review.txt'),judge=digest(base.judge.contract()),
                start=17,end=20,previous=sha(D/'plateau.json'),papers=85,roots=188)


def audit(out,endpoint,tokenizer=None,client=None):
    data,report = seed(out.parent/prev.NAME)
    rows,history = data['rows'],data['first']
    f = read(out/'freeze.json')
    cfg = dict(data['settings'],api_base=endpoint,online_reference_visible=False,freeze=f)
    plan = dict(configuration=cfg,configuration_sha256=digest(cfg))
    prompt = (D/'review.txt').read_text()
    ids = {g['error_id'] for r in rows for g in r['gt']}
    union = set(report['union'])
    require(len(ids)==f['roots'] and union<=ids,'Root drift')
    increments = report['increments']
    counts, sources = [], {}
    shared = out/'blind_judge'
    while len(increments)<=f['end']:
        n = len(increments)
        folder = out/f'round{n:02}'
        def check(row):
            sid = row['id']
            visible = {k:row[k] for k in ('question','context','prediction')}
            body = a.request(dict(row=visible,first=dict(diagnostics=history[sid])),'empty',cfg,
                             prompt.replace('ROUND_NUMBER',str(n)))
            target = folder/'checks'/sid
            require(not (out/'STOP').exists() and (client is not None or (target/'result.json').exists()),
                    'Stop requested or missing response')
            res = base.transport.request_once(out,target,body['messages'],body['max_tokens'],a.validator(body),
                     plan,tokenizer,client,available=cfg['limits']['request_timeout_seconds'])
            require(read(target/'request.json')['request']==body,'Delivery drift')
            return dict(id=sid,arm='empty',diagnostics=res['value'] or [],failed=res['status']!='complete',
                        status=res['status'],sha256=sha(target/'result.json'))
        records = prev.dispatch(check,rows,client is not None)
        write(folder/'published.json',records)
        items = {(x['id'],'empty'):x for x in records}
        require(len(items)==f['papers'],'Incomplete round')
        packet = (rows,items,dict(papers=len(rows),roots=f['roots']),
                  dict(arms=['empty'],published=sha(folder/'published.json')))
        contract,_,jobs = base.judge.bind(folder/'scoring',packet,shared)
        def judge(key):
            require(not (out/'STOP').exists(),'Stop requested')
            return base.judge.request(shared,key,*jobs[key],contract,endpoint,client,tokenizer)
        if client is not None:
            prev.dispatch(judge,jobs,True)
        scores = base.judge.evaluate(folder/'scoring',packet,shared,endpoint=endpoint,client=client,tokenizer=tokenizer)
        append(history,records)
        current = hits(read(folder/'scoring/details.json')['empty'])
        require(current<=ids,'Unknown root')
        increments.append(sorted(current-union))
        union.update(current)
        counts.append(dict(round=n,checked=len(records),failed=sum(x['failed'] for x in records),judge=scores['unique'],
                           cumulative=len(union),new=len(increments[-1])))
        sources[folder.name] = {k:sha(folder/k) for k in ('published.json','scoring/details.json','scoring/decisions.json')}
        print(n,len(union),len(increments[-1]),scores['unique'],flush=True)
    require(sha(D/'historical_roots.json')==read(D/'comparison.json')['history'],'Old control drift')
    prior = read(D/'historical_roots.json')['prior_no_material']
    result = dict(increments=increments[f['start']:],counts=counts,union=sorted(union),extended=len(union.union(prior)),
                  sources=sources,freeze=sha(out/'freeze.json'))
    write(out/'readout.json',result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','confirm','replay'])
    p.add_argument('--attempt',type=int,default=1)
    args = p.parse_args()
    if args.action=='prepare':
        root = Path('results/qwen30b_step_verifier/english_blind_verifier')
        write(D/'twenty.json',register(root/prev.NAME))
        return
    on13 = socket.gethostname().split('.')[0]=='node13'
    check = runner.node.check_host if on13 else runner.server.node
    check()
    root = runner.node.RUNS/'skill_transfer_inputs' if on13 else HOST.HOT/'results/qwen30b_step_verifier'
    out = root/'english_blind_verifier'/NAME
    f = read(D/'twenty.json')
    require(f==register(out.parent/prev.NAME),'Continuation drift')
    write(out/'freeze.json',f)
    original = runner.server.serve_verified_card
    def batched(*args,**kwargs):
        script = kwargs['script']
        require(script.count('--max-num-seqs 1 ')==1,'Unexpected service limits')
        kwargs['script'] = script.replace('--max-num-seqs 1 ',f'--max-num-seqs {prev.BATCH} ')
        return original(*args,**kwargs)
    def detached(directory,attempt,signature,action,confirm,**kwargs):
        def ready(folder):
            while not (out/'readout.json').exists():
                require(not (out/'STOP').exists(),'Stop requested')
                snapshot = HOST.resources()
                if not on13:
                    snapshot['gpus'] = [g for g in snapshot['gpus'] if int(g[0]) in (4,5,6,7)]
                if HOST.idle_card(snapshot) and not HOST.sockets(['-Hltn']):
                    break
                print('waiting for idle GPU or port',time.time(),flush=True)
                time.sleep(45)
            action(folder)
        return original_detached(directory,attempt,signature,ready,confirm,**kwargs)
    original_detached = runner.detached
    with patch.object(runner.server,'serve_verified_card',batched), patch.object(runner,'detached',detached):
        runner.serve_batch(args,out,lambda *a:audit(out,*a),on13,check)


if __name__=='__main__':
    main()

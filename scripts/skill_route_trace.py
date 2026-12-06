"""Trace public physical tests on the fixed 33-paper panel, never pass traces to the judge."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch
from scripts import skill_append as a

read, write, sha, digest, require = a.read, a.write, a.sha, a.digest, a.require
runner, base = a.trial, a.base
NAME = 'route_trace_20261206'
ROUTES = ('compact', 'witness')
ARMS = ('empty', 'skill')
BATCH = 16
TRACE = """
For each reported error also include the following factual audit fields in that same record:
"source": "skill" if the supplied historical test actually supplies a check used in this report, else "independent";
"card": its 1-based index or 0 for independent;
"operation": one short exact substring of that test or "" for independent;
"comparison": one compact checkable relation with the student's value and the independently required result.
Use these fields on every test record as well, even if clear or unknown. A shared topic alone does not count as using a card. Never invent a source. There are no retrieved examples. Keep the message standalone, without attribution. Do not provide private reasoning.
"""


def worker(item):
    return _task(item)


def dispatch(fn, items, online):
    if not online or not items:
        return list(map(fn, items))
    global _task
    _task = fn
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    with multiprocessing.get_context('fork').Pool(min(BATCH,len(items))) as pool:
        return pool.map(worker,items,chunksize=1)


def prepare(root):
    papers = read(root/a.study.AREA/'append-parallel/bundle.json')
    original = read(root/'pure_union_20261206/data.json')
    fixed = read(a.DESIGN.parent/'fixed_step_direct.json')
    require(sha(root/'pure_union_20261206/data.json')==read(a.DESIGN.parent/'pure_union/freeze.json')['input'],
            'Unexpected direct input')
    votes = {}
    for source in [root/'step_judge_lines/pure', root/'fixed_direct_20261206/scoring']:
        votes.update(read(source/'decisions.json'))
    for p in papers:
        row = p['row']
        sid = row['id']
        score = fixed['direct_rows'][sid]
        ds = original['first'][sid]
        p['first'] = dict(diagnostics=ds, failed=score['failed'],status='failed' if score['failed'] else 'completed')
        p['votes'] = [votes[digest([sid,base.judge.lines.messages(row,d)])] for d in ds]
        measured = a.score(row,p['first'],p['votes'])
        require(all(measured[k]==v for k,v in score.items()),'Direct score drift')
    require(len({p['row']['id'] for p in papers})==len(papers)==33,'Panel drift')
    data = dict(papers=[a.compact(p) for p in papers],settings=original['settings'],
                prompts={k:(a.DESIGN/f'{v}.txt').read_text().strip() for k,v in
                         [('compact','check'),('witness','witness'),('merge','parallel')]})
    out = root/NAME
    write(out/'data.json', data)
    write(out/'freeze.json',dict(data=sha(out/'data.json'),runner=sha(Path(__file__)),batch=BATCH,
          judge=digest(base.judge.contract()),order=['witness','compact'],trace=TRACE))


def audit(out,endpoint,tokenizer=None,client=None):
    cfg = read(out/'freeze.json')
    data = read(out/'data.json')
    papers, prompts = data['papers'],data['prompts']
    config = dict(data['settings'],api_base=endpoint,online_reference_visible=False,freeze=cfg)
    plan = dict(configuration=config,configuration_sha256=digest(config))
    def call(folder,body,validator):
        require(not (out/'STOP').exists() and (client or (folder/'result.json').exists()),'Stopped or incomplete')
        r=base.transport.request_once(out,folder,body['messages'],body['max_tokens'],validator,
              plan,tokenizer,client,available=config['limits']['request_timeout_seconds'])
        require(read(folder/'request.json')['request']==body,'Wrong delivery')
        return r
    def check(job):
        i,arm,route=job
        p=papers[i]
        sid=p['row']['id']
        body=a.request(p,arm,config,prompts[route]+TRACE)
        msg=body['messages'][1]
        payload=json.loads(msg['content'])
        if route=='witness':
            payload['test_slots']=len(p['cards'])+1
            msg['content']=json.dumps(payload,ensure_ascii=False).replace('<|','\\u003c|')
        folder=out/route/arm/sid
        r=call(folder,body,a.witness_validator(body) if route=='witness' else a.validator(body))
        ds=r['value'] or []
        try:
            content=json.loads(read(folder/'response.json')['content'])
            records=content['tests' if route=='witness' else 'additions']
        except (ValueError,KeyError,TypeError):
            records=[]
        traces=[]
        for x in records if isinstance(records,list) else []:
            if not isinstance(x,dict):
                continue
            k=x.get('card')
            op=x.get('operation')
            linked=(x.get('source')=='skill' and type(k)==int and 1<=k<=len(payload['historical_skills'])
                    and isinstance(op,str) and len(op.strip())>=6 and op in payload['historical_skills'][k-1]['test'])
            traces.append(dict(x,verified_quote=linked))
        return dict(id=sid,arm=arm,route=route,diagnostics=ds,trace=traces,status=r['status'],
                    failed=r['status']!='complete',sha256=sha(folder/'result.json'))
    jobs=[(i,arm,q) for i in range(len(papers)) for q in ROUTES for arm in ARMS]
    records=dispatch(check,jobs,client is not None)
    write(out/'proposals.json',records)
    outputs={(x['id'],x['route']+'_'+x['arm']):x for x in records}
    def merge(job):
        i,arm=job
        p=papers[i]
        sid=p['row']['id']
        candidates=sum([outputs[sid,q+'_'+arm]['diagnostics'] for q in cfg['order']],[])
        if not candidates:
            return []
        body=a.request(p,'empty',config,prompts['merge'])
        msg=body['messages'][1]
        payload=json.loads(msg['content'])
        del payload['historical_skills']
        # Saved JSON sorts keys. Restore the original wire order on replay.
        payload['candidates']=[dict(message=d['message'],evidence=d['evidence']) for d in candidates]
        msg['content']=json.dumps(payload,ensure_ascii=False).replace('<|','\\u003c|')
        r=call(out/'merge'/arm/sid,body,a.screen_validator(candidates))
        return r['value'] if r['status']=='complete' else candidates
    keys=[(i,arm) for i in range(len(papers)) for arm in ARMS]
    merged=dispatch(merge,keys,client is not None)
    write(out/'merged.json',merged)
    rows=[p['row'] for p in papers]
    arms=[q+'_'+arm for q in ROUTES for arm in ARMS]
    packet=(rows,outputs,dict(evaluated_questions=len(rows),evaluated_active_roots=109),
            dict(arms=arms,published=sha(out/'proposals.json')))
    shared=out/'blind_judge'
    contract,_,tasks=base.judge.bind(out/'scoring',packet,shared)
    def judge(k):
        require(not (out/'STOP').exists(),'Stopped')
        return base.judge.request(shared,k,*tasks[k],contract,endpoint,client,tokenizer)
    if client is not None:
        dispatch(judge,list(tasks),True)
    report=base.judge.evaluate(out/'scoring',packet,shared,endpoint=endpoint,client=client,tokenizer=tokenizer)
    decisions=read(out/'scoring/decisions.json')
    for (i,arm),ds in zip(keys,merged):
        outputs[rows[i]['id'],'dual_'+arm]=dict(diagnostics=ds)
    details={}
    votes={}
    for arm in ['pure',*arms,'dual_empty','dual_skill']:
        details[arm],votes[arm]=[],[]
        for p in papers:
            row=p['row']
            ds=[] if arm=='pure' else outputs[row['id'],arm]['diagnostics']
            vs=p['votes']+[decisions[digest([row['id'],base.judge.lines.messages(row,d)])] for d in ds]
            item=dict(p['first'],diagnostics=p['first']['diagnostics']+ds)
            details[arm].append(a.score(row,item,vs))
            votes[arm].append(vs)
    write(out/'details.json',details)
    result=dict(arms=base.assess(report),scores={k:base.judge.judge.match.summarize(v) for k,v in details.items()},
                first_pass={k:base.judge.counts([v for row in group for v in row])
                            for k,group in votes.items()},unique=report['unique'])
    write(out/'readout.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','confirm','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    if args.action=='prepare':
        return prepare(Path('results/qwen30b_step_verifier/english_blind_verifier'))
    server=runner.server
    server.node()
    out=server.host.HOT/'results/qwen30b_step_verifier/english_blind_verifier'/NAME
    cfg=read(out/'freeze.json')
    require(cfg['data']==sha(out/'data.json') and cfg['judge']==digest(base.judge.contract()),'Changed freeze')
    if args.action=='replay':
        # The archived launch predates the count and serialization fixes. Replay
        # only saved calls, with both inputs and all published artifacts pinned.
        receipt=read(out/'offline_replay.json')
        def verify(folder):
            require(receipt['freeze']==sha(out/'freeze.json') and
                    receipt['result']==sha(out/'readout.json'),'Changed release')
            require(audit(out,'http://127.0.0.1:18253/v1')==read(out/'readout.json') and
                    all(sha(out/k)==s for k,s in receipt['before'].items()),'Replay mismatch')
            write(folder/'replay.json',dict(result=receipt['result'],runner=sha(Path(__file__))))
        return runner.detached(out,args.attempt,sha(out/'freeze.json'),verify,False,check_host=server.node)
    if args.action=='run':
        require(cfg['runner']==sha(Path(__file__)),'Changed inference code')
    original=server.serve_verified_card
    def batched(*args,**kw):
        script=kw['script']
        require(script.count('--max-num-seqs 1 ')==1 and script.count('18083')==2,'Launcher drift')
        kw['script']=script.replace('--max-num-seqs 1 ',f'--max-num-seqs {BATCH} ').replace('18083','18253')
        return original(*args,**kw)
    with patch.object(server.host,'PORT',18253), patch.object(server,'serve_verified_card',batched):
        runner.serve_batch(args,out,lambda *v:audit(out,*v),False,server.node)


if __name__=='__main__':
    main()

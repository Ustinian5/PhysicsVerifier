"""Blind score the original same-paper expert reports, without a checker pass."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
from scripts.skill_route_trace import BATCH
from scripts.skill_route_trace import base, read, write, require, sha, digest, runner, dispatch

NAME = 'expert_direct_20261207'


def prepare(root):
    src = root/'expert_case_controls/same'
    bank = read(src/'banks.json')
    bench = {r['id']:r for r in base.cohort.benchmark(root.parent/'aligned_old99/evaluation')[0]}
    rows, reports = [], {}
    for sid, entry in bank.items():
        row = bench[sid]
        source = json.loads(read(src/'inputs'/f'{sid}.json')['input'][0]['content'])
        lines = source['prediction_lines']
        require(source['question']==row['question'] and source['sample_id']==sid and
                ''.join(x['text'] for x in lines)==row['prediction'] and
                all(x['line']==i for i,x in enumerate(lines,1)), 'Input mismatch')
        rows.append(row)
        ds = []
        for error in entry['expert']['review']['key_errors']:
            lo,hi = error['line_start'],error['line_end']
            require(1<=lo<=hi<=len(lines),'Invalid evidence')
            quote = ''.join(x['text'] for x in lines[lo-1:hi]).strip()
            ds.append(dict(message=error['message']+'\n'+error['correction'], evidence=dict(quote=quote)))
        reports[sid] = dict(diagnostics=ds,status='completed',failed=False,sha256=digest(ds))
    require((len(rows),sum(len(r['gt']) for r in rows),sum(len(r['diagnostics']) for r in reports.values()))==(8,15,26),'Scope drift')
    out=root/NAME
    write(out/'data.json',dict(rows=rows,reports=reports))
    write(out/'freeze.json',dict(bank=sha(src/'banks.json'),data=sha(out/'data.json'),
          judge=digest(base.judge.contract()),runner=sha(Path(__file__))))


def measure(out,endpoint,tokenizer=None,client=None):
    data=read(out/'data.json')
    packet=(data['rows'],{(k,'direct'):v for k,v in data['reports'].items()},
            dict(evaluated_questions=8,evaluated_active_roots=15),
            dict(arms=['direct'],published=sha(out/'data.json')))
    shared=out/'blind_judge'
    cfg,_,jobs=base.judge.bind(out/'scoring',packet,shared)
    def call(k):
        require(not (out/'STOP').exists(),'Stopped')
        return base.judge.request(shared,k,*jobs[k],cfg,endpoint,client,tokenizer)
    if client is not None:
        dispatch(call,list(jobs),True)
    result=base.judge.evaluate(out/'scoring',packet,shared,endpoint=endpoint,client=client,tokenizer=tokenizer)
    write(out/'readout.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','confirm','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(Path('results/qwen30b_step_verifier/english_blind_verifier'))
        raise SystemExit
    server=runner.server
    server.node()
    out=server.host.HOT/'results/qwen30b_step_verifier/english_blind_verifier'/NAME
    cfg=read(out/'freeze.json')
    require(cfg['runner']==sha(Path(__file__)) and cfg['data']==sha(out/'data.json')
            and cfg['judge']==digest(base.judge.contract()),'Changed freeze')
    original=server.serve_verified_card
    def batched(*args,**kw):
        script=kw['script']
        require(script.count('--max-num-seqs 1 ')==1 and script.count('18083')==2,'Launcher drift')
        kw['script']=script.replace('--max-num-seqs 1 ',f'--max-num-seqs {BATCH} ').replace('18083','18253')
        return original(*args,**kw)
    with patch.object(server.host,'PORT',18253), patch.object(server,'serve_verified_card',batched):
        runner.serve_batch(args,out,lambda *v:measure(out,*v),False,server.node)



"""Exploratory criterion test on the same Bench. No result from the paired study enters a prompt."""
import argparse
from functools import partial
import time

from rule_framework.verified_resume import atomic, sha, read, digest
from scripts import run_local_judge33 as base, judge33_entailment as entail

NAME='local_judge33_entailment_20261216'
model,require,write = base.model, base.require, base.write


def jobs(rows,panel,cards):
    for k in sorted(panel['jobs'],key=lambda k:digest([base.SEED,k])):
        spec=panel['jobs'][k]
        row=rows[spec['i']-1]
        c=cards[row['id']]
        msg=entail.messages(row,spec,c)
        yield k,row,msg,digest([row['id'],msg]),partial(entail.validate,row,spec,c)


def plan(data):
    rows,panel,cards=data
    cfg=base.backend.contract()
    require(digest(cfg)==model.direct.JUDGE, 'Changed historical runtime')
    cfg=dict(cfg,instruction=entail.PROMPT,protocol=entail.VERSION,
             evidence='one-based sentences and curated student excerpts',implementation=sha(entail.__file__))
    schedule=[[k,h] for k,_,_,h,_ in jobs(*data)]
    require(len(set(h for k,h in schedule))==297,'Unexpected panel size')
    return dict(version=entail.VERSION, source='eda9739f47da5b6dd35427e4a3618d36549e196951a9a136edd433fc883ac01c',
                model=cfg, rows=digest(rows), panel=digest(panel), cards=digest(cards),
                execution=sha(__file__),schedule=schedule,seed=base.SEED)


def verify(out):
    inputs=tuple(read(out/n) for n in ('labels.json','panel.json','cards.json'))
    p=plan(inputs)
    require(p==read(out/'freeze.json') and sha(out/'parent.json')==p['source']
            and base.plan(*inputs)==read(out/'parent.json'),'Changed data or protocol')
    return inputs


def measure(out,data,endpoint,tokenizer=None,client=None):
    cfg=read(out/'freeze.json')['model']
    transport=base.backend.judge.transport
    online=client is not None
    answers={}
    for i,(k,row,msg,h,validator) in enumerate(jobs(*data),1):
        require(not (out/'STOP').exists(), 'Stopped by operator')
        folder=out/'judgments'/h
        unsigned=folder/'transport.json'
        if not unsigned.exists() and online:
            write(unsigned,dict(api_base=endpoint))
        saved_url=read(unsigned)['api_base']
        require(saved_url in model.URLS and (not online or endpoint==saved_url or (folder/'result.json').exists()),
                'Unknown or mismatched local service')
        contract=dict(cfg,api_base=saved_url)
        if online and not (folder/'result.json').exists():
            b=dict(configuration=contract,configuration_sha256=digest(contract))
            transport.request_once(out,folder,msg,contract['max_tokens'],validator,b,tokenizer,client,
                                   available=contract['limits']['request_timeout_seconds'])
        receipt=model.receipt(folder,msg,validator,contract,contract['max_tokens'])
        answers[k]=receipt['value'] if receipt['status']=='complete' else base.fallback(receipt['reason'])
        if online:
            atomic(out/'progress.json',dict(completed=i,total=297,unix=time.time()))
            if i in (1,297) or i%10==0:
                print(i,'/ 297',flush=True)
    write(out/'answers.json',answers)
    report=dict(freeze=sha(out/'freeze.json'),answers=digest(answers))
    write(out/'readout.json',report)
    return report


def evaluate(out,data):
    from scripts import score_local_judge33 as calc
    rows,panel,_=data
    strong=read(out/'codex.json')
    vals=read(out/'values.json')
    summary=read(out/'parent_summary.json')
    current=read(out/'answers.json')
    require(sha(out/'parent_summary.json')=='f93042710dd33b5818408d6db597e00db15ddc1dfc5f671200c5bfd949663ed7'
            and summary['references']==digest(strong) and summary['local']==digest(vals)
            and summary['score_code']==sha(calc.__file__)
            and read(out/'readout.json')==dict(freeze=sha(out/'freeze.json'),answers=digest(current)),
            'Different references or ratings')
    ratings={j:{k:base.lines.validate(rows[panel['jobs'][k]['i']-1],d) for k,d in ds.items()}
             for j,ds in strong.items()}
    report={}
    for baseline in base.METHODS:
        grades,results=calc.analyze(rows,panel,dict(ratings,base=vals[baseline],detailed=current),read(out/'parent.json'))
        for result in results.values():
            for name in ('scores','comparisons','relative','release'):
                result[name]={k.replace('detailed','entailment').replace('base',baseline):v
                              for k,v in result[name].items()}
            del result['replace_supported']
        report[baseline]=results
    grade=grades['detailed']
    write(out/'comparison'/'details.json',grade)
    result=dict(version=entail.VERSION,exploratory=True,freeze=sha(out/'freeze.json'),
                grades=digest(grade),answers=digest(current),reference=digest(strong),
                totals=grade['totals'],failed_groups=grade['release']['groups_for_review'],
                compared_to=report)
    write(out/'comparison'/'summary.json',result)
    return result


def main():
    parse=argparse.ArgumentParser(description=__doc__)
    parse.add_argument('action',choices=['verify','run','confirm','replay','score','confirm-score'])
    parse.add_argument('--attempt',type=int,default=1)
    args=parse.parse_args()
    parent,on13,check=model.host()
    out=parent.parent/NAME
    data=verify(out)
    if args.action=='verify':
        if on13:
            model.runner.node.launcher()
        print(sha(out/'freeze.json'))
    elif args.action in ('score','confirm-score'):
        from scripts import score_local_judge33 as calc
        p=out/'comparison'
        p.mkdir(exist_ok=True)
        signature=digest([sha(out/n) for n in ('freeze.json','readout.json','values.json','codex.json',
                                               'parent_summary.json')]+[sha(calc.__file__)])
        model.runner.detached(p,args.attempt,signature,lambda f:evaluate(out,data),args.action=='confirm-score',
                              check_host=check)
    else:
        model.runner.serve_batch(args,out,lambda *a:measure(out,data,*a),on13,check)


if __name__=='__main__':
    main()

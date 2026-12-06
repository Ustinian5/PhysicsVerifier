"""One independent request per unreported claim, without using any referee outcome."""
import argparse
import json
import socket
from scripts import skill_focus as focus

c,D,read,write,sha,require=focus.c,focus.D,focus.read,focus.write,focus.sha,focus.require
NAME='causal-isolate'


def prepare(out,register=False):
    version=out.name.removeprefix('causal-')
    complete=version=='complete'
    require(version in ('isolate','quote','complete'),'Unknown audit')
    prompt='quote.txt' if complete else version+'.txt'
    prior=out.parent/focus.NAME
    require(sha(prior/'published.json')=='61edb98830b781e92328052b1e4bda904c509ec304e09a6f3206cbdb3571d096','First audit drift')
    baseline={x['id']:x['diagnostics'] for x in read(prior/'published.json') if x['arm']=='empty'}
    cfg=read(c.base.DESIGN/'protocol.json')
    jobs={}
    count=0
    for p,marks,items,cards in focus.selection(out):
        row=p['row']
        sid=row['id']
        existing={d['evidence']['quote'] for d in baseline[sid]}
        bank={c.digest(m):m for m in cards}
        assigned={n:bank[x['skill']] for x in items for n in (x['target'],x['control'])}
        steps=c.app.study.claim_passages(row['prediction'])
        for n in marks:
            if (steps[n-1].strip() in existing)!=complete:
                continue
            rule=assigned[n]
            for arm in c.ARMS[count%3:]+c.ARMS[:count%3]:
                methods=dict(empty=[],title=[dict(title=rule['title'])],skill=[rule])[arm]
                body=c.app.study.requests_for('claims',cfg,(D/prompt).read_text().strip(),row,methods)
                msg=body['messages'][1]
                data=json.loads(msg['content'])
                data['passage_to_test']=n
                require(set(data)=={'question','context','student_passages','historical_skills','passage_to_test'},'Hidden information')
                if version in ('quote','complete'):
                    data['claim_under_test']=steps[n-1].strip()
                msg['content']=json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
                c.base.checker.assert_no_control_tokens(body['messages'])
                jobs[sid+'_'+str(n),arm]=body
            count+=1
    require(count==(21 if complete else 39) and len(jobs)==3*count,'Missing proposals')
    stamp=dict(bundle=sha(out/'bundle.json'),cfg=c.digest(cfg),first=sha(prior/'published.json'),
               files={f:sha(D/f) for f in (prompt,version+'.md','focus.json','focus_pairs.json','judge.txt')},
               jobs=[[s,a,c.digest(v)] for (s,a),v in jobs.items()])
    if complete:
        stamp.update(others=sha(D/'quote.json'),sealed=sha(out.parent/'causal-quote'/'published.json'))
    if register:
        write(D/(version+'.json'),stamp)
    require(stamp==read(D/(version+'.json')),'Altered inputs')
    write(out/'freeze.json',stamp)
    return jobs


def validate(body):
    n=json.loads(body['messages'][1]['content'])['passage_to_test']
    parse=c.app.validator(body,1)
    def check(obj):
        if type(obj.get('wrong')) is not bool or not isinstance(obj.get('comparison'),str) or not obj['comparison'].strip():
            raise ValueError('Missing decision or comparison')
        return parse(dict(additions=[dict(passage=n,message=obj['comparison'])] if obj['wrong'] else []))
    return check


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['register','run','confirm','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    versions=parser.add_mutually_exclusive_group()
    versions.add_argument('--quote',action='store_true')
    versions.add_argument('--complete',action='store_true')
    args=parser.parse_args()
    on13=socket.gethostname().split('.')[0]=='node13'
    check=c.trial.node.check_host if on13 else c.trial.server.node
    if args.action=='register':
        root=c.base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check()
        root=c.trial.node.RUNS/'skill_transfer_inputs' if on13 else c.trial.server.host.HOT/'results/qwen30b_step_verifier'
    out=root/'english_blind_verifier'/c.app.study.AREA/('causal-complete' if args.complete else 'causal-quote' if args.quote else NAME)
    write(out/'bundle.json',read(out.parent/focus.NAME/'bundle.json'))
    jobs=prepare(out,args.action=='register')
    if args.action!='register':
        c.trial.serve_batch(args,out,lambda *params:c.run(out,jobs,*params,validator_factory=validate),on13,check)


if __name__=='__main__':
    main()

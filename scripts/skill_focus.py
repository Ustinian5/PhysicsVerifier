"""Measure rule execution given the same unlabeled mix of original statements."""
import argparse
import json
import socket
from collections import defaultdict
from scripts import skill_causality as c

D, read, write, sha, require = c.DESIGN,c.read,c.write,c.sha,c.require
NAME = 'causal-focus'


def selection(out):
    papers = read(out/'bundle.json')
    require(sha(out/'bundle.json')==read(D/'original.json')['bundle'],'Source drift')
    bank = read(c.app.study.DESIGN/'operation_inputs.json')
    pairs = read(D/'focus_pairs.json')
    fit = [(int(v[1]),v[2].strip(),sorted(bank)[int(v[3])])
           for line in (D/'fit.md').read_text().splitlines() if '| 直接 |' in line for v in [line.split('|')]]
    require(fit==[(x['i'],x['root'],x['skill']) for x in pairs],'Changed original direct set')
    grouped = defaultdict(list)
    for x in pairs:
        grouped[x['i']].append(x)
    for i,items in grouped.items():
        p = papers[i]
        row = p['row']
        steps = c.app.study.claim_passages(row['prediction'])
        available = {c.digest({k:v[k] for k in ('title','text')}) for v in p['cards']}
        methods = list(dict.fromkeys(z['skill'] for z in items))
        require(set(methods)<=available and all(c.digest(bank[h])==h for h in methods),'Unknown skill')
        marks = sorted(n for z in items for n in (z['target'],z['control']))
        require(len(set(marks))==len(marks) and all(1<=n<=len(steps) for n in marks),'Incorrect scope')
        roots = {x['root_id']:x for x in row['roots']}
        for x in items:
            quote = roots[x['root']]['quote']
            piece = steps[x['target']-1].strip()
            require(piece in quote or quote in piece or any(
                line.strip() in quote for line in piece.splitlines() if len(line.strip())>=10),'Target mismatch')
        yield p,marks,items,[bank[h] for h in methods]


def prepare(out,register=False):
    cfg = read(c.base.DESIGN/'protocol.json')
    jobs = {}
    for i,(p,marks,items,cards) in enumerate(selection(out)):
        row = p['row']
        for arm in c.ARMS[i%3:]+c.ARMS[:i%3]:
            methods = dict(empty=[],title=[dict(title=m['title']) for m in cards],skill=cards)[arm]
            body = c.app.study.requests_for('claims',cfg,(D/'focus.txt').read_text().strip(),row,methods)
            msg = body['messages'][1]
            data = json.loads(msg['content'])
            data['marked_passages'] = marks
            require(set(data)=={'question','context','student_passages','historical_skills','marked_passages'},'Leak')
            msg['content'] = json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
            c.base.checker.assert_no_control_tokens(body['messages'])
            jobs[row['id'],arm] = body
    stamp = dict(bundle=sha(out/'bundle.json'),cfg=c.digest(cfg),
                 files={f:sha(D/f) for f in ('focus.md','focus.txt','focus_pairs.json','fit.md','judge.txt')},
                 jobs=[[s,a,c.digest(v)] for (s,a),v in jobs.items()])
    if register:
        write(D/'focus.json',stamp)
    require(stamp==read(D/'focus.json'),'Changed input')
    write(out/'freeze.json',stamp)
    return jobs


def validate(body):
    data = json.loads(body['messages'][1]['content'])
    marks = set(data['marked_passages'])
    parse = c.app.validator(body,len(marks))
    def check(obj):
        parsed = parse(obj)
        nums = [x['passage'] for x in obj['additions']]
        if len(nums)!=len(set(nums)) or not set(nums)<=marks:
            raise ValueError('Duplicate or out-of-scope finding')
        return parsed
    return check


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['register','run','confirm','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    on13=socket.gethostname().split('.')[0]=='node13'
    check=c.trial.node.check_host if on13 else c.trial.server.node
    if args.action=='register':
        root=c.base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check()
        root=c.trial.node.RUNS/'skill_transfer_inputs' if on13 else c.trial.server.host.HOT/'results/qwen30b_step_verifier'
    out=root/'english_blind_verifier'/c.app.study.AREA/NAME
    write(out/'bundle.json',read(out.parent/c.NAME/'bundle.json'))
    jobs=prepare(out,args.action=='register')
    if args.action!='register':
        c.trial.serve_batch(args,out,lambda *params:c.run(out,jobs,*params,validator_factory=validate),on13,check)


if __name__=='__main__':
    main()

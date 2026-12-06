"""Matched discovery and independent verification, sharing one immutable first review."""
import argparse
import json
import socket
from pathlib import Path
from scripts import skill_causality as c
from scripts.skill_independent import D,rep,read,write,require,digest,sha

VERSION='independent-discover1'
PROMPTS={'first':rep.study.DESIGN/'applications.txt','discover':D/'discover.txt','verify':D/'verify.txt'}


def first_jobs(papers,cfg):
    return {(p['row']['id'],'pure'):rep.study.requests_for('claims',cfg,PROMPTS['first'].read_text().strip(),p['row'],[])
            for p in papers}


def verification_jobs(papers,proposals,cfg):
    bykey={(x['id'],x['arm']):x['diagnostics'] for x in proposals}
    require(len(bykey)==len(papers)*3==len(proposals),'Incomplete proposals')
    jobs={}
    for i,p in enumerate(papers):
        sid=p['row']['id']
        for g in c.ARMS[i%3:]+c.ARMS[:i%3]:
            body=c.app.request(p,'empty',cfg,PROMPTS['verify'].read_text().strip())
            msg=body['messages'][1]
            data=json.loads(msg['content'])
            data.pop('historical_skills')
            data['candidates']=[dict(id=n+1,**dx) for n,dx in enumerate(bykey[sid,g])]
            msg['content']=json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
            c.base.checker.assert_no_control_tokens(body['messages'])
            jobs[sid,g]=body
    return jobs


def accept(body):
    candidates=json.loads(body['messages'][1]['content'])['candidates']
    def validate(obj):
        approved=obj['accepted']
        require(isinstance(approved,list),'Invalid approval')
        kept={}
        for x in approved:
            k=x['id']
            require(type(k) is int and 1<=k<=len(candidates) and k not in kept,'Unknown or repeated approval')
            kept[k]=dict(message=x['message'],evidence=candidates[k-1]['evidence'])
        return c.base.checker.validate_diagnostics(dict(diagnostics=list(kept.values())))
    return validate


def register(out,create):
    papers=read(out/'visible.json')
    require(papers and len({p['row']['id'] for p in papers})==len(papers),'Repeated paper')
    for p in papers:
        require(set(p)=={'row','cards'} and set(p['row'])=={'id','question','context','prediction'}
                and p['cards'] and all(set(x)=={'title','text'} for x in p['cards']),'Hidden fields or missing method')
    cfg=read(c.base.DESIGN/'protocol.json')
    first=first_jobs(papers,cfg)
    stamp=dict(visible=sha(out/'visible.json'),prompts={k:sha(p) for k,p in PROMPTS.items()},
               cfg=digest(cfg),first=[digest(x) for x in first.values()],runner=sha(Path(__file__)))
    require(out.name in (VERSION+'-a',VERSION+'-b'),'Unexpected segment')
    if out.name.endswith('-b'):
        original=read(D/(VERSION+'-a.json'))
        require(all(stamp[k]==original[k] for k in ('prompts','cfg','runner')),'Protocol drift')
    if create:
        write(D/(out.name+'.json'),stamp)
    require(read(D/(out.name+'.json'))==stamp,'Unregistered deployment')
    write(out/'freeze.json',stamp)
    return papers,cfg,first


def measure(out,papers,cfg,first,endpoint,tokenizer=None,client=None):
    report={}
    def stage(name,jobs,validator):
        folder=out/name
        write(folder/'freeze.json',dict(parent=sha(out/'freeze.json'),jobs=[[s,g,digest(v)] for (s,g),v in jobs.items()]))
        report[name]=c.run(folder,jobs,endpoint,tokenizer,client,validator_factory=validator)
        return read(folder/'published.json')
    baseline=stage('first',first,lambda body:c.base.checker.validate_diagnostics)
    require([q['id'] for q in baseline]==[p['row']['id'] for p in papers],'Unpaired first review')
    bound=[dict(p,first=q) for p,q in zip(papers,baseline,strict=True)]
    bank={digest(x):x for p in papers for x in p['cards']}
    discover=c.jobs_for(bound,cfg,PROMPTS['discover'].read_text().strip(),bank)
    proposals=stage('discover',discover,lambda b:c.local_validator(b,limit=2))
    verified=stage('verify',verification_jobs(bound,proposals,cfg),accept)
    write(out/'published.json',verified)
    report['published']=sha(out/'published.json')
    write(out/'readout.json',report)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('register','run','confirm','replay'))
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--segment',choices=('a','b'),required=True)
    args=parser.parse_args()
    local=args.action=='register'
    on13=socket.gethostname().split('.')[0]=='node13'
    check=rep.node.check_host if on13 else rep.server.node
    if local:
        root=c.base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check()
        root=rep.node.RUNS/'skill_transfer_inputs' if on13 else rep.server.host.HOT/'results/qwen30b_step_verifier'
    out=root/'english_blind_verifier'/rep.study.AREA/(VERSION+'-'+args.segment)
    args0=register(out,local)
    if not local:
        rep.serve_batch(args,out,lambda *params:measure(out,*args0,*params),on13,check)


if __name__=='__main__':
    main()

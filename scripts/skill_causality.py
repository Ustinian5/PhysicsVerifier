"""Three matched review arms. Freeze all proposals before anonymous semantic scoring."""
import argparse
import socket
import json
from scripts import skill_append as app

base, trial = app.base, app.trial
digest, read, write, sha, require = app.digest, app.read, app.write, app.sha, app.require
DESIGN = app.DESIGN.parent/'skill_causality'
NAME = 'causal-original'
ARMS = ('empty','title','skill')


def jobs_for(papers, cfg, prompt, bank, execute=False):
    jobs = {}
    for i,p in enumerate(papers):
        cards = [{k:c[k] for k in ('title','text')} for c in p['cards']]
        require(cards and all(bank[digest(c)]==c for c in cards),'Unknown historical method')
        for arm in ARMS[i%3:]+ARMS[:i%3]:
            material = [dict(title=c['title']) for c in cards] if arm=='title' else cards
            jobs[p['row']['id'],arm] = app.request(dict(p,cards=material),
                    'empty' if arm=='empty' else 'skill',cfg,prompt)
            if execute:
                body = jobs[p['row']['id'],arm]
                msg = body['messages'][1]
                data = json.loads(msg['content'])
                data['test_slots'] = len(cards)
                data['historical_skills'] = data.pop('historical_skills')
                msg['content'] = json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
                base.checker.assert_no_control_tokens(body['messages'])
    return jobs


def local_validator(body,limit=None):
    data=json.loads(body['messages'][1]['content'])
    parse=app.validator(body,data['test_slots'] if limit is None else limit)
    def validate(obj):
        corrected=[]
        for item in obj['additions']:
            anchor=item.get('anchor')
            matches=[n for n,s in data['student_passages'] if isinstance(anchor,str)
                     and len(anchor.strip())>=8 and anchor in s]
            corrected.append(dict(item,passage=matches[0] if len(matches)==1 else item.get('passage')))
        return parse(dict(additions=corrected))
    return validate


def prepare(out,register):
    cfg = read(base.DESIGN/'protocol.json')
    papers = read(out/'bundle.json')
    require(sha(out/'bundle.json')==read(app.DESIGN/'freeze.json')['bundle'],'Changed cohort')
    execute = out.name=='causal-execute'
    combine = out.name=='causal-combine'
    registry = DESIGN/('execute.json' if execute else 'original.json')
    prompt = (DESIGN/('execute.txt' if execute else 'check.txt')).read_text().strip()
    if combine:
        registry = DESIGN/'combine.json'
        prompt = (DESIGN/'combine.txt').read_text().strip()
    local = out.name=='causal-local'
    if local:
        registry = DESIGN/'local.json'
        prompt = (DESIGN/'local.txt').read_text().strip()
    jobs = jobs_for(papers,cfg,prompt,read(app.study.DESIGN/'operation_inputs.json'),execute or local)
    if combine:
        candidates={key:{} for key in jobs}
        sources={}
        for name in ('original','execute'):
            source=out.parent/('causal-'+name)/'published.json'
            sources[name]=sha(source)
            records=read(source)
            require(len(records)==len(jobs) and {(r['id'],r['arm']) for r in records}==set(jobs),'Wrong arms')
            for r in records:
                for finding in r['diagnostics']:
                    candidates[r['id'],r['arm']][digest(finding)]=finding
        for key,body in jobs.items():
            msg=body['messages'][1]
            data=json.loads(msg['content'])
            data['candidates']=list(candidates[key].values())
            msg['content']=json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
            base.checker.assert_no_control_tokens(body['messages'])
    stamp = dict(protocol=sha(DESIGN/'README.md'),bundle=sha(out/'bundle.json'),cfg=digest(cfg),
                 jobs=[[s,a,digest(b)] for (s,a),b in jobs.items()])
    if combine:
        stamp.update(sources=sources,method=sha(DESIGN/'combine.md'))
    if execute:
        stamp.update(method=sha(DESIGN/'execute.md'))
    if local:
        stamp.update(method=sha(DESIGN/'local.md'))
    if register:
        write(registry,stamp)
    require(stamp==read(registry),'Changed input')
    write(out/'freeze.json',stamp)
    return jobs


def run(out,jobs,endpoint,tokenizer=None,client=None,*,validator_factory=None):
    cfg = read(base.DESIGN/'protocol.json')
    config = {k:cfg[k] for k in ('model','limits','fixed_harmony_date')}
    config.update(api_base=endpoint,online_reference_visible=False,freeze=read(out/'freeze.json'))
    plan = dict(configuration=config,configuration_sha256=digest(config))
    records = []
    for (sid,arm),body in jobs.items():
        folder = out/'checks'/arm/sid
        combine = out.name=='causal-combine'
        if combine:
            items=json.loads(body['messages'][1]['content'])['candidates']
            if not items:
                records.append(dict(id=sid,arm=arm,diagnostics=[],status='no_candidates',sha256=digest([])))
                continue
            validate=app.screen_validator(items)
        elif validator_factory:
            validate=validator_factory(body)
        elif out.name=='causal-local':
            validate=local_validator(body)
        else:
            validate=app.witness_validator(body) if out.name=='causal-execute' else app.validator(body)
        require(client is not None or (folder/'result.json').exists(),'Missing record')
        result = base.transport.request_once(out,folder,body['messages'],body['max_tokens'],validate,
                        plan,tokenizer,client,available=config['limits']['request_timeout_seconds'])
        require(read(folder/'request.json')['request']==body,'Request drift')
        findings = items if combine and result['status']!='complete' else result['value'] or []
        records.append(dict(id=sid,arm=arm,diagnostics=findings,status=result['status'],
                            sha256=sha(folder/'result.json')))
    write(out/'published.json',records)
    result = dict(published=sha(out/'published.json'),calls=sum(x['status']!='no_candidates' for x in records),
                  failures=[[x['id'],x['arm']] for x in records if x['status'] not in ('complete','no_candidates')])
    write(out/'readout.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['register','confirm','run','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    version=parser.add_mutually_exclusive_group()
    version.add_argument('--execute',action='store_true')
    version.add_argument('--combine',action='store_true')
    version.add_argument('--local',action='store_true')
    args = parser.parse_args()
    on13 = socket.gethostname().split('.')[0]=='node13'
    check = trial.node.check_host if on13 else trial.server.node
    register = args.action=='register'
    if register:
        root = base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check()
        root = trial.node.RUNS/'skill_transfer_inputs' if on13 else trial.server.host.HOT/'results/qwen30b_step_verifier'
    out = root/'english_blind_verifier'/app.study.AREA/('causal-local' if args.local else 'causal-combine' if args.combine else 'causal-execute' if args.execute else NAME)
    if register:
        write(out/'bundle.json',read(out.parent/app.NAME/'bundle.json'))
    jobs = prepare(out,register)
    if not register:
        trial.serve_batch(args,out,lambda *args:run(out,jobs,*args),on13,check)

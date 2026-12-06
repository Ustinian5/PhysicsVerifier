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


def prepare(out,register):
    cfg = read(base.DESIGN/'protocol.json')
    papers = read(out/'bundle.json')
    require(sha(out/'bundle.json')==read(app.DESIGN/'freeze.json')['bundle'],'Changed cohort')
    execute = out.name=='causal-execute'
    registry = DESIGN/('execute.json' if execute else 'original.json')
    prompt = (DESIGN/('execute.txt' if execute else 'check.txt')).read_text().strip()
    jobs = jobs_for(papers,cfg,prompt,read(app.study.DESIGN/'operation_inputs.json'),execute)
    stamp = dict(protocol=sha(DESIGN/'README.md'),bundle=sha(out/'bundle.json'),cfg=digest(cfg),
                 jobs=[[s,a,digest(b)] for (s,a),b in jobs.items()])
    if execute:
        stamp.update(method=sha(DESIGN/'execute.md'))
    if register:
        write(registry,stamp)
    require(stamp==read(registry),'Changed input')
    write(out/'freeze.json',stamp)
    return jobs


def run(out,jobs,endpoint,tokenizer=None,client=None):
    cfg = read(base.DESIGN/'protocol.json')
    config = {k:cfg[k] for k in ('model','limits','fixed_harmony_date')}
    config.update(api_base=endpoint,online_reference_visible=False,freeze=read(out/'freeze.json'))
    plan = dict(configuration=config,configuration_sha256=digest(config))
    records = []
    for (sid,arm),body in jobs.items():
        folder = out/'checks'/arm/sid
        require(client is not None or (folder/'result.json').exists(),'Missing record')
        validate = app.witness_validator if out.name=='causal-execute' else app.validator
        result = base.transport.request_once(out,folder,body['messages'],body['max_tokens'],validate(body),
                        plan,tokenizer,client,available=config['limits']['request_timeout_seconds'])
        require(read(folder/'request.json')['request']==body,'Request drift')
        records.append(dict(id=sid,arm=arm,diagnostics=result['value'] or [],status=result['status'],
                            sha256=sha(folder/'result.json')))
    write(out/'published.json',records)
    result = dict(published=sha(out/'published.json'),calls=len(records),
                  failures=[[x['id'],x['arm']] for x in records if x['status']!='complete'])
    write(out/'readout.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['register','confirm','run','replay'])
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    on13 = socket.gethostname().split('.')[0]=='node13'
    check = trial.node.check_host if on13 else trial.server.node
    register = args.action=='register'
    if register:
        root = base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check()
        root = trial.node.RUNS/'skill_transfer_inputs' if on13 else trial.server.host.HOT/'results/qwen30b_step_verifier'
    out = root/'english_blind_verifier'/app.study.AREA/('causal-execute' if args.execute else NAME)
    if register:
        write(out/'bundle.json',read(out.parent/app.NAME/'bundle.json'))
    jobs = prepare(out,register)
    if not register:
        trial.serve_batch(args,out,lambda *args:run(out,jobs,*args),on13,check)
